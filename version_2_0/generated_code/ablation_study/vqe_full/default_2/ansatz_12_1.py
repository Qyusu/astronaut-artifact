from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_SU2_kTgt_FMpost(BaseVQEAnsatz):
    """ASMS-SU2-κTgt-FMpost ansatz (Asymmetric Mini‑Sandwich + Exact SU(2)-Scalar + κ‑Tied Targeted d=3 Geminal + Post‑Exchange Modulation).

    This ansatz implements the layered structure:
      - For distances d in D: pre-exchange exp(-i θ_pre E_{i,i+d}), Jastrow exp(-i γ_d n_i n_{i+d}), post-exchange exp(-i θ_post(i,d) E_{i,i+d}) with harmonic modulation.
      - SU(2)-scalar spin-summed nearest-neighbor exchange layer.
      - Nearest-neighbor pair hopping, targeted d=2 pair transport (α2), and κ-tied d=3 pair transport (κ·α2).
      - K matchings of occupied–virtual exchange modulators U_exch(o,v)(θ, φ).

    The circuit is independent of system size (works for any number of qubits) and uses PennyLane's
    fermionic templates for JW-compatible compilations.

    Hyperparameters default to values expected to provide strong initial accuracy heuristics.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        B (int, optional): number of blocks. Default: 2
        distances (list[int] | None, optional): list of spatial distances d used in the mini-sandwich.
            If None, defaults to [1, 2, 3] capped by the system size. Default: None
        K (int, optional): number of occupied-virtual matching rounds. Default: 1
        kappa (float, optional): κ tying coefficient for d=3 targeted pair transport. Default: 0.6
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        distances: list[int] | None = None,
        K: int = 1,
        kappa: float = 0.6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        n_qubits = self.hamiltonian.get_n_qubits()
        self.n_qubits = n_qubits
        self.n_spatial = max(1, n_qubits // 2)

        # Electrons (prefer active if available)
        nelec = None
        try:
            nelec = self.hamiltonian.get_active_electrons()
        except Exception:
            nelec = None
        if nelec is None:
            try:
                nelec = self.hamiltonian.get_electrons()
            except Exception:
                nelec = 0
        if nelec is None:
            nelec = 0
        self.n_elec = int(nelec)

        # Hyperparameters
        self.B = max(1, int(B))
        self.K = max(0, int(K))
        self.kappa = float(kappa)

        # Distances, capped by geometry
        if distances is None:
            base_D = [1, 2, 3]
        else:
            base_D = list(sorted(set(int(d) for d in distances if int(d) >= 1)))
        self.distances = [d for d in base_D if d <= max(1, self.n_spatial - 1)]
        if len(self.distances) == 0 and self.n_spatial >= 2:
            self.distances = [1]

        # Occupied/virtual partitions (spin-orbitals) for OV matchings
        self.n_occ = max(0, min(self.n_qubits, self.n_elec))
        self.n_virt = max(0, self.n_qubits - self.n_occ)
        self.ov_L = 0 if self.K == 0 else min(self.n_occ, self.n_virt)

        # Precompute parameter count per block
        # per block: |D| (theta_pre) + |D| (gamma) + 3|D| (post: base,a,b) + 3 (beta1, alpha1, alpha2) + 2*K*L (OV exch)
        self._n_params_per_block = (
            5 * len(self.distances) + 3 + (2 * self.K * self.ov_L)
        )
        self.n_params = self.B * self._n_params_per_block

    def _hf_state(self) -> "qml.numpy.ndarray":
        # Prepare Hartree-Fock bitstring: first n_occ spin-orbitals occupied
        occ = self.n_occ
        bitstr = qml.numpy.zeros(self.n_qubits, dtype=int)
        if occ > 0:
            bitstr[:occ] = 1
        return bitstr

    def _sp_orb(self, i: int) -> tuple[int, int]:
        # Return (alpha, beta) spin-orbital wires for spatial orbital i under interleaved ordering
        a = 2 * i
        b = 2 * i + 1
        return a, b

    def _apply_exchange_single(self, angle: float, p: int, q: int) -> None:
        # Spin-conserving single-excitation exp(-i angle/2 (XX+YY)) with JW parity handling
        qml.FermionicSingleExcitation(weight=angle, wires=[p, q])

    def _apply_pair_hop(self, angle: float, i: int, j: int) -> None:
        # Pair transport between spatial orbitals i and j via double excitation
        i_a, i_b = self._sp_orb(i)
        j_a, j_b = self._sp_orb(j)
        qml.FermionicDoubleExcitation(weight=angle, wires1=[i_a, i_b], wires2=[j_a, j_b])

    def _apply_jastrow(self, gamma: float, i: int, j: int) -> None:
        # Exact diagonal e^{-i gamma n_i n_j} via commuting factors over spin components
        # For each (iσ, jτ): exp{-i gamma/4 (I - Z_iσ - Z_jτ + Z_iσ Z_jτ)} up to a global phase.
        i_a, i_b = self._sp_orb(i)
        j_a, j_b = self._sp_orb(j)
        pairs = [(i_a, j_a), (i_a, j_b), (i_b, j_a), (i_b, j_b)]
        single_phi = -gamma / 2.0  # RZ(single_phi) = exp{-i single_phi/2 Z} with desired coeff -gamma/4
        zz_phi = gamma / 2.0       # IsingZZ(zz_phi) = exp{-i zz_phi/2 Z⊗Z} with desired coeff +gamma/4
        for p, q in pairs:
            qml.RZ(phi=single_phi, wires=p)
            qml.RZ(phi=single_phi, wires=q)
            qml.IsingZZ(phi=zz_phi, wires=[p, q])

    def _ov_matchings(self) -> list[list[tuple[int, int]]]:
        # Generate K perfect matchings between occupied and virtual spin orbitals
        if self.K == 0 or self.ov_L == 0:
            return []
        occ = list(range(self.n_occ))
        virt = list(range(self.n_occ, self.n_qubits))
        msets: list[list[tuple[int, int]]] = []
        for m in range(self.K):
            pairs = []
            for t in range(self.ov_L):
                o = occ[t]
                v = virt[(t + m) % len(virt)]
                pairs.append((o, v))
            msets.append(pairs)
        return msets

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-SU2-κTgt-FMpost ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; index as needed.
        """
        # Reference state |HF>
        hf = self._hf_state()
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Cached geometry and matchings
        Nsp = self.n_spatial
        distances = self.distances
        matchings = self._ov_matchings()

        # Iterate over blocks
        idx = 0
        for _b in range(self.B):
            # 1) Pre-exchange for each distance d
            for d in distances:
                theta_pre = params[idx]
                idx += 1
                for i in range(0, max(0, Nsp - d)):
                    # alpha channel
                    p, q = 2 * i, 2 * (i + d)
                    self._apply_exchange_single(angle=theta_pre, p=p, q=q)
                    # beta channel
                    p, q = 2 * i + 1, 2 * (i + d) + 1
                    self._apply_exchange_single(angle=theta_pre, p=p, q=q)

            # 2) Jastrow for each distance d
            for d in distances:
                gamma_d = params[idx]
                idx += 1
                for i in range(0, max(0, Nsp - d)):
                    self._apply_jastrow(gamma=gamma_d, i=i, j=i + d)

            # 3) Post-exchange with harmonic modulation
            for d in distances:
                theta_base = params[idx]
                a_d = params[idx + 1]
                b_d = params[idx + 2]
                idx += 3
                for i in range(0, max(0, Nsp - d)):
                    phase = 2.0 * qml.numpy.pi * (i / max(1, Nsp))
                    theta_post = theta_base + a_d * qml.numpy.cos(phase) + b_d * qml.numpy.sin(phase)
                    # alpha
                    p, q = 2 * i, 2 * (i + d)
                    self._apply_exchange_single(angle=theta_post, p=p, q=q)
                    # beta
                    p, q = 2 * i + 1, 2 * (i + d) + 1
                    self._apply_exchange_single(angle=theta_post, p=p, q=q)

            # 4) Exact SU(2)-scalar spin-summed NN exchange (both spins tied)
            beta1 = params[idx]
            idx += 1
            for i in range(0, max(0, Nsp - 1)):
                # alpha and beta channels with the same angle preserve SU(2) symmetry
                p, q = 2 * i, 2 * (i + 1)
                self._apply_exchange_single(angle=beta1, p=p, q=q)
                p, q = 2 * i + 1, 2 * (i + 1) + 1
                self._apply_exchange_single(angle=beta1, p=p, q=q)

            # 5) NN pair hopping
            alpha1 = params[idx]
            idx += 1
            for i in range(0, max(0, Nsp - 1)):
                self._apply_pair_hop(angle=alpha1, i=i, j=i + 1)

            # 6) Targeted pair transport: d=2 with alpha2; d=3 with kappa*alpha2
            alpha2 = params[idx]
            idx += 1
            # d = 2
            if Nsp >= 3:
                for i in range(0, Nsp - 2):
                    self._apply_pair_hop(angle=alpha2, i=i, j=i + 2)
            # d = 3 (κ-tied)
            if Nsp >= 4 and self.kappa != 0.0:
                a3 = self.kappa * alpha2
                for i in range(0, Nsp - 3):
                    self._apply_pair_hop(angle=a3, i=i, j=i + 3)

            # 7) OV exchange modulation matchings: per pair, two parameters (theta, phi)
            if len(matchings) > 0:
                for pairs in matchings:
                    for (o, v) in pairs:
                        theta_ov = params[idx]
                        phi_ov = params[idx + 1]
                        idx += 2
                        # Local phase skew then single-excitation mixing
                        qml.RZ(phi=phi_ov, wires=o)
                        qml.RZ(phi=-phi_ov, wires=v)
                        qml.FermionicSingleExcitation(weight=theta_ov, wires=[o, v])

        # End of circuit (no measurements here)