from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EchoSRPMBDAnsatz(BaseVQEAnsatz):
    """Echo‑SRPM‑BD: Echo with Shell‑Rotating Pair Mobility, Pre‑UA Bond Dimer, and OV‑Primed Diagonals.

    Identity-preserving echo design with:
      - Seed geminal over top occupied–virtual pairs
      - UB/UA exchange layers with two disjoint matchings per spin (angles tied across spins)
      - Distance-binned spin-summed Jastrow, OV-only in the first layer
      - CAS paired-XY composite with shell rotation: layer 1 uses shell-1 only; layers ≥2 use shell-1+2
      - CAS–environment bridges with normalized weights (ZZ restricted to OV in layer 1)
      - Bond-local dimers shared across layers, placed immediately before UA in every layer

    All parameters are real; the circuit preserves particle number, S_z, and is identity at zero angles.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Default: 3
        BJ (int, optional): number of Jastrow distance bins. Default: 3
        kbridge (int, optional): number of environment neighbors per CAS orbital. Default: 3
        Kref (int, optional): number of reference O–V geminal pairs. Default: 2
        max_bonds (int, optional): maximum number of bond dimers. Default: 3
        use_perm_B (bool, optional): use permutation echo in UB. Default: True
        use_perm_A (bool, optional): use permutation echo in UA. Default: True
        weight_sigma (float, optional): decay length for bridge weights. Default: 1.5
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        Kref: int = 2,
        max_bonds: int = 3,
        use_perm_B: bool = True,
        use_perm_A: bool = True,
        weight_sigma: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        self.m_spatial = self.n_qubits // 2
        self.nelec = int(self.hamiltonian.get_electrons())

        # Occupied/virtual (RHF by index)
        self.n_occ_spatial = min(max(self.nelec // 2, 0), self.m_spatial)
        self.O_spatial = list(range(self.n_occ_spatial))
        self.V_spatial = list(range(self.n_occ_spatial, self.m_spatial))

        # Active space (CAS): centered contiguous window; at least 4 spatial or all if smaller; capped by m/2
        if self.m_spatial <= 4:
            mCAS = self.m_spatial
        else:
            mCAS = max(4, self.m_spatial // 2)
        mCAS = min(mCAS, self.m_spatial)
        start = max(0, min(self.n_occ_spatial - mCAS // 2, self.m_spatial - mCAS))
        self.cas_indices: List[int] = list(range(start, start + mCAS))
        cas_set = set(self.cas_indices)
        self.env_indices: List[int] = [i for i in range(self.m_spatial) if i not in cas_set]

        # Exchange matchings (two disjoint matchings: even then odd)
        self.ex_pairs: List[Tuple[int, int]] = []
        if self.m_spatial >= 2:
            self.ex_pairs += [(i, i + 1) for i in range(0, self.m_spatial - 1, 2)]
            self.ex_pairs += [(i, i + 1) for i in range(1, self.m_spatial - 1, 2)]
        self.ex_pairs_count = len(self.ex_pairs)

        # Jastrow binning by distance |i-j|
        self.BJ = max(1, int(BJ))
        self.max_dist = max(0, self.m_spatial - 1)
        self.bin_step = 1 if self.BJ <= 1 else max(1, (self.max_dist + self.BJ - 1) // self.BJ)

        # Bond dimers: greedy by index pairing of frontier O/V
        nb_possible = min(len(self.O_spatial), len(self.V_spatial))
        self.bonds: List[Tuple[int, int]] = []
        nb_select = min(int(max_bonds), nb_possible)
        for k in range(nb_select):
            b = self.O_spatial[-(k + 1)]
            a = self.V_spatial[k]
            self.bonds.append((b, a))

        # Reference geminal pairs: top Kref O–V by index
        self.kref_eff = min(int(Kref), nb_possible)
        self.gem_pairs: List[Tuple[int, int]] = []
        for k in range(self.kref_eff):
            o = self.O_spatial[-(k + 1)]
            v = self.V_spatial[k]
            self.gem_pairs.append((o, v))

        # CAS shells (nearest-neighbor split into two disjoint matchings)
        cas = self.cas_indices
        self.shell1_pairs: List[Tuple[int, int]] = [(cas[i], cas[i + 1]) for i in range(0, max(0, len(cas) - 1), 2)]
        self.shell2_pairs: List[Tuple[int, int]] = [(cas[i], cas[i + 1]) for i in range(1, max(0, len(cas) - 1), 2)]

        # Bridge neighbors per CAS orbital with normalized weights
        self.kbridge = max(0, int(kbridge))
        self.weight_sigma = float(weight_sigma) if weight_sigma is not None else 1.5
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_indices:
            candidates: List[Tuple[int, float]] = []
            for Q in self.env_indices:
                d = abs(P - Q)
                w = 1.0 / (d + 1.0) + 0.3 * math.exp(-d / self.weight_sigma)
                candidates.append((Q, float(w)))
            candidates.sort(key=lambda x: x[1], reverse=True)
            sel = candidates[: self.kbridge] if self.kbridge > 0 else []
            s = sum(w for _, w in sel) if sel else 1.0
            self.bridge_neighbors[P] = [(Q, (w / s) if s != 0 else 0.0) for (Q, w) in sel]

        # Hyperparameters
        self.L = max(1, int(L))
        self.use_perm_B = bool(use_perm_B)
        self.use_perm_A = bool(use_perm_A)
        self.Kref = int(Kref)
        self.max_bonds = int(max_bonds)

        # Parameter count
        n_params = 0
        # Geminal: (gamma, delta) per pair
        n_params += 2 * self.kref_eff
        # Dimers (shared): (chi, upsilon) per bond
        n_params += 2 * len(self.bonds)
        # Bridges (shared): per CAS orbital (Theta_P, Lambda_P)
        n_params += 2 * len(self.cas_indices)
        # Jastrow bins (shared)
        n_params += self.BJ
        # Paired-XY shells with rotation schedule
        # layer 1: shell-1 only → (eta1, zeta1)
        # layers 2..L: shell-1+2 → (eta1,zeta1,eta2,zeta2) per layer
        if self.L >= 1:
            n_params += 2  # layer 1
        if self.L >= 2:
            n_params += 4 * (self.L - 1)
        # UB and UA exchange per layer
        n_params += self.L * self.ex_pairs_count  # UB
        n_params += self.L * self.ex_pairs_count  # UA
        self.n_params = n_params

    # ------------------------ helpers ------------------------
    @staticmethod
    def _up(spatial: int) -> int:
        return 2 * spatial

    @staticmethod
    def _dn(spatial: int) -> int:
        return 2 * spatial + 1

    def _apply_xy_spatial(self, angle: float, p: int, q: int) -> None:
        # XY = exp(i phi/4 (XX+YY)); for exp(-i angle/2 (XX+YY)), choose phi = -2*angle
        phi = -2.0 * angle
        qml.IsingXY(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingXY(phi=phi, wires=[self._dn(p), self._dn(q)])

    @staticmethod
    def _apply_density_phase(p_wire: int, q_wire: int, lam: float) -> None:
        qml.RZ(phi=lam / 2.0, wires=p_wire)
        qml.RZ(phi=lam / 2.0, wires=q_wire)
        qml.IsingZZ(phi=lam / 2.0, wires=[p_wire, q_wire])

    def _apply_density_sum_phase_spatialpair(self, lam: float, p: int, q: int) -> None:
        # spin-summed: uu, ud, du, dd
        self._apply_density_phase(self._up(p), self._up(q), lam)
        self._apply_density_phase(self._up(p), self._dn(q), lam)
        self._apply_density_phase(self._dn(p), self._up(q), lam)
        self._apply_density_phase(self._dn(p), self._dn(q), lam)

    def _apply_pairlock_on_orbital(self, zeta: float, orb: int) -> None:
        self._apply_density_phase(self._up(orb), self._dn(orb), zeta)

    def _bin_index(self, dist: int) -> int:
        if self.BJ <= 1:
            return 0
        return min(max((dist - 1) // self.bin_step, 0), self.BJ - 1)

    def _is_ov_pair(self, p: int, q: int) -> bool:
        p_in_O = (p in self.O_spatial)
        q_in_O = (q in self.O_spatial)
        return (p_in_O and not q_in_O) or (q_in_O and not p_in_O)

    def _permute_even_then_odd(self, inverse: bool = False) -> None:
        if self.m_spatial < 2:
            return
        phi = math.pi
        # even-edge swaps
        for i in range(0, self.m_spatial - 1, 2):
            qml.FermionicSWAP(phi=phi, wires=[self._up(i), self._up(i + 1)])
            qml.FermionicSWAP(phi=phi, wires=[self._dn(i), self._dn(i + 1)])
        # odd-edge swaps
        for i in range(1, self.m_spatial - 1, 2):
            qml.FermionicSWAP(phi=phi, wires=[self._up(i), self._up(i + 1)])
            qml.FermionicSWAP(phi=phi, wires=[self._dn(i), self._dn(i + 1)])

    def _permute_odd_then_even(self, inverse: bool = False) -> None:
        if self.m_spatial < 2:
            return
        phi = math.pi
        # odd-edge swaps
        for i in range(1, self.m_spatial - 1, 2):
            qml.FermionicSWAP(phi=phi, wires=[self._up(i), self._up(i + 1)])
            qml.FermionicSWAP(phi=phi, wires=[self._dn(i), self._dn(i + 1)])
        # even-edge swaps
        for i in range(0, self.m_spatial - 1, 2):
            qml.FermionicSWAP(phi=phi, wires=[self._up(i), self._up(i + 1)])
            qml.FermionicSWAP(phi=phi, wires=[self._dn(i), self._dn(i + 1)])

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Echo‑SRPM‑BD ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Prepare RHF reference |Φ_RHF>
        bitstring = qml.numpy.zeros(self.n_qubits, dtype=int)
        for s in range(self.n_occ_spatial):
            bitstring[self._up(s)] = 1
            bitstring[self._dn(s)] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

        # Unpack parameter vector
        idx = 0
        # Geminal (gamma_k, delta_k)
        gammas: List[float] = []
        deltas: List[float] = []
        for _ in range(self.kref_eff):
            gammas.append(params[idx]); idx += 1
            deltas.append(params[idx]); idx += 1
        # Dimer angles (chi_B, ups_B)
        dimer_angles: List[Tuple[float, float]] = []
        for _ in self.bonds:
            chi = params[idx]; idx += 1
            ups = params[idx]; idx += 1
            dimer_angles.append((chi, ups))
        # Bridge per CAS orbital (Theta_P, Lambda_P)
        ThetaP: Dict[int, float] = {}
        LambdaP: Dict[int, float] = {}
        for P in self.cas_indices:
            ThetaP[P] = params[idx]; idx += 1
            LambdaP[P] = params[idx]; idx += 1
        # Jastrow bins (shared)
        lambda_bins: List[float] = []
        for _ in range(self.BJ):
            lambda_bins.append(params[idx]); idx += 1
        # Pair2 shells with schedule
        # Layer 1: eta1,zeta1
        eta1_L1 = params[idx]; idx += 1
        zeta1_L1 = params[idx]; idx += 1
        # Layers 2..L: for each, (eta1,zeta1,eta2,zeta2)
        eta1_rest: List[float] = []
        zeta1_rest: List[float] = []
        eta2_rest: List[float] = []
        zeta2_rest: List[float] = []
        for _ in range(max(self.L - 1, 0)):
            eta1_rest.append(params[idx]); idx += 1
            zeta1_rest.append(params[idx]); idx += 1
            eta2_rest.append(params[idx]); idx += 1
            zeta2_rest.append(params[idx]); idx += 1
        # UB exchange per layer
        UB_angles: List[List[float]] = []
        for _ in range(self.L):
            layer = [params[idx + k] for k in range(self.ex_pairs_count)]
            idx += self.ex_pairs_count
            UB_angles.append(layer)
        # UA exchange per layer
        UA_angles: List[List[float]] = []
        for _ in range(self.L):
            layer = [params[idx + k] for k in range(self.ex_pairs_count)]
            idx += self.ex_pairs_count
            UA_angles.append(layer)

        # Seed geminal U_gem
        for (gamma, delta, (o, v)) in zip(gammas, deltas, self.gem_pairs):
            self._apply_xy_spatial(angle=gamma, p=o, q=v)
            self._apply_pairlock_on_orbital(zeta=delta, orb=o)
            self._apply_pairlock_on_orbital(zeta=delta, orb=v)

        # Macro-layers
        for ell in range(self.L):
            # 1) UB = Pi_B · XY(φ) · Pi_B^{-1}
            if self.use_perm_B:
                self._permute_even_then_odd(inverse=False)
            if self.ex_pairs_count > 0:
                for k, (p, q) in enumerate(self.ex_pairs):
                    self._apply_xy_spatial(angle=UB_angles[ell][k], p=p, q=q)
            if self.use_perm_B:
                self._permute_even_then_odd(inverse=True)

            # 2) Jastrow UJ(λ): OV-only in layer 1; full for ell>=1
            if self.m_spatial >= 2 and self.BJ > 0:
                for p in range(self.m_spatial - 1):
                    for q in range(p + 1, self.m_spatial):
                        if ell == 0 and (not self._is_ov_pair(p, q)):
                            continue
                        dist = abs(p - q)
                        if dist == 0:
                            continue
                        lam = lambda_bins[self._bin_index(dist)]
                        self._apply_density_sum_phase_spatialpair(lam=lam, p=p, q=q)

            # 3) CAS paired-XY composite Upair2-active (shell schedule)
            if ell == 0:
                # layer 1: shell-1 only
                if self.shell1_pairs:
                    for (P, Q) in self.shell1_pairs:
                        self._apply_xy_spatial(angle=eta1_L1, p=P, q=Q)
                    for (P, Q) in self.shell1_pairs:
                        self._apply_pairlock_on_orbital(zeta=zeta1_L1, orb=P)
                        self._apply_pairlock_on_orbital(zeta=zeta1_L1, orb=Q)
            else:
                # layers >=2: shell-1 + shell-2
                e1 = eta1_rest[ell - 1]
                z1 = zeta1_rest[ell - 1]
                e2 = eta2_rest[ell - 1]
                z2 = zeta2_rest[ell - 1]
                if self.shell1_pairs:
                    for (P, Q) in self.shell1_pairs:
                        self._apply_xy_spatial(angle=e1, p=P, q=Q)
                    for (P, Q) in self.shell1_pairs:
                        self._apply_pairlock_on_orbital(zeta=z1, orb=P)
                        self._apply_pairlock_on_orbital(zeta=z1, orb=Q)
                if self.shell2_pairs:
                    for (P, Q) in self.shell2_pairs:
                        self._apply_xy_spatial(angle=e2, p=P, q=Q)
                    for (P, Q) in self.shell2_pairs:
                        self._apply_pairlock_on_orbital(zeta=z2, orb=P)
                        self._apply_pairlock_on_orbital(zeta=z2, orb=Q)

            # 4) CAS–environment bridges: XY always; ZZ OV-only in layer 1
            for P in self.cas_indices:
                neighbors = self.bridge_neighbors.get(P, [])
                for (Q, w_hat) in neighbors:
                    theta_eff = ThetaP[P] * w_hat
                    self._apply_xy_spatial(angle=theta_eff, p=P, q=Q)
                    apply_density = True
                    if ell == 0 and (not self._is_ov_pair(P, Q)):
                        apply_density = False
                    if apply_density:
                        lam_eff = LambdaP[P] * w_hat
                        self._apply_density_sum_phase_spatialpair(lam=lam_eff, p=P, q=Q)

            # 5) Bond-local dimers (shared), placed immediately before UA
            for (angles, pair) in zip(dimer_angles, self.bonds):
                chi, ups = angles
                b, a = pair
                self._apply_xy_spatial(angle=chi, p=b, q=a)
                self._apply_pairlock_on_orbital(zeta=ups, orb=b)
                self._apply_pairlock_on_orbital(zeta=ups, orb=a)

            # 6) UA = Pi_A · XY(θ) · Pi_A^{-1} (different permutation)
            if self.use_perm_A:
                self._permute_odd_then_even(inverse=False)
            if self.ex_pairs_count > 0:
                for k, (p, q) in enumerate(self.ex_pairs):
                    self._apply_xy_spatial(angle=UA_angles[ell][k], p=p, q=q)
            if self.use_perm_A:
                self._permute_odd_then_even(inverse=True)

            # 7) Repeat Jastrow (same OV restriction as in step 2 for layer 1)
            if self.m_spatial >= 2 and self.BJ > 0:
                for p in range(self.m_spatial - 1):
                    for q in range(p + 1, self.m_spatial):
                        if ell == 0 and (not self._is_ov_pair(p, q)):
                            continue
                        dist = abs(p - q)
                        if dist == 0:
                            continue
                        lam = lambda_bins[self._bin_index(dist)]
                        self._apply_density_sum_phase_spatialpair(lam=lam, p=p, q=q)
        # end circuit (no measurements here)
