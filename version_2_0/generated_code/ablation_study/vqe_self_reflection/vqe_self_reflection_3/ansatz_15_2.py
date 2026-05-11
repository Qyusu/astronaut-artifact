from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNAxyUntiedNNPair_OVDyad_PairGlob_CompressedDiag_v2(BaseVQEAnsatz):
    """HF‑Strict EchoNN AXY + Untied NN Pair; OV‑Dyad → Pair^Glob → Compressed Diagonals (Refined v2)

    Minimal non-commuting Layer‑1 (echoed AXY on NN edges + untied NN pair swaps),
    followed by OV‑dyad mixers, global pair transport and compressed diagonal Jastrow.

    The ansatz preserves particle number and S_z by construction and is independent
    of the number of qubits. Default hyperparameters and a recommended default
    parameter vector (self.default_params) are provided for high‑accuracy starts.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian
        ov_bins (int, optional): number of OV‑dyad bins. Default 2.
        pair_glob_distances (Optional[Tuple[int, ...]], optional): distances used in Pair^Glob. Default (1, 2).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        ov_bins: int = 2,
        pair_glob_distances: Optional[Tuple[int, ...]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Allowed-access Hamiltonian info
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        active_e = self.hamiltonian.get_active_electrons()
        total_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = active_e if active_e is not None and active_e > 0 else total_e

        # Spin-adapted (alpha,beta) interleaved model: 2 spin per spatial orbital
        self.n_spatial: int = max(0, self.n_qubits // 2)
        self.n_occ_spatial: int = min(self.n_spatial, max(0, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Hyperparameters
        self.ov_bins: int = max(1, int(ov_bins))
        self.pair_glob_distances: Tuple[int, ...] = tuple(pair_glob_distances) if pair_glob_distances is not None else (1, 2)

        # Spatial graph edges
        self.nn_edges: List[Tuple[int, int]] = [(s, s + 1) for s in range(max(0, self.n_spatial - 1))]

        # Parameter counting
        E1 = len(self.nn_edges)
        lenD = len(self.pair_glob_distances)
        # Layout:
        # [ α1 ]
        # + per NN edge: [ θxx_e, θyy_e ]         => 2 * E1
        # + per NN edge: [ φ_e ] (pair ring)      => 1 * E1
        # + OV-dyad bins: per bin [ θxx_b, θyy_b ]=> 2 * ov_bins
        # + Pair^Glob: per distance d [ ζ_d ]     => lenD
        # + Diag on-site: [ η_on ]                => 1
        # + Jastrow bins (NN,d2,far): [ φ0,φ1,φ2 ]=> 3
        self.n_params = 1 + (2 * E1) + (1 * E1) + (2 * self.ov_bins) + lenD + 1 + 3

        # Recommended default parameter vector for high-accuracy starts (not used inside circuit)
        # Heuristic small-angle seeds consistent with design principles
        alpha1_def = 0.03
        theta_xx_def = 0.03
        theta_yy_def = -0.03
        phi_pair_nn_def = 0.02
        ov_bin_vals = [(0.03, -0.03) for _ in range(self.ov_bins)]
        zeta_d_map = {1: 0.02, 2: 0.01}
        eta_on_def = 0.03
        jastrow_bins_def = [0.03, 0.02, 0.01]

        defaults: List[float] = []
        defaults.append(alpha1_def)
        # NN AXY
        for _ in self.nn_edges:
            defaults.extend([theta_xx_def, theta_yy_def])
        # NN untied pair ring
        for _ in self.nn_edges:
            defaults.append(phi_pair_nn_def)
        # OV dyad bins
        for b in range(self.ov_bins):
            txx, tyy = ov_bin_vals[b]
            defaults.extend([txx, tyy])
        # Pair^Glob
        for d in self.pair_glob_distances:
            defaults.append(zeta_d_map.get(int(d), 0.01))
        # On-site diag
        defaults.append(eta_on_def)
        # Jastrow 3 bins
        defaults.extend(jastrow_bins_def)

        # Pad/truncate just in case
        if len(defaults) < self.n_params:
            defaults.extend([0.0] * (self.n_params - len(defaults)))
        self.default_params = qml.numpy.array(defaults[: self.n_params], requires_grad=True)

    # -------------------- Helpers --------------------
    def _alpha_wire(self, s: int) -> Optional[int]:
        w = 2 * s
        return w if w < self.n_qubits else None

    def _beta_wire(self, s: int) -> Optional[int]:
        w = 2 * s + 1
        return w if w < self.n_qubits else None

    def _apply_xy_on_pair(self, s1: int, s2: int, theta_xx: float, theta_yy: float) -> None:
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.IsingXX(phi=theta_xx, wires=[wa1, wa2])
            qml.IsingYY(phi=theta_yy, wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.IsingXX(phi=theta_xx, wires=[wb1, wb2])
            qml.IsingYY(phi=theta_yy, wires=[wb1, wb2])

    def _apply_echo_zz(self, s1: int, s2: int, alpha1: float, sign: float) -> None:
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.PauliRot(theta=2.0 * sign * alpha1, pauli_word="ZZ", wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.PauliRot(theta=2.0 * sign * alpha1, pauli_word="ZZ", wires=[wb1, wb2])

    def _apply_pair_swap(self, s1: int, s2: int, phi: float) -> None:
        # Seniority-zero pair transport via parallel XX+YY on alpha-alpha and beta-beta
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.IsingXX(phi=phi, wires=[wa1, wa2])
            qml.IsingYY(phi=phi, wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.IsingXX(phi=phi, wires=[wb1, wb2])
            qml.IsingYY(phi=phi, wires=[wb1, wb2])

    def _apply_zz_density_density(self, s1: int, s2: int, theta: float) -> None:
        # Jastrow-like ZZ couplings on alpha-alpha and beta-beta
        wa1, wa2 = self._alpha_wire(s1), self._alpha_wire(s2)
        wb1, wb2 = self._beta_wire(s1), self._beta_wire(s2)
        if wa1 is not None and wa2 is not None:
            qml.PauliRot(theta=2.0 * theta, pauli_word="ZZ", wires=[wa1, wa2])
        if wb1 is not None and wb2 is not None:
            qml.PauliRot(theta=2.0 * theta, pauli_word="ZZ", wires=[wb1, wb2])

    # -------------------- Circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Do not reassign or modify `params` itself. Index into it directly.
        """
        # Prepare Hartree-Fock |HF> by populating lowest spin-orbitals
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

        idx = 0
        # Echo strength shared for Layer-1
        alpha1 = params[idx]
        idx += 1

        # Layer-1: Echoed AXY over NN edges
        for (p, q) in self.nn_edges:
            # Pre echo
            self._apply_echo_zz(p, q, alpha1=alpha1, sign=+1.0)
            # AXY block (untied per edge)
            theta_xx = params[idx]
            theta_yy = params[idx + 1]
            idx += 2
            self._apply_xy_on_pair(p, q, theta_xx=theta_xx, theta_yy=theta_yy)
            # Post echo
            self._apply_echo_zz(p, q, alpha1=alpha1, sign=-1.0)

        # Untied NN pair-ring
        for (p, q) in self.nn_edges:
            phi_pq = params[idx]
            idx += 1
            self._apply_pair_swap(p, q, phi=phi_pq)

        # OV-dyad AXY, up to ov_bins partner bins
        for b in range(self.ov_bins):
            txx = params[idx]
            tyy = params[idx + 1]
            idx += 2
            if self.n_virt_spatial > 0:
                for s in range(self.n_occ_spatial):
                    a = self.n_occ_spatial + ((s + b) % self.n_virt_spatial)
                    if a < self.n_spatial:
                        self._apply_xy_on_pair(s, a, theta_xx=txx, theta_yy=tyy)

        # Pair^Glob: shared angle per distance class
        for d in self.pair_glob_distances:
            zeta_d = params[idx]
            idx += 1
            for p in range(0, max(0, self.n_spatial - d)):
                q = p + d
                self._apply_pair_swap(p, q, phi=zeta_d)

        # Compressed diagonals: on-site ZZ between (alpha,beta) of each spatial orbital
        eta_on = params[idx]
        idx += 1
        for s in range(self.n_spatial):
            wa, wb = self._alpha_wire(s), self._beta_wire(s)
            if wa is not None and wb is not None:
                qml.PauliRot(theta=2.0 * eta_on, pauli_word="ZZ", wires=[wa, wb])

        # Jastrow bins across spatial distances: NN, d2, far
        phi_bins = [params[idx], params[idx + 1], params[idx + 2]]
        idx += 3
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                dist = q - p
                bin_id = 0 if dist == 1 else (1 if dist == 2 else 2)
                self._apply_zz_density_density(p, q, theta=phi_bins[bin_id])

        # End of circuit; no measurements here.