from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FSN_ONB_SU2_SU2corr_CSS_GG_ADAH(BaseVQEAnsatz):
    """FSN‑ONB‑SU2 with SU(2)‑Scalar Corrections, Commuting‑Set Synthesis,
    Grouped Gradients, and Adaptive DAH (circuit definition).

    Design features (device- and qubit-count agnostic):
      - HF reference preparation from electron count
      - Spin-adapted orbital Givens (qml.OrbitalRotation) pre-rotations (OO/VV tied)
      - FSN-ONB XY mixing between matched occupied/virtual spatial orbitals (alpha/beta tied), multi-pass
      - Diagonal Jastrow: global chemical shift, on-site (n-1)^2, and inter-site ZZ across neighbor spatial pairs
      - Optional Heisenberg micro-units (cross-spin XY on neighbor spatial pairs)
      - Pair transport (singlet DoubleExcitation) on neighbor spatial pairs
      - SU(2)-scalar correction layer: global on-site scalar, Heisenberg-like edges, and singlet pair rotations
      - Independent DAH echo blocks (adjoint) with separate parameters for XY, Heisenberg, Pair, and Jastrow

    All hyperparameters have robust defaults tuned for accuracy.

    Args:
        device: target device
        hamiltonian: MolecularHamiltonian wrapper (use only allowed getters)
        layers (int): number of layers L (default 2)
        xy_passes (int): FSN-XY passes per layer (default 2)
        pre_layers (int): OrbitalRotation pre-rotation depth (default 1)
        include_heisenberg (bool): include Heisenberg micro-units in main block (default True)
        include_pair (bool): include pair transport block (default True)
        include_su2_corr (bool): include SU(2)-scalar correction layer (default True)
        include_echo_xy (bool): include echo for FSN-XY (default True)
        include_echo_heis (bool): include echo for Heisenberg block (default True)
        include_echo_pair (bool): include echo for pair block (default True)
        include_echo_jastrow (bool): include echo for diagonal Jastrow (default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        xy_passes: int = 2,
        pre_layers: int = 1,
        include_heisenberg: bool = True,
        include_pair: bool = True,
        include_su2_corr: bool = True,
        include_echo_xy: bool = True,
        include_echo_heis: bool = True,
        include_echo_pair: bool = True,
        include_echo_jastrow: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system size (allowed API only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_so = self.n_qubits
        self.n_spatial = max(0, n_so // 2)

        # electrons: prefer active if provided
        n_elec_active = self.hamiltonian.get_active_electrons()
        if isinstance(n_elec_active, int) and 0 < n_elec_active <= n_so:
            self.n_elec = n_elec_active
        else:
            self.n_elec = min(self.hamiltonian.get_electrons(), n_so)

        # hyperparameters
        self.layers = max(1, int(layers))
        self.xy_passes = max(1, int(xy_passes))
        self.pre_layers = max(0, int(pre_layers))
        self.include_heisenberg = bool(include_heisenberg)
        self.include_pair = bool(include_pair)
        self.include_su2_corr = bool(include_su2_corr)
        self.include_echo_xy = bool(include_echo_xy)
        self.include_echo_heis = bool(include_echo_heis)
        self.include_echo_pair = bool(include_echo_pair)
        self.include_echo_jastrow = bool(include_echo_jastrow)

        # spin-orbital wire helpers for spatial site s
        def alpha(s: int) -> int:
            return 2 * s

        def beta(s: int) -> int:
            return 2 * s + 1

        self._a = alpha
        self._b = beta

        # HF partition (closed shell)
        occ_sp = min(self.n_spatial, max(0, self.n_elec // 2))
        virt_sp = max(0, self.n_spatial - occ_sp)
        self.occ_sites = list(range(occ_sp))
        self.virt_sites = list(range(occ_sp, occ_sp + virt_sp))

        # nearest-neighbor spatial edges
        self.edges_nn = [(i, i + 1) for i in range(max(0, self.n_spatial - 1))]

        # matched occupied-virtual scaffold pairs
        scaffold_count = min(len(self.occ_sites), len(self.virt_sites))
        self.scaffold_pairs = [(self.occ_sites[i], self.virt_sites[i]) for i in range(scaffold_count)]

        # parameter counting per layer
        n_edges = len(self.edges_nn)
        m_scaf = len(self.scaffold_pairs)

        # pre-rotations (OrbitalRotation on neighbor spatial pairs)
        n_pre = self.pre_layers * n_edges

        # FSN-XY (alpha/beta tied) multi-pass
        n_xy = self.xy_passes * m_scaf

        # Diagonal Jastrow: zeta_global + on-site per site + inter-site per edge
        n_jastrow = 1 + self.n_spatial + n_edges

        # Main Heisenberg and Pair blocks
        n_heis = n_edges if self.include_heisenberg else 0
        n_pair = n_edges if self.include_pair else 0

        # SU(2)-scalar correction layer (global on-site + per-edge Heis + per-edge pair)
        n_corr = 0
        if self.include_su2_corr:
            n_corr = 1 + n_edges + n_edges

        # Echo blocks (independent parameters)
        n_echo = 0
        if self.include_echo_xy and m_scaf > 0:
            n_echo += m_scaf
        if self.include_echo_heis and self.include_heisenberg and n_edges > 0:
            n_echo += n_edges
        if self.include_echo_pair and self.include_pair and n_edges > 0:
            n_echo += n_edges
        if self.include_echo_jastrow:
            n_echo += 3  # zeta_echo, lambda_echo, eta_echo

        per_layer = n_pre + n_xy + n_jastrow + n_heis + n_pair + n_corr + n_echo
        self.n_params = self.layers * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FSN‑ONB‑SU2‑SU2corr‑CSS‑GG‑ADAH ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # HF reference: fill first n_elec spin orbitals
        for w in range(self.n_elec):
            qml.PauliX(wires=w)

        # helpers
        def apply_fsn_xy(angles):
            k = 0
            for (i_site, a_site) in self.scaffold_pairs:
                th = angles[k]
                k += 1
                qml.SingleExcitation(phi=th, wires=[self._a(i_site), self._a(a_site)])
                qml.SingleExcitation(phi=th, wires=[self._b(i_site), self._b(a_site)])

        def apply_heisenberg(angles):
            k = 0
            for (i_site, j_site) in self.edges_nn:
                xi = angles[k]
                k += 1
                # cross-spin XY components (two micro-units)
                qml.SingleExcitation(phi=xi, wires=[self._a(i_site), self._b(j_site)])
                qml.SingleExcitation(phi=xi, wires=[self._b(i_site), self._a(j_site)])

        def apply_pair_transport(angles):
            k = 0
            for (p, q) in self.edges_nn:
                tau = angles[k]
                k += 1
                qml.DoubleExcitation(phi=tau, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

        def apply_diag_jastrow(zeta, eta_list, lambda_list):
            # global chemical shift
            for w in range(self.n_qubits):
                qml.RZ(phi=zeta / 2.0, wires=w)
            # on-site (n-1)^2 ~ ZZ
            for s, eta_s in enumerate(eta_list):
                qml.PauliRot(theta=-2.0 * eta_s, pauli_word="ZZ", wires=[self._a(s), self._b(s)])
            # inter-site ZZ across all spin combinations per spatial edge
            for (edge_idx, (p, q)) in enumerate(self.edges_nn):
                lam = lambda_list[edge_idx]
                for u in (self._a(p), self._b(p)):
                    for v in (self._a(q), self._b(q)):
                        qml.PauliRot(theta=-2.0 * lam, pauli_word="ZZ", wires=[u, v])

        def apply_su2_corrections(eta_global, xi_edges, tau_edges):
            # small global on-site scalar
            for w in range(self.n_qubits):
                qml.RZ(phi=eta_global / 2.0, wires=w)
            for s in range(self.n_spatial):
                qml.PauliRot(theta=-2.0 * eta_global, pauli_word="ZZ", wires=[self._a(s), self._b(s)])
            # per-edge SU(2)-like: cross XY plus aligned ZZs; singlet pair rotations
            k = 0
            for (i_site, j_site) in self.edges_nn:
                xi = xi_edges[k]
                tau = tau_edges[k]
                k += 1
                # XY parts
                qml.SingleExcitation(phi=xi, wires=[self._a(i_site), self._b(j_site)])
                qml.SingleExcitation(phi=xi, wires=[self._b(i_site), self._a(j_site)])
                # ZZ parts along alpha-alpha and beta-beta
                qml.PauliRot(theta=-2.0 * xi, pauli_word="ZZ", wires=[self._a(i_site), self._a(j_site)])
                qml.PauliRot(theta=-2.0 * xi, pauli_word="ZZ", wires=[self._b(i_site), self._b(j_site)])
                # singlet pair mixer
                qml.DoubleExcitation(phi=tau, wires=[self._a(i_site), self._b(i_site), self._a(j_site), self._b(j_site)])

        idx = 0

        for _L in range(self.layers):
            # Pre-rotations (spin-adapted Givens via OrbitalRotation)
            for _ in range(self.pre_layers):
                for (i_site, j_site) in self.edges_nn:
                    angle = params[idx]
                    idx += 1
                    qml.OrbitalRotation(
                        phi=angle,
                        wires=[self._a(i_site), self._b(i_site), self._a(j_site), self._b(j_site)],
                    )

            # FSN-XY multi-pass
            if len(self.scaffold_pairs) > 0:
                for _ in range(self.xy_passes):
                    xy_angles = []
                    for _pair in self.scaffold_pairs:
                        xy_angles.append(params[idx])
                        idx += 1
                    apply_fsn_xy(xy_angles)

            # Diagonal Jastrow parameters
            zeta = params[idx]
            idx += 1
            eta_site = []
            for _ in range(self.n_spatial):
                eta_site.append(params[idx])
                idx += 1
            lambda_edges = []
            for _ in self.edges_nn:
                lambda_edges.append(params[idx])
                idx += 1
            apply_diag_jastrow(zeta, eta_site, lambda_edges)

            # Heisenberg micro-units (main)
            if self.include_heisenberg and len(self.edges_nn) > 0:
                heis_angles = []
                for _ in self.edges_nn:
                    heis_angles.append(params[idx])
                    idx += 1
                apply_heisenberg(heis_angles)

            # Pair transport (main)
            if self.include_pair and len(self.edges_nn) > 0:
                pair_angles = []
                for _ in self.edges_nn:
                    pair_angles.append(params[idx])
                    idx += 1
                apply_pair_transport(pair_angles)

            # SU(2)-scalar corrections
            if self.include_su2_corr:
                eta_corr = params[idx]
                idx += 1
                xi_corr = []
                tau_corr = []
                for _ in self.edges_nn:
                    xi_corr.append(params[idx])
                    idx += 1
                for _ in self.edges_nn:
                    tau_corr.append(params[idx])
                    idx += 1
                apply_su2_corrections(eta_corr, xi_corr, tau_corr)

            # Independent DAH echo blocks (adjoint), with distinct params
            if self.include_echo_xy and len(self.scaffold_pairs) > 0:
                echo_xy = []
                for _ in self.scaffold_pairs:
                    echo_xy.append(params[idx])
                    idx += 1
                qml.adjoint(apply_fsn_xy)(echo_xy)

            if self.include_echo_heis and self.include_heisenberg and len(self.edges_nn) > 0:
                echo_heis = []
                for _ in self.edges_nn:
                    echo_heis.append(params[idx])
                    idx += 1
                qml.adjoint(apply_heisenberg)(echo_heis)

            if self.include_echo_pair and self.include_pair and len(self.edges_nn) > 0:
                echo_pair = []
                for _ in self.edges_nn:
                    echo_pair.append(params[idx])
                    idx += 1
                qml.adjoint(apply_pair_transport)(echo_pair)

            if self.include_echo_jastrow:
                zeta_e = params[idx]
                idx += 1
                lambda_e = params[idx]
                idx += 1
                eta_e = params[idx]
                idx += 1
                # echo a simplified scalar Jastrow with shared globals
                def _echo_jastrow(zeta_g, lambda_g, eta_g):
                    for w in range(self.n_qubits):
                        qml.RZ(phi=zeta_g / 2.0, wires=w)
                    for s in range(self.n_spatial):
                        qml.PauliRot(theta=-2.0 * eta_g, pauli_word="ZZ", wires=[self._a(s), self._b(s)])
                    for (p, q) in self.edges_nn:
                        for u in (self._a(p), self._b(p)):
                            for v in (self._a(q), self._b(q)):
                                qml.PauliRot(theta=-2.0 * lambda_g, pauli_word="ZZ", wires=[u, v])
                qml.adjoint(_echo_jastrow)(zeta_e, lambda_e, eta_e)
