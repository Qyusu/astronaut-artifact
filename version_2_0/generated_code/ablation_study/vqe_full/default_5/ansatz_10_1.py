from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ONBSU2_H2site_IBR_XYscaf_2XY_AGPpar(BaseVQEAnsatz):
    """ONB–SU2 XY+Scalar Jastrow with Independent DAH Echo, Heisenberg Micro‑Units,
    OO/VV Pre‑Rotations, XY Scaffold (Two‑Pass), and Parity‑Split Pair Transport.

    This ansatz adapts automatically to the number of qubits (spin orbitals) in the
    provided MolecularHamiltonian. It prepares an HF reference and then applies, per layer:
      - Spin-adapted OO/VV Givens (SingleExcitation) pre-rotations (alpha/beta tied)
      - XY scaffold between matched occupied/virtual spatial orbitals (two passes)
      - Scalar Jastrow (global chemical shift, on-site ZZ, inter-site ZZ across all spin pairs)
      - Heisenberg micro-units (two cross-spin XY per spatial edge)
      - Parity-split pair transport (DoubleExcitation on spatial edges)
      - Independent echo blocks (adjoint of XY/Heisenberg/Pair/Jastrow with their own params)

    Hyperparameters default to values that typically provide strong accuracy while remaining
    compact, and all counts are computed from the active system size.

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        layers (int, optional): number of ansatz layers L. Default: 2
        xy_passes (int, optional): number of XY scaffold passes per layer (Two-Pass XY => 2). Default: 2
        pre_layers (int, optional): number of OO/VV pre-rotation layers. Default: 1
        include_scaffold (bool, optional): include XY scaffold. Default: True
        include_heisenberg (bool, optional): include Heisenberg micro-units. Default: True
        include_pair_transport (bool, optional): include parity-split pair transport. Default: True
        include_echo_xy (bool, optional): include independent echo for XY scaffold. Default: True
        include_echo_heisenberg (bool, optional): include independent echo for Heisenberg. Default: True
        include_echo_pair (bool, optional): include independent echo for pair transport. Default: True
        include_echo_jastrow (bool, optional): include independent echo for scalar Jastrow. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        xy_passes: int = 2,
        pre_layers: int = 1,
        include_scaffold: bool = True,
        include_heisenberg: bool = True,
        include_pair_transport: bool = True,
        include_echo_xy: bool = True,
        include_echo_heisenberg: bool = True,
        include_echo_pair: bool = True,
        include_echo_jastrow: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes from allowed API
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_so = self.n_qubits
        self.n_spatial = max(0, n_so // 2)

        # electrons for HF reference (prefer active if available)
        n_elec_active = self.hamiltonian.get_active_electrons()
        if isinstance(n_elec_active, int) and 0 < n_elec_active <= n_so:
            self.n_elec = n_elec_active
        else:
            self.n_elec = min(self.hamiltonian.get_electrons(), n_so)

        # hyperparameters
        self.layers = max(1, int(layers))
        self.xy_passes = max(1, int(xy_passes))
        self.pre_layers = max(0, int(pre_layers))
        self.include_scaffold = bool(include_scaffold)
        self.include_heisenberg = bool(include_heisenberg)
        self.include_pair_transport = bool(include_pair_transport)
        self.include_echo_xy = bool(include_echo_xy)
        self.include_echo_heisenberg = bool(include_echo_heisenberg)
        self.include_echo_pair = bool(include_echo_pair)
        self.include_echo_jastrow = bool(include_echo_jastrow)

        # helper lambdas for wires of a spatial orbital
        def a(site: int) -> int:
            return 2 * site

        def b(site: int) -> int:
            return 2 * site + 1

        self._alpha = a
        self._beta = b

        # spatial partition: occupied/virtual (closed-shell HF assumption)
        occ_sp = min(self.n_spatial, max(0, self.n_elec // 2))
        virt_sp = max(0, self.n_spatial - occ_sp)
        self.occ_sites = list(range(occ_sp))
        self.virt_sites = list(range(occ_sp, occ_sp + virt_sp))

        # neighbor edges in spatial index line
        self.edges_nn = [(i, i + 1) for i in range(max(0, self.n_spatial - 1))]

        # OO/VV neighbor edges for pre-rotations
        self.edges_occ = [(self.occ_sites[i], self.occ_sites[i + 1]) for i in range(max(0, len(self.occ_sites) - 1))]
        self.edges_virt = [
            (self.virt_sites[i], self.virt_sites[i + 1]) for i in range(max(0, len(self.virt_sites) - 1))
        ]

        # XY scaffold: matched occupied-virtual pairs by index
        scaffold_count = min(len(self.occ_sites), len(self.virt_sites))
        self.scaffold_pairs = [(self.occ_sites[i], self.virt_sites[i]) for i in range(scaffold_count)]

        # parameter counting per layer
        n_pre = self.pre_layers * (len(self.edges_occ) + len(self.edges_virt))
        n_xy = (len(self.scaffold_pairs) * self.xy_passes) if self.include_scaffold else 0
        # Scalar Jastrow: zeta_global (chemical), eta_on_site per site, lambda_inter per spatial edge
        n_jastrow = 1 + self.n_spatial + len(self.edges_nn)
        n_heis = len(self.edges_nn) if self.include_heisenberg else 0
        n_pair = len(self.edges_nn) if self.include_pair_transport else 0

        n_echo = 0
        if self.include_echo_xy and self.include_scaffold:
            n_echo += len(self.scaffold_pairs)
        if self.include_echo_heisenberg and self.include_heisenberg:
            n_echo += len(self.edges_nn)
        if self.include_echo_pair and self.include_pair_transport:
            n_echo += len(self.edges_nn)
        if self.include_echo_jastrow:
            # echo Jastrow uses three global scalars: zeta_echo, lambda_echo, eta_echo
            n_echo += 3

        per_layer = n_pre + n_xy + n_jastrow + n_heis + n_pair + n_echo
        self.n_params = self.layers * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB–SU2–H2site–IBR–XYscaf–2XY–AGPpar ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # Prepare HF reference (fill first n_elec spin-orbitals)
        for w in range(self.n_elec):
            qml.PauliX(wires=w)

        idx = 0

        # local helpers (closure captures self)
        def apply_xy_scaffold(angles):
            k = 0
            for (i_site, a_site) in self.scaffold_pairs:
                theta = angles[k]
                k += 1
                # alpha and beta tied
                qml.SingleExcitation(phi=theta, wires=[self._alpha(i_site), self._alpha(a_site)])
                qml.SingleExcitation(phi=theta, wires=[self._beta(i_site), self._beta(a_site)])

        def apply_heisenberg_block(angles):
            k = 0
            for (i_site, j_site) in self.edges_nn:
                xi = angles[k]
                k += 1
                # two cross-spin XY exponentials per pair
                qml.SingleExcitation(phi=xi, wires=[self._alpha(i_site), self._beta(j_site)])
                qml.SingleExcitation(phi=xi, wires=[self._beta(i_site), self._alpha(j_site)])

        def apply_pair_block(angles):
            k = 0
            for (p, q) in self.edges_nn:
                kappa = angles[k]
                k += 1
                # Double excitation rotates |1100> <-> |0011| over [pα, pβ, qα, qβ]
                qml.DoubleExcitation(phi=kappa, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

        def apply_scalar_jastrow(zeta_global, lambda_global, eta_global):
            # global chemical shift ~ sum (n-1) -> equivalent Z rotations up to phase
            for w in range(self.n_qubits):
                qml.RZ(phi=zeta_global / 2.0, wires=w)
            # on-site ZZ with shared eta across sites (echo version uses this)
            for s in range(self.n_spatial):
                qml.PauliRot(theta=-2.0 * eta_global, pauli_word="ZZ", wires=[self._alpha(s), self._beta(s)])
            # inter-site ZZ across all spin combinations with shared lambda
            for (p, q) in self.edges_nn:
                for u in (self._alpha(p), self._beta(p)):
                    for v in (self._alpha(q), self._beta(q)):
                        qml.PauliRot(theta=-2.0 * lambda_global, pauli_word="ZZ", wires=[u, v])

        for _L in range(self.layers):
            # OO/VV pre-rotations (alpha/beta tied), possibly repeated pre_layers times
            for _d in range(self.pre_layers):
                # occupied sector Givens
                for (i_site, j_site) in self.edges_occ:
                    angle = params[idx]
                    idx += 1
                    qml.SingleExcitation(phi=angle, wires=[self._alpha(i_site), self._alpha(j_site)])
                    qml.SingleExcitation(phi=angle, wires=[self._beta(i_site), self._beta(j_site)])
                # virtual sector Givens
                for (i_site, j_site) in self.edges_virt:
                    angle = params[idx]
                    idx += 1
                    qml.SingleExcitation(phi=angle, wires=[self._alpha(i_site), self._alpha(j_site)])
                    qml.SingleExcitation(phi=angle, wires=[self._beta(i_site), self._beta(j_site)])

            # XY scaffold (two-pass or more)
            if self.include_scaffold and len(self.scaffold_pairs) > 0:
                for _pass in range(self.xy_passes):
                    pass_angles = []
                    for _ in self.scaffold_pairs:
                        pass_angles.append(params[idx])
                        idx += 1
                    apply_xy_scaffold(pass_angles)

            # Scalar Jastrow (detailed: zeta_global, on-site etas per-site, inter-site lambdas per-edge)
            zeta_global = params[idx]
            idx += 1
            # on-site eta per site
            eta_site = []
            for _ in range(self.n_spatial):
                eta_site.append(params[idx])
                idx += 1
            # inter-site lambda per spatial edge
            lambda_edges = []
            for _ in self.edges_nn:
                lambda_edges.append(params[idx])
                idx += 1

            # apply chemical potential
            for w in range(self.n_qubits):
                qml.RZ(phi=zeta_global / 2.0, wires=w)
            # on-site ZZ with per-site parameters
            for s, eta_s in enumerate(eta_site):
                qml.PauliRot(theta=-2.0 * eta_s, pauli_word="ZZ", wires=[self._alpha(s), self._beta(s)])
            # inter-site ZZ across spin combinations with per-edge lambdas
            for (edge_idx, (p, q)) in enumerate(self.edges_nn):
                lam = lambda_edges[edge_idx]
                for u in (self._alpha(p), self._beta(p)):
                    for v in (self._alpha(q), self._beta(q)):
                        qml.PauliRot(theta=-2.0 * lam, pauli_word="ZZ", wires=[u, v])

            # Heisenberg micro-units
            if self.include_heisenberg and len(self.edges_nn) > 0:
                heis_angles = []
                for _ in self.edges_nn:
                    heis_angles.append(params[idx])
                    idx += 1
                apply_heisenberg_block(heis_angles)

            # Pair transport (AGP-like)
            if self.include_pair_transport and len(self.edges_nn) > 0:
                pair_angles = []
                for _ in self.edges_nn:
                    pair_angles.append(params[idx])
                    idx += 1
                apply_pair_block(pair_angles)

            # Independent DAH echo blocks (adjoint of independently-parameterized sub-blocks)
            if self.include_echo_xy and self.include_scaffold and len(self.scaffold_pairs) > 0:
                echo_xy_angles = []
                for _ in self.scaffold_pairs:
                    echo_xy_angles.append(params[idx])
                    idx += 1
                qml.adjoint(apply_xy_scaffold)(echo_xy_angles)

            if self.include_echo_heisenberg and self.include_heisenberg and len(self.edges_nn) > 0:
                echo_heis_angles = []
                for _ in self.edges_nn:
                    echo_heis_angles.append(params[idx])
                    idx += 1
                qml.adjoint(apply_heisenberg_block)(echo_heis_angles)

            if self.include_echo_pair and self.include_pair_transport and len(self.edges_nn) > 0:
                echo_pair_angles = []
                for _ in self.edges_nn:
                    echo_pair_angles.append(params[idx])
                    idx += 1
                qml.adjoint(apply_pair_block)(echo_pair_angles)

            if self.include_echo_jastrow:
                zeta_echo = params[idx]
                idx += 1
                lambda_echo = params[idx]
                idx += 1
                eta_echo = params[idx]
                idx += 1
                qml.adjoint(apply_scalar_jastrow)(zeta_echo, lambda_echo, eta_echo)
