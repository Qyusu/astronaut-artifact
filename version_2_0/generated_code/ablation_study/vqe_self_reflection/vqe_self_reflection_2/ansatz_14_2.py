from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class HK_PSJ0_Trial12_ABC_aAPSJ_PF_PRC_pF_Ansatz(BaseVQEAnsatz):
    """HF-XY Kick + per-Occupied Star-J Preamble; Trial-12 Core with ABC Plaquettes;
    Adaptive APSJ(γ per-irrep) & Pair-Forest + Per-Layer Pair-Ring; pFSWAP.

    Design is number- and spin-conserving, independent of the number of qubits.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        n_layers: number of layers (if None, auto = max(2, ceil(N_pairs/4)))
        tie_ring: if True, a single shared ring parameter is used for all layers
        rho_m: mixer sparsity ratio (auto typical: min(0.5, 8/N_pairs) with floor 0.1)
        pre_kick_delta: small HF-XY kick angle (radians)
        pre_apsj_zeta: small preamble APSJ angle (radians)
        gamma_global: per-irrep APSJ virtual-virtual scale (fixed scalar)
        k_top: number of virtuals per occupied in APSJ terms (if None, auto)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int | None = None,
        tie_ring: bool = True,
        rho_m: float | None = None,
        pre_kick_delta: float = 0.02,
        pre_apsj_zeta: float = 0.02,
        gamma_global: float = 0.05,
        k_top: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.n_qubits
        n_spatial = max(1, n_spin_orb // 2)
        nelec = int(self.hamiltonian.get_electrons())

        # Restricted reference occupation
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        self.n_occ_both_spatial = min(n_alpha, n_beta, n_spatial)
        self.n_vir_spatial = max(0, n_spatial - self.n_occ_both_spatial)

        # Spin-interleaved mapping helpers
        def awire(p: int) -> int:
            return 2 * p

        def bwire(p: int) -> int:
            return 2 * p + 1

        self.awire = awire
        self.bwire = bwire

        # Occupied/virtual spatial orbital indices (double-occupied occ region)
        self.occ_spatial: List[int] = list(range(self.n_occ_both_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_both_spatial, n_spatial))

        # Base pair list (i -> a) length N_pairs
        self.n_pairs = min(self.n_occ_both_spatial, self.n_vir_spatial)
        self.pairs0: List[Tuple[int, int]] = [
            (self.occ_spatial[i], self.vir_spatial[i]) for i in range(self.n_pairs)
        ]

        # 3-cycle backbone matchings (deterministic round-robin offsets)
        self.backbone_cycles: List[List[Tuple[int, int]]] = []
        for c in range(3):
            cyc: List[Tuple[int, int]] = []
            if self.n_vir_spatial > 0:
                offset = (c * max(1, self.n_vir_spatial // 3)) % max(1, self.n_vir_spatial)
                for i in range(self.n_pairs):
                    v = self.vir_spatial[(i + offset) % max(1, self.n_vir_spatial)]
                    cyc.append((self.occ_spatial[i], v))
            self.backbone_cycles.append(cyc)

        # ABC partition of base pairs
        self.groupA = [self.pairs0[i] for i in range(0, self.n_pairs, 3)]
        self.groupB = [self.pairs0[i] for i in range(1, self.n_pairs, 3)]
        self.groupC = [self.pairs0[i] for i in range(2, self.n_pairs, 3)]

        # Plaquettes: non-overlapping consecutive pairs within each group
        self.plaquettes: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for grp in (self.groupA, self.groupB, self.groupC):
            for k in range(0, len(grp) - 1, 2):
                self.plaquettes.append((grp[k], grp[k + 1]))
        self.n_plaquettes = len(self.plaquettes)

        # Pair-forest: simple chain across pairs0
        self.forest_edges: List[Tuple[int, int]] = []
        if self.n_pairs > 1:
            self.forest_edges = [(i, i + 1) for i in range(self.n_pairs - 1)]
        self.n_forest_edges = len(self.forest_edges)

        # Pair-ring edges over pairs0 (wrap-around)
        self.ring_edges: List[Tuple[int, int]] = []
        for i in range(self.n_pairs):
            if self.n_pairs > 0:
                self.ring_edges.append((i, (i + 1) % self.n_pairs))

        # Mixer edges subset from pairs0 with automatic density if not given
        if rho_m is None:
            # min(0.5, 8/N_pairs) with floor 0.1
            base_ratio = 8.0 / float(max(1, self.n_pairs))
            rho_m_eff = max(0.1, min(0.5, base_ratio))
        else:
            rho_m_eff = max(0.0, min(1.0, float(rho_m)))
        self.rho_m = rho_m_eff
        self.mcount = int(math.floor(self.rho_m * self.n_pairs)) if self.n_pairs > 0 else 0
        self.mixer_edges: List[Tuple[int, int]] = self.pairs0[: self.mcount]

        # Top-k virtuals per occupied for APSJ (uniform weights proxy)
        if k_top is None:
            self.k_top = min(2, self.n_vir_spatial) if self.n_vir_spatial >= 1 else 0
        else:
            self.k_top = max(0, min(int(k_top), self.n_vir_spatial))
        self.top_virtuals_per_occ: List[List[int]] = []
        for _i in self.occ_spatial:
            self.top_virtuals_per_occ.append(self.vir_spatial[: self.k_top])

        # Layer count per heuristic
        if n_layers is None:
            self.n_layers = max(2, math.ceil(max(1, self.n_pairs) / 4))
        else:
            self.n_layers = max(1, int(n_layers))

        # Fixed preamble and global APSJ scalar
        self.pre_kick_delta = float(pre_kick_delta)
        self.pre_apsj_zeta = float(pre_apsj_zeta)
        self.gamma_global = float(gamma_global)
        self.tie_ring = bool(tie_ring)

        # Parameter counting
        per_backbone = self.n_pairs
        per_pair_doubles = self.n_pairs
        per_plaquettes = 3 * self.n_plaquettes  # (eta, zeta, chi) per plaquette
        per_apsj = self.n_occ_both_spatial if self.k_top > 0 else 0
        per_mixer = self.mcount
        per_forest = self.n_forest_edges
        per_ring = 0 if self.tie_ring else 1  # per layer when not tied
        per_pfswap = 2 * self.n_pairs

        per_layer_total = (
            per_backbone
            + per_pair_doubles
            + per_plaquettes
            + per_apsj
            + per_mixer
            + per_forest
            + per_ring
            + per_pfswap
        )

        ring_global = 1 if self.tie_ring and (self.n_pairs > 1) else 0
        self.n_params = self.n_layers * per_layer_total + ring_global

    # ---- Helper application blocks ----
    def _apply_spin_adapted_single(self, angle: float, i_sp: int, a_sp: int) -> None:
        qml.SingleExcitation(phi=angle, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.SingleExcitation(phi=angle, wires=[self.bwire(i_sp), self.bwire(a_sp)])

    def _apply_pair_double(self, angle: float, i_sp: int, a_sp: int) -> None:
        qml.FermionicDoubleExcitation(
            weight=angle,
            wires1=[self.awire(i_sp), self.bwire(i_sp)],
            wires2=[self.awire(a_sp), self.bwire(a_sp)],
        )

    def _apply_apsj_density(self, angle: float, i_sp: int, a_sp: int) -> None:
        # Proxy for (n_i-1) n_a as ZZ couplings per spin channel
        qml.IsingZZ(phi=angle, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.IsingZZ(phi=angle, wires=[self.bwire(i_sp), self.bwire(a_sp)])

    def _apply_virtual_virtual_density(self, angle: float, a1_sp: int, a2_sp: int) -> None:
        qml.IsingZZ(phi=angle, wires=[self.awire(a1_sp), self.awire(a2_sp)])
        qml.IsingZZ(phi=angle, wires=[self.bwire(a1_sp), self.bwire(a2_sp)])

    def _apply_pfswap_block(self, phi1: float, phi2: float, i_sp: int, a_sp: int) -> None:
        # Two-level fermionic SWAP sequence on each spin channel
        qml.FermionicSWAP(phi=phi1, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.FermionicSWAP(phi=phi2, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.FermionicSWAP(phi=phi1, wires=[self.bwire(i_sp), self.bwire(a_sp)])
        qml.FermionicSWAP(phi=phi2, wires=[self.bwire(i_sp), self.bwire(a_sp)])

    def _prepare_hf(self) -> None:
        # Interleaved (alpha, beta) HF reference
        nelec = int(self.hamiltonian.get_electrons())
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        bitstring = [0] * self.n_qubits
        for p in range(min(n_alpha, self.n_qubits // 2)):
            bitstring[self.awire(p)] = 1
        for p in range(min(n_beta, self.n_qubits // 2)):
            bitstring[self.bwire(p)] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

    # ---- Circuit ----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """HK+PSJ0-3C-ABC-iSEP-aAPSJ(γΓ)-PF-PRC-pF ansatz (refined).

        Args:
            params: flat vector of shape (n_params,)
        """
        self._prepare_hf()

        # Preamble: HF-XY kick and per-occupied Star-J APSJ
        if self.n_pairs > 0 and abs(self.pre_kick_delta) > 0:
            for (i_sp, a_sp) in self.pairs0:
                self._apply_spin_adapted_single(self.pre_kick_delta, i_sp, a_sp)
        if self.k_top > 0 and abs(self.pre_apsj_zeta) > 0:
            for idx_occ, i_sp in enumerate(self.occ_spatial):
                virt_list = self.top_virtuals_per_occ[idx_occ]
                for a_sp in virt_list:
                    self._apply_apsj_density(self.pre_apsj_zeta, i_sp, a_sp)

        # Parameter reader
        idx = 0
        psi_global = None
        if self.tie_ring and (self.n_pairs > 1) and len(self.ring_edges) > 0:
            if idx >= len(params):
                return
            psi_global = params[idx]
            idx += 1

        for l in range(self.n_layers):
            # 1) Backbone singles (3-cycle selection)
            cyc_idx = l % 3
            cycle_pairs = self.backbone_cycles[cyc_idx] if cyc_idx < len(self.backbone_cycles) else []
            for t in range(self.n_pairs):
                if idx >= len(params):
                    return
                angle = params[idx]
                idx += 1
                if len(cycle_pairs) == 0:
                    continue
                i_sp, a_sp = cycle_pairs[t % len(cycle_pairs)]
                self._apply_spin_adapted_single(angle, i_sp, a_sp)

            # 2) Pair-doubles on base pairs
            for t in range(self.n_pairs):
                if idx >= len(params):
                    return
                angle = params[idx]
                idx += 1
                i_sp, a_sp = self.pairs0[t]
                self._apply_pair_double(angle, i_sp, a_sp)

            # 3) ABC plaquettes (eta, zeta, chi)
            for p in range(self.n_plaquettes):
                if idx + 2 >= len(params):
                    return
                eta = params[idx]
                zeta = params[idx + 1]
                chi = params[idx + 2]
                idx += 3
                (i1, a1), (i2, a2) = self.plaquettes[p]
                # parallel edges
                self._apply_spin_adapted_single(eta, i1, a1)
                self._apply_spin_adapted_single(eta, i2, a2)
                # diagonal ZZ proxies: +(i1,i2), -(a1,a2)
                qml.IsingZZ(phi=zeta, wires=[self.awire(i1), self.awire(i2)])
                qml.IsingZZ(phi=zeta, wires=[self.bwire(i1), self.bwire(i2)])
                qml.IsingZZ(phi=-zeta, wires=[self.awire(a1), self.awire(a2)])
                qml.IsingZZ(phi=-zeta, wires=[self.bwire(a1), self.bwire(a2)])
                # cross edges
                self._apply_spin_adapted_single(chi, i1, a2)
                self._apply_spin_adapted_single(chi, i2, a1)

            # 4) Adaptive APSJ per occupied, with global gamma scaling on virtual-virtual
            if self.k_top > 0:
                for t in range(self.n_occ_both_spatial):
                    if idx >= len(params):
                        return
                    amp = params[idx]
                    idx += 1
                    i_sp = self.occ_spatial[t]
                    virt_list = self.top_virtuals_per_occ[t]
                    if len(virt_list) > 0:
                        w = 1.0 / float(len(virt_list))
                        for a_sp in virt_list:
                            self._apply_apsj_density(amp * w, i_sp, a_sp)
                        # additional n_{a1} n_{a2} with gamma_global when possible
                        if len(virt_list) >= 2 and abs(self.gamma_global) > 0:
                            a1, a2 = virt_list[0], virt_list[1]
                            self._apply_virtual_virtual_density(self.gamma_global * amp * w, a1, a2)

            # 5) Sparse mixer on subset of pairs
            for e, (i_sp, a_sp) in enumerate(self.mixer_edges):
                if idx >= len(params):
                    return
                ang = params[idx]
                idx += 1
                self._apply_spin_adapted_single(ang, i_sp, a_sp)

            # 6) Pair-forest bridges (virtual-virtual neighbors)
            for fe in range(self.n_forest_edges):
                if idx >= len(params):
                    return
                omega = params[idx]
                idx += 1
                j, k = self.forest_edges[fe]
                _, a1 = self.pairs0[j]
                _, a2 = self.pairs0[k]
                qml.SingleExcitation(phi=omega, wires=[self.awire(a1), self.awire(a2)])
                qml.SingleExcitation(phi=omega, wires=[self.bwire(a1), self.bwire(a2)])

            # 7) Pair-ring coupler (shared psi per layer or global)
            psi = psi_global
            if not self.tie_ring and (self.n_pairs > 1) and len(self.ring_edges) > 0:
                if idx >= len(params):
                    return
                psi = params[idx]
                idx += 1
            if psi is not None and (self.n_pairs > 1):
                for (j, k) in self.ring_edges:
                    _, a1 = self.pairs0[j]
                    _, a2 = self.pairs0[k]
                    qml.SingleExcitation(phi=psi, wires=[self.awire(a1), self.awire(a2)])
                    qml.SingleExcitation(phi=psi, wires=[self.bwire(a1), self.bwire(a2)])

            # 8) pFSWAP sequence per base pair (two angles per pair)
            for t in range(self.n_pairs):
                if idx + 1 >= len(params):
                    return
                phi1 = params[idx]
                phi2 = params[idx + 1]
                idx += 2
                i_sp, a_sp = self.pairs0[t]
                self._apply_pfswap_block(phi1, phi2, i_sp, a_sp)

        # No measurements here
