from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class HK_APSJ0_3C_ABC_iSEP_APSJ_PF_PRC_pF_v2_Ansatz(BaseVQEAnsatz):
    """Restored HF-XY Kick + Dual Star-J with 3-Cycle Backbone, Pair-Doubles,
    ABC Independent Plaquettes, Pair-Forest, Per-Layer Pair-Ring Coupler and pFSWAP (refined v2).

    This ansatz is number- and spin-conserving, and adapts automatically to any number of qubits.

    Hyperparameters are set to safe, accuracy-oriented defaults consistent with the design.
    Trainable parameters are provided via the `params` vector at runtime.

    Args:
        device: target device wrapper (unused here, stored by BaseVQEAnsatz)
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        n_layers (int | None): number of layers L; if None, chosen automatically
        rho_m (float): mixer sparsity ratio in [0,1]
        use_pfswap (bool): enable pseudo-FSWAP per selected pair (2 angles per pair)
        pre_kick_delta (float): fixed small XY kick angle for preamble (radians)
        pre_apsj_zeta (float): fixed small APSJ preamble density-phase angle
        ring_alt_alpha (float): small alternating modulation for ring coupler
        k_top (int | None): number of virtuals per occupied used in APSJ (if None, auto= min(2, n_vir))
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int | None = None,
        rho_m: float = 0.5,
        use_pfswap: bool = True,
        pre_kick_delta: float = 0.02,
        pre_apsj_zeta: float = 0.015,
        ring_alt_alpha: float = 0.05,
        k_top: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via allowed methods
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orbitals = self.n_qubits
        n_spatial = max(1, n_spin_orbitals // 2)
        nelec = int(self.hamiltonian.get_electrons())

        # Restricted filling heuristic (robust for even/odd):
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        self.n_occ_both_spatial = min(n_alpha, n_beta, n_spatial)
        self.n_occ_spatial = max(n_alpha, n_beta)
        self.n_vir_spatial = max(0, n_spatial - self.n_occ_both_spatial)

        # Spatial-to-wire mapping (interleaved spin: (p_alpha=2p, p_beta=2p+1))
        def awire(p: int) -> int:
            return 2 * p

        def bwire(p: int) -> int:
            return 2 * p + 1

        self.awire = awire
        self.bwire = bwire

        # Define occupied (double-occupied) and virtual spatial orbitals
        self.occ_spatial: List[int] = list(range(self.n_occ_both_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_both_spatial, n_spatial))

        # Base pair set between double-occupied and virtual orbitals
        self.n_pairs = min(self.n_occ_both_spatial, self.n_vir_spatial)
        self.pairs0: List[Tuple[int, int]] = [
            (self.occ_spatial[i], self.vir_spatial[i]) for i in range(self.n_pairs)
        ]

        # 3-cycle backbone matchings (deterministic rotations over virtuals)
        self.backbone_cycles: List[List[Tuple[int, int]]] = []
        for c in range(3):
            if self.n_vir_spatial > 0:
                offset = (c * max(1, self.n_vir_spatial // 3)) % max(1, self.n_vir_spatial)
                cyc = []
                for i in range(self.n_pairs):
                    v = self.vir_spatial[(i + offset) % self.n_vir_spatial]
                    cyc.append((self.occ_spatial[i], v))
                self.backbone_cycles.append(cyc)
            else:
                self.backbone_cycles.append([])

        # ABC partition of pairs0
        self.groupA = [self.pairs0[i] for i in range(0, self.n_pairs, 3)]
        self.groupB = [self.pairs0[i] for i in range(1, self.n_pairs, 3)]
        self.groupC = [self.pairs0[i] for i in range(2, self.n_pairs, 3)]

        # Plaquettes within each group (non-overlapping consecutive pairs)
        self.plaquettes: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for grp in (self.groupA, self.groupB, self.groupC):
            for k in range(0, len(grp) - 1, 2):
                self.plaquettes.append((grp[k], grp[k + 1]))
        self.n_plaquettes = len(self.plaquettes)

        # Pair-forest: simple chain over pairs0
        self.forest_edges: List[Tuple[int, int]] = []  # indices into pairs0
        if self.n_pairs > 1:
            self.forest_edges = [(i, i + 1) for i in range(self.n_pairs - 1)]
        self.n_forest_edges = len(self.forest_edges)

        # Ring edges over pairs0 (wrap-around)
        self.ring_edges: List[Tuple[int, int]] = []
        for i in range(self.n_pairs):
            self.ring_edges.append((i, (i + 1) % max(1, self.n_pairs)))
        self.s_ring = [1 if (i % 2 == 0) else -1 for i in range(len(self.ring_edges))]

        # Mixer edges: sparse subset of pairs0
        self.rho_m = max(0.0, min(1.0, float(rho_m)))
        self.mcount = int(math.floor(self.rho_m * self.n_pairs)) if self.n_pairs > 0 else 0
        self.mixer_edges: List[Tuple[int, int]] = self.pairs0[: self.mcount]
        # Low-rank patterns p1 (alternating), p2 (zero-mean ramp)
        if self.mcount > 0:
            p1 = [1 if (i % 2 == 0) else -1 for i in range(self.mcount)]
            mean_p2 = (self.mcount - 1) / 2.0
            p2 = [float(i) - mean_p2 for i in range(self.mcount)]
        else:
            p1, p2 = [], []
        self.pattern_p1 = p1
        self.pattern_p2 = p2

        # In-layer APSJ: top-k virtuals per occupied (uniform weights in absence of integrals)
        if k_top is None:
            self.k_top = min(2, self.n_vir_spatial)
        else:
            self.k_top = max(0, min(int(k_top), self.n_vir_spatial))
        self.top_virtuals_per_occ: List[List[int]] = []
        for i in self.occ_spatial:
            self.top_virtuals_per_occ.append(self.vir_spatial[: self.k_top])

        # Layer count default per idea: max(2, min(8, ceil(N_pairs/4)))
        if n_layers is None:
            L_default = max(2, min(8, math.ceil(max(1, self.n_pairs) / 4)))
            self.n_layers = int(L_default)
        else:
            self.n_layers = max(1, int(n_layers))

        # Preamble fixed angles
        self.pre_kick_delta = float(pre_kick_delta)
        self.pre_apsj_zeta = float(pre_apsj_zeta)
        self.use_pfswap = bool(use_pfswap)
        self.ring_alt_alpha = float(ring_alt_alpha)

        # Parameter counting (per layer)
        backbone_per_layer = sum(len(cyc) for cyc in self.backbone_cycles[:1])  # placeholder, see below
        # We apply exactly one of the 3 cycles per layer -> size equals n_pairs
        backbone_per_layer = self.n_pairs
        backbone_3cycle = 3 * self.n_pairs  # parameters distributed over 3 layers, but per layer we select one cycle
        # To keep per-layer accounting explicit with one selected cycle, we count only n_pairs per layer
        backbone_selected = self.n_pairs

        pair_doubles = self.n_pairs
        plaquettes = self.n_plaquettes
        apsj = (self.n_occ_both_spatial if self.k_top > 0 else 0)
        mixer = self.mcount
        lowrank_offsets = 2 if self.mcount > 0 else 0
        forest = self.n_forest_edges
        ring = 1 if self.n_pairs > 1 else 1  # keep one shared psi even for N<=1 (won't be used if no edges)
        pfswap = (2 * self.n_pairs) if self.use_pfswap else 0

        self.per_layer_counts = {
            "backbone": backbone_selected,
            "pair_doubles": pair_doubles,
            "plaquettes": plaquettes,
            "apsj": apsj,
            "mixer": mixer,
            "lowrank": lowrank_offsets,
            "forest": forest,
            "ring": ring,
            "pfswap": pfswap,
        }
        total_per_layer = sum(self.per_layer_counts.values())
        self.n_params = self.n_layers * total_per_layer

    def _apply_spin_adapted_single(self, angle: float, i_sp: int, a_sp: int) -> None:
        # Apply SingleExcitation with same angle on alpha and beta channels
        qml.SingleExcitation(phi=angle, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.SingleExcitation(phi=angle, wires=[self.bwire(i_sp), self.bwire(a_sp)])

    def _apply_pair_double(self, angle: float, i_sp: int, a_sp: int) -> None:
        # Pair-conserving fermionic double excitation (i_alpha,i_beta) -> (a_alpha,a_beta)
        qml.FermionicDoubleExcitation(
            weight=angle,
            wires1=[self.awire(i_sp), self.bwire(i_sp)],
            wires2=[self.awire(a_sp), self.bwire(a_sp)],
        )

    def _apply_apsj_density(self, angle: float, i_sp: int, a_sp: int) -> None:
        # Diagonal two-body-like Z-Z phases per spin channel (proxy for (n_i-1) n_a)
        # Small, grouped phases to emulate APSJ effects
        if self.awire(a_sp) < self.n_qubits and self.awire(i_sp) < self.n_qubits:
            qml.IsingZZ(phi=angle, wires=[self.awire(i_sp), self.awire(a_sp)])
        if self.bwire(a_sp) < self.n_qubits and self.bwire(i_sp) < self.n_qubits:
            qml.IsingZZ(phi=angle, wires=[self.bwire(i_sp), self.bwire(a_sp)])

    def _apply_pfswap_block(self, phi1: float, phi2: float, i_sp: int, a_sp: int) -> None:
        # Pseudo-FSWAP using phaseful single-excitation variants on each spin
        qml.SingleExcitationPlus(phi=phi1, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.SingleExcitationMinus(phi=phi2, wires=[self.awire(i_sp), self.awire(a_sp)])
        qml.SingleExcitationPlus(phi=phi1, wires=[self.bwire(i_sp), self.bwire(a_sp)])
        qml.SingleExcitationMinus(phi=phi2, wires=[self.bwire(i_sp), self.bwire(a_sp)])

    def _prepare_hf(self) -> None:
        # Prepare HF occupation by flipping the first n_alpha alpha and first n_beta beta spins
        # Use BasisState for efficiency and determinism
        nelec = int(self.hamiltonian.get_electrons())
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        bitstring = [0] * self.n_qubits
        # Fill alpha then beta according to interleaved mapping
        for p in range(min(n_alpha, self.n_qubits // 2)):
            bitstring[self.awire(p)] = 1
        for p in range(min(n_beta, self.n_qubits // 2)):
            bitstring[self.bwire(p)] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK+APSJ0-3C-ABC-iSEP-APSJ-PF-PRC-pF (refined v2) ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of shape (n_params,)
        """
        # 0) Reference state
        self._prepare_hf()

        # 1) Preamble: small XY kick on pairs0 and small APSJ0 per occupied/top-k virtual
        if self.n_pairs > 0 and abs(self.pre_kick_delta) > 0:
            for (i_sp, a_sp) in self.pairs0:
                self._apply_spin_adapted_single(self.pre_kick_delta, i_sp, a_sp)
        if self.k_top > 0 and abs(self.pre_apsj_zeta) > 0:
            for i_sp, virt_list in zip(self.occ_spatial, self.top_virtuals_per_occ):
                for a_sp in virt_list:
                    self._apply_apsj_density(self.pre_apsj_zeta, i_sp, a_sp)

        # Helper to read params sequentially
        idx = 0
        per = self.per_layer_counts

        for l in range(self.n_layers):
            # 2) Select one backbone cycle by layer (3-cycle backbone)
            cyc_idx = l % 3
            cycle_pairs = self.backbone_cycles[cyc_idx] if cyc_idx < len(self.backbone_cycles) else []
            for _ in range(per["backbone"]):
                if idx >= len(params):
                    return
                angle = params[idx]
                idx += 1
                # Map parameter to corresponding pair in this cycle
                if len(cycle_pairs) == 0:
                    continue
                k = (_ % len(cycle_pairs))
                i_sp, a_sp = cycle_pairs[k]
                self._apply_spin_adapted_single(angle, i_sp, a_sp)

            # 3) Pair-doubles on base pairs
            for t in range(per["pair_doubles"]):
                if idx >= len(params):
                    return
                angle = params[idx]
                idx += 1
                if t < self.n_pairs:
                    i_sp, a_sp = self.pairs0[t]
                    self._apply_pair_double(angle, i_sp, a_sp)

            # 4) ABC plaquettes (diagonal couplers proxy)
            for t in range(per["plaquettes"]):
                if idx >= len(params):
                    return
                angle = params[idx]
                idx += 1
                if t < self.n_plaquettes:
                    (i1, a1), (i2, a2) = self.plaquettes[t]
                    # Couple virtual-virtual (alpha/beta) as a diagonal proxy
                    self._apply_apsj_density(angle, a1, a2)

            # 5) In-layer APSJ per occupied (weights uniform over top-k)
            if per["apsj"] > 0:
                for t in range(per["apsj"]):
                    if idx >= len(params):
                        return
                    amp = params[idx]
                    idx += 1
                    if t < len(self.occ_spatial):
                        i_sp = self.occ_spatial[t]
                        virt_list = self.top_virtuals_per_occ[t]
                        if len(virt_list) > 0:
                            w = 1.0 / float(len(virt_list))
                            for a_sp in virt_list:
                                self._apply_apsj_density(amp * w, i_sp, a_sp)

            # 6) Sparse mixer with low-rank perturbations
            mixer_angles: List[float] = []
            for t in range(per["mixer"]):
                if idx >= len(params):
                    return
                mixer_angles.append(params[idx])
                idx += 1
            c1 = c2 = 0.0
            if per["lowrank"] == 2:
                if idx + 1 >= len(params):
                    return
                c1 = params[idx]
                c2 = params[idx + 1]
                idx += 2
            for e, (i_sp, a_sp) in enumerate(self.mixer_edges):
                base = mixer_angles[e]
                delta = 0.0
                if self.pattern_p1:
                    delta += c1 * self.pattern_p1[e]
                if self.pattern_p2:
                    delta += c2 * self.pattern_p2[e]
                self._apply_spin_adapted_single(base + delta, i_sp, a_sp)

            # 7) Pair-forest bridges (XY-like via number-conserving single excitations on virtual-virtual)
            for t in range(per["forest"]):
                if idx >= len(params):
                    return
                angle = params[idx]
                idx += 1
                j, k = self.forest_edges[t]
                i1, a1 = self.pairs0[j]
                i2, a2 = self.pairs0[k]
                # Couple virtuals of neighboring pairs (alpha and beta)
                qml.SingleExcitation(phi=angle, wires=[self.awire(a1), self.awire(a2)])
                qml.SingleExcitation(phi=angle, wires=[self.bwire(a1), self.bwire(a2)])

            # 8) Pair-ring coupler (shared psi with small alternating modulation)
            if per["ring"] >= 1 and len(self.ring_edges) > 0:
                if idx >= len(params):
                    return
                psi = params[idx]
                idx += 1
                for e, (j, k) in enumerate(self.ring_edges):
                    if self.n_pairs < 2:
                        continue
                    _, a1 = self.pairs0[j]
                    _, a2 = self.pairs0[k]
                    mod = 1.0 + self.ring_alt_alpha * (self.s_ring[e] if e < len(self.s_ring) else 1)
                    theta = psi * mod
                    qml.SingleExcitation(phi=theta, wires=[self.awire(a1), self.awire(a2)])
                    qml.SingleExcitation(phi=theta, wires=[self.bwire(a1), self.bwire(a2)])

            # 9) pFSWAP blocks per pair (two angles per pair)
            if self.use_pfswap:
                for t in range(self.n_pairs):
                    if idx + 1 >= len(params):
                        return
                    phi1 = params[idx]
                    phi2 = params[idx + 1]
                    idx += 2
                    i_sp, a_sp = self.pairs0[t]
                    self._apply_pfswap_block(phi1, phi2, i_sp, a_sp)

        # End of circuit (no measurements here)
