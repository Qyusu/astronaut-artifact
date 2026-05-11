from typing import Dict, List, Optional, Tuple, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVCorePairRingAXYJLapInterleavedBoosterAnsatz(BaseVQEAnsatz):
    """OV-CORE + Pair-Ring AXY-JLap (Interleaved Booster) ansatz.

    Number-conserving, spin-adapted, topology-aware design with:
      - |HF> prep
      - U_fiber: neighbor spin-adapted Givens chain
      - U_core: two-color NN XY ring (tied angles, floor bias)
      - U_OV: occupied→virtual XY (distance-binned, floor bias)
      - U_pair,ring: NN pair exchange, always-on (floor bias)
      - L interleaved blocks of: U_AXY (complex Givens XY), U_boost (distance-tying), U_JLap (ZZ Jastrow)
      - U_pair,screen: screened pair exchange, applied after first AXY block
      - U_pair,OV (optional): OV pair exchange (distance-binned)

    Defaults are automatically derived from Hamiltonian sizes and aim for high accuracy with modest cost.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        delta_xy: Optional[int] = None,
        delta_pair: Optional[int] = 2,
        D_max: Optional[int] = None,
        theta_floor: float = 0.03,
        tie_irrep_jastrow: bool = True,
        enable_booster: bool = True,
        enable_pair_ov: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orb: int = max(self.n_qubits, 0)
        self.n_spatial: int = self.n_spin_orb // 2
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(ne_act, self.n_spin_orb))
        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)

        # Hyperparameters
        self.theta_floor: float = float(theta_floor)
        if L is None:
            # modest depth scaling
            if self.n_spin_orb <= 30:
                self.L = 2
            elif self.n_spin_orb <= 80:
                self.L = 3
            else:
                self.L = 3
        else:
            self.L = int(L)
        if delta_xy is None:
            self.delta_xy = max(1, min(4, int(round(0.1 * max(1, self.n_spatial)))))
        else:
            self.delta_xy = int(delta_xy)
        if delta_pair is None:
            self.delta_pair = 2
        else:
            self.delta_pair = int(delta_pair)
        if self.n_spatial <= 1:
            auto_D = 0
        else:
            auto_D = int(min(3, math.ceil(math.log2(self.n_spatial))))
        self.D_max: int = int(D_max) if D_max is not None else auto_D
        self.tie_irrep_jastrow: bool = bool(tie_irrep_jastrow)
        self.enable_booster: bool = bool(enable_booster)
        # heuristic: enable OV pair if reasonably balanced occ/virt and nontrivial sizes
        if enable_pair_ov is None:
            self.enable_pair_ov = bool(self.n_occ_spatial >= 2 and (self.n_spatial - self.n_occ_spatial) >= 2)
        else:
            self.enable_pair_ov = bool(enable_pair_ov)

        # wire helpers (interleaved spin ordering)
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Build topology (edges and bins)
        self._prepare_topology()
        # Build parameter layout and count
        self._build_param_layout()

    # ---------------------------- topology utilities ----------------------------
    def _ring_edges_spatial(self) -> List[Tuple[int, int]]:
        if self.n_spatial < 2:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = (p + 1) % self.n_spatial
            a, b = (p, q) if p < q else (q, p)
            if a != b:
                edges.append((a, b))
        return sorted(list(set(edges)))

    def _edges_at_distance(self, d: int) -> List[Tuple[int, int]]:
        if self.n_spatial < 2 or d <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = (p + d) % self.n_spatial
            a, b = (p, q) if p < q else (q, p)
            if a != b:
                edges.append((a, b))
        return sorted(list(set(edges)))

    def _distance_ring(self, p: int, q: int) -> int:
        dp = abs(p - q)
        return min(dp, self.n_spatial - dp) if self.n_spatial > 0 else 0

    def _degree_capped_select(self, candidate_bins: Dict[int, List[Tuple[int, int]]], degree_cap: int) -> Dict[int, List[Tuple[int, int]]]:
        deg = {i: 0 for i in range(self.n_spatial)}
        selected: Dict[int, List[Tuple[int, int]]] = {d: [] for d in candidate_bins}
        for d in sorted(candidate_bins.keys()):
            for (p, q) in candidate_bins[d]:
                if deg[p] < degree_cap and deg[q] < degree_cap:
                    selected[d].append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return {d: es for d, es in selected.items() if len(es) > 0}

    def _prepare_topology(self) -> None:
        # Core NN ring edges with 2-coloring
        ring_edges = self._ring_edges_spatial()
        color0: List[Tuple[int, int]] = []
        color1: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = (p + 1) % self.n_spatial
            a, b = (p, q) if p < q else (q, p)
            if p % 2 == 0:
                color0.append((a, b))
            else:
                color1.append((a, b))
        color0 = sorted(list(set(color0)))
        # ensure disjoint coloring
        color1 = sorted(list(set([e for e in color1 if e not in color0])))
        self.core_color0 = color0
        self.core_color1 = color1
        self.ring_edges = ring_edges

        # XY candidates up to D_max
        xy_candidates: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, max(1, self.D_max) + 1):
            xy_candidates[d] = self._edges_at_distance(d)
        self.xy_bins_selected = self._degree_capped_select(xy_candidates, self.delta_xy)
        self.xy_bins_sorted = sorted(self.xy_bins_selected.keys())

        # Pair-screen candidates distances >=2
        pair_candidates: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(2, max(1, self.D_max) + 1):
            pair_candidates[d] = self._edges_at_distance(d)
        pair_sel = self._degree_capped_select(pair_candidates, self.delta_pair)
        # Budget limit
        N = max(1, self.n_spatial)
        K_target = int(min(math.ceil(1.5 * N), sum(len(v) for v in pair_sel.values())))
        kept: Dict[int, List[Tuple[int, int]]] = {}
        cnt = 0
        for d in sorted(pair_sel.keys()):
            kept[d] = []
            for e in pair_sel[d]:
                if cnt < K_target:
                    kept[d].append(e)
                    cnt += 1
        self.pair_bins_selected = {d: es for d, es in kept.items() if len(es) > 0}
        self.pair_bins_sorted = sorted(self.pair_bins_selected.keys())

        # OV edges (occupied to virtual), distance-binned
        self.ov_bins_edges: Dict[int, List[Tuple[int, int]]] = {}
        if self.n_occ_spatial > 0 and (self.n_spatial - self.n_occ_spatial) > 0:
            nvirt = self.n_spatial - self.n_occ_spatial
            maxd = max(1, self.D_max)
            for i in range(self.n_occ_spatial):
                for off in range(1, maxd + 1):
                    a = self.n_occ_spatial + ((i + off - 1) % nvirt)
                    d = self._distance_ring(i, a)
                    if d == 0:
                        continue
                    u, v = (i, a) if i < a else (a, i)
                    self.ov_bins_edges.setdefault(d, [])
                    if (u, v) not in self.ov_bins_edges[d]:
                        self.ov_bins_edges[d].append((u, v))
        self.ov_bins_edges = {d: es for d, es in self.ov_bins_edges.items() if len(es) > 0}
        self.ov_bins_sorted = sorted(self.ov_bins_edges.keys())

        # Jastrow edges: union of XY-selected and NN ring (distance-binned)
        j_bins: Dict[int, List[Tuple[int, int]]] = {}
        for d, es in self.xy_bins_selected.items():
            j_bins.setdefault(d, [])
            j_bins[d].extend(es)
        # include NN ring as bin d=1
        if len(self.ring_edges) > 0:
            j_bins.setdefault(1, [])
            for e in self.ring_edges:
                if e not in j_bins[1]:
                    j_bins[1].append(e)
        # include OV edges into their bins for diagonal coupling awareness
        for d, es in self.ov_bins_edges.items():
            j_bins.setdefault(d, [])
            for e in es:
                if e not in j_bins[d]:
                    j_bins[d].append(e)
        self.j_bins_edges = {d: sorted(list(set(es))) for d, es in j_bins.items() if len(es) > 0}
        self.j_bins_sorted = sorted(self.j_bins_edges.keys())

        # Booster distances per layer: d >= 2 up to D_max
        self.booster_distances = [d for d in range(2, max(1, self.D_max) + 1)] if self.enable_booster else []

    # ---------------------------- parameter layout ----------------------------
    def _build_param_layout(self) -> None:
        idx = 0
        self.param_index: Dict[str, Tuple[int, int]] = {}

        # U_fiber: N_spatial-1 chain
        n_fiber = max(0, self.n_spatial - 1)
        self.param_index["fiber_gamma"] = (idx, idx + n_fiber)
        idx += n_fiber

        # U_core two-color (tied)
        self.param_index["core_even"] = (idx, idx + 1)
        idx += 1
        self.param_index["core_odd"] = (idx, idx + 1)
        idx += 1

        # U_OV per OV distance bin
        n_ov_bins = len(self.ov_bins_sorted)
        self.param_index["ov_bins_xy"] = (idx, idx + n_ov_bins)
        idx += n_ov_bins

        # U_pair,ring (tied)
        self.param_index["pair_ring"] = (idx, idx + 1)
        idx += 1

        # U_AXY layers: for each layer, for each XY bin: (amp, phase)
        n_xy_bins = len(self.xy_bins_sorted)
        n_axy_layer = self.L * (2 * n_xy_bins)
        self.param_index["axy_layers"] = (idx, idx + n_axy_layer)
        idx += n_axy_layer

        # U_boost per layer: per distance d>=2 shared param
        n_boost = self.L * len(self.booster_distances)
        self.param_index["boost_layers"] = (idx, idx + n_boost)
        idx += n_boost

        # U_pair,screen per selected pair bin
        n_pair_bins = len(self.pair_bins_sorted)
        self.param_index["pair_screen_bins"] = (idx, idx + n_pair_bins)
        idx += n_pair_bins

        # U_JLap per layer per Jastrow bin
        n_j_bins = len(self.j_bins_sorted)
        n_j_total = self.L * n_j_bins
        self.param_index["jlap_layers"] = (idx, idx + n_j_total)
        idx += n_j_total

        # U_pair,OV (optional) per OV bin
        if self.enable_pair_ov:
            self.param_index["pair_ov_bins"] = (idx, idx + n_ov_bins)
            idx += n_ov_bins
        else:
            self.param_index["pair_ov_bins"] = (idx, idx)

        self.n_params = idx

    # ---------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # helpers
        def sl(key: str) -> Tuple[int, int]:
            return self.param_index[key]

        # Prepare |HF>: fill first n_electrons spin-orbitals
        for w in range(min(self.n_electrons, self.n_spin_orb)):
            qml.X(wires=w)

        def wires_spatial_pair(p: int, q: int) -> List[int]:
            return [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]

        def apply_orbital_rotation(phi_val: float, p: int, q: int) -> None:
            qml.OrbitalRotation(phi=phi_val, wires=wires_spatial_pair(p, q))

        def apply_double_excitation(phi_val: float, p: int, q: int) -> None:
            qml.DoubleExcitation(phi=phi_val, wires=wires_spatial_pair(p, q))

        def apply_complex_givens(p: int, q: int, amp: float, phase: float) -> None:
            # RZ phases on source, then spin-adapted SingleExcitations, then undo phase
            qml.RZ(phi=phase, wires=2 * p)
            qml.RZ(phi=phase, wires=2 * p + 1)
            qml.SingleExcitation(phi=amp, wires=[2 * p, 2 * q])
            qml.SingleExcitation(phi=amp, wires=[2 * p + 1, 2 * q + 1])
            qml.RZ(phi=-phase, wires=2 * p)
            qml.RZ(phi=-phase, wires=2 * p + 1)

        # parameter slices
        f0, f1 = sl("fiber_gamma")
        ce0, ce1 = sl("core_even")
        co0, co1 = sl("core_odd")
        ov0, ov1 = sl("ov_bins_xy")
        pr0, pr1 = sl("pair_ring")
        ax0, ax1 = sl("axy_layers")
        b0, b1 = sl("boost_layers")
        ps0, ps1 = sl("pair_screen_bins")
        jl0, jl1 = sl("jlap_layers")
        pov0, pov1 = sl("pair_ov_bins")

        # U_fiber
        if self.n_spatial >= 2:
            for t, p in enumerate(range(self.n_spatial - 1)):
                phi = params[f0 + t] if f0 + t < f1 else 0.0
                apply_orbital_rotation(phi_val=phi, p=p, q=p + 1)

        # U_core (two-color NN ring)
        if len(self.core_color0) > 0:
            th_even = self.theta_floor + params[ce0]
            for (p, q) in self.core_color0:
                apply_orbital_rotation(phi_val=th_even, p=p, q=q)
        if len(self.core_color1) > 0:
            th_odd = self.theta_floor + params[co0]
            for (p, q) in self.core_color1:
                apply_orbital_rotation(phi_val=th_odd, p=p, q=q)

        # U_OV (XY mix occ→virt) per distance bin (tied)
        if len(self.ov_bins_sorted) > 0:
            for bi, d in enumerate(self.ov_bins_sorted):
                th_ov = self.theta_floor + params[ov0 + bi]
                for (p, q) in self.ov_bins_edges[d]:
                    apply_orbital_rotation(phi_val=th_ov, p=p, q=q)

        # U_pair,ring (NN pair exchange)
        if len(self.ring_edges) > 0:
            phi_ring = self.theta_floor + params[pr0]
            for (p, q) in self.ring_edges:
                apply_double_excitation(phi_val=phi_ring, p=p, q=q)

        # Interleaved blocks
        n_xy_bins = len(self.xy_bins_sorted)
        n_j_bins = len(self.j_bins_sorted)
        n_boost_d = len(self.booster_distances)
        for l in range(self.L):
            # U_AXY layer l
            for bi, d in enumerate(self.xy_bins_sorted):
                amp_idx = ax0 + l * (2 * n_xy_bins) + 2 * bi
                phs_idx = amp_idx + 1
                amp = self.theta_floor + params[amp_idx]
                phase = params[phs_idx]
                for (p, q) in self.xy_bins_selected[d]:
                    apply_complex_givens(p, q, amp=amp, phase=phase)

            # U_pair,screen only after first AXY block
            if l == 0 and len(self.pair_bins_sorted) > 0:
                for bi, d in enumerate(self.pair_bins_sorted):
                    phi_ps = params[ps0 + bi]
                    for (p, q) in self.pair_bins_selected[d]:
                        apply_double_excitation(phi_val=phi_ps, p=p, q=q)

            # U_boost layer l (shared per distance d>=2)
            if n_boost_d > 0:
                for di, d in enumerate(self.booster_distances):
                    lam = params[b0 + l * n_boost_d + di]
                    for (p, q) in self._edges_at_distance(d):
                        apply_orbital_rotation(phi_val=lam, p=p, q=q)

            # U_JLap layer l (IsingZZ on alpha/alpha and beta/beta)
            if n_j_bins > 0:
                for bi, d in enumerate(self.j_bins_sorted):
                    phi_j = params[jl0 + l * n_j_bins + bi]
                    for (p, q) in self.j_bins_edges[d]:
                        qml.IsingZZ(phi=phi_j, wires=[2 * p, 2 * q])
                        qml.IsingZZ(phi=phi_j, wires=[2 * p + 1, 2 * q + 1])

        # Optional U_pair,OV (OV pair exchange) after blocks
        if pov1 - pov0 > 0:
            for bi, d in enumerate(self.ov_bins_sorted):
                phi_pov = params[pov0 + bi]
                for (p, q) in self.ov_bins_edges[d]:
                    apply_double_excitation(phi_val=phi_pov, p=p, q=q)
