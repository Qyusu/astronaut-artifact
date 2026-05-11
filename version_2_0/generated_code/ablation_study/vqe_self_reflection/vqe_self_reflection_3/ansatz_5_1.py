from typing import Dict, List, Optional, Tuple, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVCorePairRingAXYJLapAnsatz(BaseVQEAnsatz):
    """OV-CORE + Pair-Ring AXY-JLap ansatz.

    Automatically constructs a number-conserving, topology-aware ansatz with:
      - HF state preparation
      - Shallow spin-adapted Givens fiber (OrbitalRotation on neighboring spatial orbitals)
      - Two-color NN XY ring core (spin-adapted) with small angle floor
      - Mandatory OV mixing layer (spin-adapted)
      - Always-on pair-exchange NN ring (DoubleExcitation, seniority-zero)
      - L layers of complex-Givens XY per screened distance bins (two params/bin: amplitude+phase)
      - Sparse Jastrow (IsingZZ) per distance bin interleaved each layer
      - Optional circulant long-range hopping per distance d>=2 with shared params

    Hyperparameters are auto-computed from Hamiltonian to keep O(N)–O(N log N) scaling.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian
        L (Optional[int]): number of AXY layers; default auto (2 or 3 for larger spaces)
        delta_xy (Optional[int]): degree cap for XY entangler graph; default auto
        delta_pair (Optional[int]): degree cap for pair-screen graph; default 2
        D_max (Optional[int]): maximum spatial distance for screened graphs; default auto = min(3, ceil(log2 N_spatial))
        theta_floor (float): small bias added to mandatory off-diagonal blocks to ensure nonzero gradients
        tie_irrep_jastrow (bool): tie Jastrow by distance bins (kept True by default)
        enable_circulant (bool): enable U_circ distance-hopping with shared params per distance (d>=2)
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
        enable_circulant: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # derived sizes
        self.n_spin_orb: int = max(self.n_qubits, 0)
        self.n_spatial: int = self.n_spin_orb // 2

        # electrons (active if available)
        ne_act = int(self.hamiltonian.get_active_electrons())
        if ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(ne_act, self.n_spin_orb))
        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)

        # hyperparameters
        self.theta_floor: float = float(theta_floor)
        self.enable_circulant: bool = bool(enable_circulant)
        # auto D_max per idea
        if self.n_spatial <= 1:
            auto_D = 0
        else:
            auto_D = int(min(3, math.ceil(math.log2(self.n_spatial))))
        self.D_max: int = int(D_max) if D_max is not None else auto_D
        # degree caps
        if delta_xy is None:
            auto_delta_xy = max(1, min(4, int(round(0.1 * max(1, self.n_spatial)))))
            self.delta_xy = auto_delta_xy
        else:
            self.delta_xy = int(delta_xy)
        if delta_pair is None:
            self.delta_pair = 2
        else:
            self.delta_pair = int(delta_pair)
        # AXY layers
        if L is None:
            self.L: int = 3 if self.n_spatial >= 14 else 2
        else:
            self.L = int(L)
        self.tie_irrep_jastrow: bool = bool(tie_irrep_jastrow)

        # helper lambdas for wires
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # precompute screened/pruned edge sets and binning
        self._prepare_topology()

        # build parameter layout and count
        self._build_param_layout()

    # ----------------------------- topology utilities -----------------------------
    def _ring_edges_spatial(self) -> List[Tuple[int, int]]:
        if self.n_spatial < 2:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = (p + 1) % self.n_spatial
            if p < q:
                edges.append((p, q))
            else:
                edges.append((q, p))
        # unique
        edges = sorted(list(set(edges)))
        return edges

    def _edges_at_distance(self, d: int) -> List[Tuple[int, int]]:
        if self.n_spatial < 2 or d <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = (p + d) % self.n_spatial
            a, b = (p, q) if p < q else (q, p)
            if a != b:
                edges.append((a, b))
        edges = sorted(list(set(edges)))
        return edges

    def _distance_ring(self, p: int, q: int) -> int:
        dp = abs(p - q)
        return min(dp, self.n_spatial - dp) if self.n_spatial > 0 else 0

    def _degree_capped_select(self, candidate_bins: Dict[int, List[Tuple[int, int]]], degree_cap: int) -> Dict[int, List[Tuple[int, int]]]:
        # greedy selection from small to large distance, enforcing degree cap per node
        deg = {i: 0 for i in range(self.n_spatial)}
        selected: Dict[int, List[Tuple[int, int]]] = {d: [] for d in candidate_bins}
        for d in sorted(candidate_bins.keys()):
            for (p, q) in candidate_bins[d]:
                if deg[p] < degree_cap and deg[q] < degree_cap:
                    selected[d].append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        # remove empty bins
        selected = {d: es for d, es in selected.items() if len(es) > 0}
        return selected

    def _prepare_topology(self) -> None:
        # Two-color NN ring edges
        nn_edges = self._ring_edges_spatial()
        color0: List[Tuple[int, int]] = []
        color1: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            q = (p + 1) % self.n_spatial
            edge = (p, q) if p < q else (q, p)
            if p % 2 == 0:
                color0.append(edge)
            else:
                color1.append(edge)
        # uniquify
        self.core_color0 = sorted(list(set(color0)))
        self.core_color1 = sorted(list(set(color1)))

        # Candidate XY edges up to D_max
        xy_candidates: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, max(1, self.D_max) + 1):
            xy_candidates[d] = self._edges_at_distance(d)
        self.xy_bins_selected = self._degree_capped_select(xy_candidates, self.delta_xy)

        # Pair-screen: prefer distances >=2 to complement ring
        pair_candidates: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(2, max(1, self.D_max) + 1):
            pair_candidates[d] = self._edges_at_distance(d)
        pair_selected = self._degree_capped_select(pair_candidates, self.delta_pair)
        # total K_pair budget
        N = max(1, self.n_spatial)
        K_pair_target = int(min(math.ceil(1.5 * N), sum(len(v) for v in pair_selected.values())))
        # trim greedily by distance
        kept: Dict[int, List[Tuple[int, int]]] = {}
        count = 0
        for d in sorted(pair_selected.keys()):
            kept[d] = []
            for e in pair_selected[d]:
                if count < K_pair_target:
                    kept[d].append(e)
                    count += 1
        self.pair_bins_selected = {d: es for d, es in kept.items() if len(es) > 0}

        # OV edges: connect each occupied spatial i to nearby virtual a, binned by distance
        self.ov_bins_edges: Dict[int, List[Tuple[int, int]]] = {}
        if self.n_occ_spatial > 0 and self.n_spatial - self.n_occ_spatial > 0:
            nvirt = self.n_spatial - self.n_occ_spatial
            maxd = max(1, self.D_max)
            for i in range(self.n_occ_spatial):
                # choose up to maxd virtuals by ring distance along spatial ordering
                for off in range(1, maxd + 1):
                    a_idx = (self.n_occ_spatial + (i + off - 1) % nvirt)
                    p, q = (i, a_idx) if i < a_idx else (a_idx, i)
                    d = self._distance_ring(i, a_idx)
                    if d == 0:
                        continue
                    self.ov_bins_edges.setdefault(d, [])
                    e = (p, q)
                    if e not in self.ov_bins_edges[d]:
                        self.ov_bins_edges[d].append(e)
            # clean empty
            self.ov_bins_edges = {d: es for d, es in self.ov_bins_edges.items() if len(es) > 0}
        else:
            self.ov_bins_edges = {}

        # Jastrow edges: reuse XY bins (sparse and distance-binned)
        self.j_bins_edges = dict(self.xy_bins_selected)

        # Circulant long-range distances d>=2 (shared params per d)
        self.circ_distances = [d for d in range(2, max(1, self.D_max) + 1)] if self.enable_circulant else []

    # ----------------------------- parameter layout -----------------------------
    def _build_param_layout(self) -> None:
        idx = 0
        self.param_index: Dict[str, Tuple[int, int]] = {}

        # U_fiber: neighboring spatial orbital rotations (trainable Givens chain)
        n_fiber = max(0, self.n_spatial - 1)
        self.param_index["fiber_gamma"] = (idx, idx + n_fiber)
        idx += n_fiber

        # U_core: two-color NN ring (two shared params)
        self.param_index["core_even"] = (idx, idx + 1)
        idx += 1
        self.param_index["core_odd"] = (idx, idx + 1)
        idx += 1

        # U_OV: one param per OV distance bin present
        self.ov_bins_sorted = sorted(self.ov_bins_edges.keys())
        n_ov = len(self.ov_bins_sorted)
        self.param_index["ov_bins"] = (idx, idx + n_ov)
        idx += n_ov

        # U_pair_ring: single shared parameter
        self.param_index["pair_ring"] = (idx, idx + 1)
        idx += 1

        # U_AXY: for each layer, for each XY distance bin: two params (amp, phase)
        self.xy_bins_sorted = sorted(self.xy_bins_selected.keys())
        n_xy_bins = len(self.xy_bins_sorted)
        n_axylayer = self.L * (2 * n_xy_bins)
        self.param_index["axy_layers"] = (idx, idx + n_axylayer)
        idx += n_axylayer

        # U_pair_screen: one param per selected pair-exchange distance bin
        self.pair_bins_sorted = sorted(self.pair_bins_selected.keys())
        n_pair_bins = len(self.pair_bins_sorted)
        self.param_index["pair_screen_bins"] = (idx, idx + n_pair_bins)
        idx += n_pair_bins

        # U_JLap: per layer, one param per Jastrow distance bin
        self.j_bins_sorted = sorted(self.j_bins_edges.keys())
        n_j_bins = len(self.j_bins_sorted)
        n_j_total = self.L * n_j_bins
        self.param_index["jlap_layers"] = (idx, idx + n_j_total)
        idx += n_j_total

        # U_circ: one shared param per distance d>=2 (optional)
        n_circ = len(self.circ_distances)
        self.param_index["circ_d"] = (idx, idx + n_circ)
        idx += n_circ

        self.n_params: int = idx

    # ----------------------------- circuit -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-CORE + Pair-Ring AXY-JLap ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; use by index only.
        """
        # Helper to extract parameter slices
        def sl(key: str) -> Tuple[int, int]:
            return self.param_index[key]

        # Prepare HF Slater determinant |HF> by flipping first n_electrons spin-orbitals
        for w in range(min(self.n_electrons, self.n_spin_orb)):
            qml.X(wires=w)

        # Spatial-orbital helpers
        def wires_spatial_pair(p: int, q: int) -> List[int]:
            return [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]

        def apply_orbital_rotation(phi_val: float, p: int, q: int) -> None:
            qml.OrbitalRotation(phi=phi_val, wires=wires_spatial_pair(p, q))

        def apply_double_excitation(phi_val: float, p: int, q: int) -> None:
            qml.DoubleExcitation(phi=phi_val, wires=wires_spatial_pair(p, q))

        def apply_complex_givens_spatial(p: int, q: int, amp: float, phase: float) -> None:
            # Complex spin-adapted Givens using per-orbital phase shifters + SingleExcitation on alpha and beta
            # Pre-phase on source spatial orbital p (both spins)
            qml.RZ(phi=phase, wires=self._alpha(p))
            qml.RZ(phi=phase, wires=self._beta(p))
            # Number-conserving mixings on alpha/beta
            qml.SingleExcitation(phi=amp, wires=[self._alpha(p), self._alpha(q)])
            qml.SingleExcitation(phi=amp, wires=[self._beta(p), self._beta(q)])
            # Undo phase to keep locality of complex amplitude
            qml.RZ(phi=-phase, wires=self._alpha(p))
            qml.RZ(phi=-phase, wires=self._beta(p))

        # Parameter indices
        i0, i1 = sl("fiber_gamma")
        j0, j1 = sl("core_even")
        k0, k1 = sl("core_odd")
        o0, o1 = sl("ov_bins")
        pr0, pr1 = sl("pair_ring")
        a0, a1 = sl("axy_layers")
        ps0, ps1 = sl("pair_screen_bins")
        jl0, jl1 = sl("jlap_layers")
        c0, c1 = sl("circ_d")

        # U_fiber: spin-adapted Givens chain across neighboring spatial orbitals
        # keep shallow and linear in N
        if self.n_spatial >= 2:
            for t, p in enumerate(range(self.n_spatial - 1)):
                phi = params[i0 + t] if i0 + t < i1 else 0.0
                apply_orbital_rotation(phi_val=phi, p=p, q=p + 1)

        # U_core: two-color NN XY ring with angle floor bias
        if len(self.core_color0) > 0:
            theta_even = self.theta_floor + params[j0]
            for (p, q) in self.core_color0:
                apply_orbital_rotation(phi_val=theta_even, p=p, q=q)
        if len(self.core_color1) > 0:
            theta_odd = self.theta_floor + params[k0]
            for (p, q) in self.core_color1:
                apply_orbital_rotation(phi_val=theta_odd, p=p, q=q)

        # U_OV: occupied-virtual spin-adapted mixing, tied by distance bins, with small floor
        if len(self.ov_bins_sorted) > 0:
            for bi, d in enumerate(self.ov_bins_sorted):
                theta_ov = self.theta_floor + params[o0 + bi]
                for (p, q) in self.ov_bins_edges[d]:
                    apply_orbital_rotation(phi_val=theta_ov, p=p, q=q)

        # U_pair_ring: always-on NN pair-exchange ring with small floor
        if self.n_spatial >= 2:
            phi_ring = self.theta_floor + params[pr0]
            for (p, q) in self._ring_edges_spatial():
                apply_double_excitation(phi_val=phi_ring, p=p, q=q)

        # Main stack over layers l=1..L
        n_xy_bins = len(self.xy_bins_sorted)
        n_j_bins = len(self.j_bins_sorted)
        for l in range(self.L):
            # U_AXY layer l: complex-Givens per screened bin
            for bi, d in enumerate(self.xy_bins_sorted):
                amp_idx = a0 + l * (2 * n_xy_bins) + 2 * bi
                phs_idx = amp_idx + 1
                amp = self.theta_floor + params[amp_idx]
                phase = params[phs_idx]
                for (p, q) in self.xy_bins_selected[d]:
                    apply_complex_givens_spatial(p, q, amp=amp, phase=phase)

            # U_pair_screen only on first interleave layer (delta_{l1})
            if l == 0 and len(self.pair_bins_sorted) > 0:
                for bi, d in enumerate(self.pair_bins_sorted):
                    phi_pair = params[ps0 + bi]
                    for (p, q) in self.pair_bins_selected[d]:
                        apply_double_excitation(phi_val=phi_pair, p=p, q=q)

            # U_JLap layer l: diagonal correlations per distance bin (IsingZZ on alpha/alpha and beta/beta)
            if n_j_bins > 0:
                for bi, d in enumerate(self.j_bins_sorted):
                    phi_j = params[jl0 + l * n_j_bins + bi]
                    for (p, q) in self.j_bins_edges[d]:
                        # apply to both spins (sparse, bin-tied)
                        qml.IsingZZ(phi=phi_j, wires=[self._alpha(p), self._alpha(q)])
                        qml.IsingZZ(phi=phi_j, wires=[self._beta(p), self._beta(q)])

        # Optional circulant long-range spin-adapted hopping with shared params per distance d>=2
        if len(self.circ_distances) > 0:
            for di, d in enumerate(self.circ_distances):
                lam = params[c0 + di]
                for (p, q) in self._edges_at_distance(d):
                    apply_orbital_rotation(phi_val=lam, p=p, q=q)
