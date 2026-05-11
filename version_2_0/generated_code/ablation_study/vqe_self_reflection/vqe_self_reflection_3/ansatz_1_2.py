from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DPTGOSPELPlusV2(BaseVQEAnsatz):
    """DPT-GOSPEL+ v2: Distance-Binned, Paired, and Tied GOSPEL with Layer Sharing and Circulant Booster.

    Fixed-topology, number- and Sz-conserving ansatz with:
      - HF reference preparation in computational basis.
      - Distance-binned, spin-paired XY/ZZ interactions on a sparse operator graph O* with edge-color scheduling.
      - Layer sharing via per-distance base angles (Theta_d, Zeta_d) and per-layer scalars (s_xy, s_zz).
      - Per-layer local Z phases per qubit.
      - Circulant XY booster with per-distance shared parameters kappa_d.

    Args (all have accuracy-oriented defaults):
        device: wrapped execution device
        hamiltonian: MolecularHamiltonian (uses only allowed get_* methods)
        L_main: number of main layers; if None, size-adaptive selection (<=4)
        alpha_g: operator budget coefficient; total |O*| ~ alpha_g * M (M=number of spatial orbitals)
        Delta_max: per-orbital degree cap for O* (keeps schedule shallow). Default 3
        K_c_max: target max number of edge colors (used only for reporting; scheduling is greedy)
        include_onsite_zz: include optional on-site Z_pα Z_pβ stabilizer per layer (tied angle per layer). Default False
        circulant_mode: {'auto','log','dense'}; default 'auto' uses powers of two and a few irregulars
        include_irregular_chords: if None, enabled for M>=6; else bool
        masks_xy: optional binary masks for XY bins per layer (shape [L_main, n_bins])
        masks_zz: optional binary masks for ZZ bins per layer (shape [L_main, n_bins])
        masks_circ: optional binary mask for circulant distances (shape [n_circ])

    Notes:
        - Parameter vector layout (n_params):
          [ Theta_d over d in bins | size n_bins ] +
          [ Zeta_d over d in bins | size n_bins ] +
          [ s_xy[l] over l=0..L-1 | size L_main ] +
          [ s_zz[l] over l=0..L-1 | size L_main ] +
          [ per-layer phases phi[l, w] over layers and qubits | size L_main * n_qubits ] +
          [ optional per-layer on-site ZZ angle tau[l] | size L_main if include_onsite_zz ] +
          [ kappa_d over circulant distances d in D | size n_circ ]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: Optional[int] = None,
        alpha_g: float = 1.25,
        Delta_max: int = 3,
        K_c_max: int = 2,
        include_onsite_zz: bool = False,
        circulant_mode: str = "auto",
        include_irregular_chords: Optional[bool] = None,
        masks_xy: Optional[List[List[int]]] = None,
        masks_zz: Optional[List[List[int]]] = None,
        masks_circ: Optional[List[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals

        # Hyperparameters
        self.alpha_g: float = float(alpha_g)
        self.Delta_max: int = int(max(1, Delta_max))
        self.K_c_max: int = int(max(1, K_c_max))
        self.include_onsite_zz: bool = bool(include_onsite_zz)
        self.circulant_mode: str = str(circulant_mode)
        if include_irregular_chords is None:
            self.include_irregular_chords: bool = self.M >= 6
        else:
            self.include_irregular_chords = bool(include_irregular_chords)

        # Layer count (size-adaptive, capped at 4)
        if L_main is None:
            if self.M <= 2:
                self.L_main = 1
            elif self.M <= 6:
                self.L_main = 2
            elif self.M <= 12:
                self.L_main = 3
            else:
                self.L_main = 4
        else:
            self.L_main = int(max(1, min(4, L_main)))

        # Build sparse, degree-capped operator graph with distance-binned edges
        self.edges_by_distance: Dict[int, List[Tuple[int, int]]] = self._build_distance_binned_edges()
        self.bin_distances: List[int] = sorted(self.edges_by_distance.keys())
        self.n_bins: int = len(self.bin_distances)

        # Edge-color scheduling for the union graph
        self.colors: List[List[Tuple[int, int]]] = self._greedy_edge_coloring(
            edges=[e for lst in self.edges_by_distance.values() for e in lst], n_nodes=self.M
        )

        # Circulant chord distances
        self.circ_distances: List[int] = self._compute_circulant_distances(
            M=self.M, mode=self.circulant_mode, include_irregular=self.include_irregular_chords
        )

        # Masks (PECT-style, static here; default all ones)
        self.mask_xy: List[List[int]] = self._init_mask_2d(masks_xy, self.L_main, self.n_bins)
        self.mask_zz: List[List[int]] = self._init_mask_2d(masks_zz, self.L_main, self.n_bins)
        self.mask_circ: List[int] = self._init_mask_1d(masks_circ, len(self.circ_distances))

        # Parameter count
        n_bins = self.n_bins
        L = self.L_main
        n_xy_base = n_bins
        n_zz_base = n_bins
        n_s_xy = L
        n_s_zz = L
        n_phases = L * self.n_qubits
        n_tau = L if self.include_onsite_zz else 0
        n_kappa = len(self.circ_distances)
        self.n_params: int = n_xy_base + n_zz_base + n_s_xy + n_s_zz + n_phases + n_tau + n_kappa

    # ---------- helpers ----------
    def _init_mask_2d(self, mask: Optional[List[List[int]]], rows: int, cols: int) -> List[List[int]]:
        if rows <= 0 or cols <= 0:
            return [[1 for _ in range(max(cols, 0))] for _ in range(max(rows, 0))]
        if mask is None:
            return [[1 for _ in range(cols)] for _ in range(rows)]
        # sanitize sizes
        out: List[List[int]] = []
        for r in range(rows):
            row = mask[r] if r < len(mask) else [1] * cols
            row = [(1 if (c < len(row) and int(row[c]) != 0) else 1) for c in range(cols)]
            out.append(row)
        return out

    def _init_mask_1d(self, mask: Optional[List[int]], length: int) -> List[int]:
        if length <= 0:
            return []
        if mask is None:
            return [1] * length
        out = [1 if (i < len(mask) and int(mask[i]) != 0) else 1 for i in range(length)]
        return out

    def _build_distance_binned_edges(self) -> Dict[int, List[Tuple[int, int]]]:
        """Construct sparse operator graph O* with degree cap and distance bins.
        Strategy:
          - Always include ring (d=1) edges: degree 2 per node.
          - Add matchings for larger distances d using step 2d (p=0,2d,4d,...) while respecting
            per-node degree cap Delta_max and total budget K = floor(alpha_g * M).
        """
        edges_by_d: Dict[int, List[Tuple[int, int]]] = {}
        M = self.M
        if M <= 1:
            return edges_by_d

        # Budget and degree tracking
        K_budget = max(M, int(self.alpha_g * M))
        degree: List[int] = [0] * M
        total_edges = 0

        # Helper to add an edge if allowed
        def try_add(a: int, b: int, dkey: int) -> bool:
            nonlocal total_edges
            if a == b:
                return False
            u, v = (a, b)
            if degree[u] >= self.Delta_max or degree[v] >= self.Delta_max:
                return False
            if total_edges >= K_budget:
                return False
            # insert
            if dkey not in edges_by_d:
                edges_by_d[dkey] = []
            # avoid duplicates
            pair = (min(u, v), max(u, v))
            if pair in edges_by_d[dkey]:
                return False
            # also check not in other bins
            for lst in edges_by_d.values():
                if pair in lst:
                    return False
            edges_by_d[dkey].append(pair)
            degree[u] += 1
            degree[v] += 1
            total_edges += 1
            return True

        # 1) Ring edges (d=1)
        d = 1
        for p in range(M):
            q = (p + d) % M
            # add each undirected edge once
            if p < q:
                try_add(p, q, d)
        # 2) Additional distances via disjoint matchings
        dmax = max(1, M // 2)
        for d in range(2, dmax + 1):
            # Check if adding would violate an obvious global degree bound
            if max(degree) >= self.Delta_max:
                break
            # matching: p in {0, 2d, 4d, ...}
            step = 2 * d
            for p in range(0, M, step):
                q = (p + d) % M
                try_add(p, q, d)
            if total_edges >= K_budget:
                break
        # Sort edges in each bin deterministically
        for key in list(edges_by_d.keys()):
            edges_by_d[key] = sorted(list(set([(min(a, b), max(a, b)) for (a, b) in edges_by_d[key]])))
        return edges_by_d

    def _greedy_edge_coloring(self, edges: List[Tuple[int, int]], n_nodes: int) -> List[List[Tuple[int, int]]]:
        if not edges:
            return []
        edges_sorted = sorted([(min(a, b), max(a, b)) for (a, b) in set(edges)])
        color_groups: List[List[Tuple[int, int]]] = []
        used: List[Dict[int, bool]] = [dict() for _ in range(n_nodes)]
        for (u, v) in edges_sorted:
            c = 0
            while True:
                if not used[u].get(c, False) and not used[v].get(c, False):
                    break
                c += 1
            if c >= len(color_groups):
                color_groups.append([])
            color_groups[c].append((u, v))
            used[u][c] = True
            used[v][c] = True
        return color_groups

    def _compute_circulant_distances(self, M: int, mode: str, include_irregular: bool) -> List[int]:
        if M <= 1:
            return []
        dmax = max(1, M // 2)
        D: List[int] = []
        if mode == "dense":
            D = list(range(1, dmax + 1))
        else:
            d = 1
            while d <= dmax:
                D.append(d)
                d *= 2
            if mode == "auto" and include_irregular:
                if 3 <= dmax and 3 not in D:
                    D.append(3)
                if 5 <= dmax and 5 not in D and M >= 10:
                    D.append(5)
        D = sorted(list(set([int(x) for x in D if 1 <= x <= dmax])))
        return D

    def _prepare_hf_state(self) -> None:
        # Occupy the first n_e spin orbitals (interleaved alpha-beta ordering)
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        n_e = max(0, min(n_e, self.n_qubits))
        for w in range(n_e):
            qml.PauliX(wires=w)

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the DPT-GOSPEL+ v2 circuit with distance-binned parameter tying and circulant booster.

        Parameter vector layout (sequential indices):
          0..n_bins-1                 -> Theta_d (XY base per bin)
          n_bins..2*n_bins-1          -> Zeta_d (ZZ base per bin)
          2*n_bins..2*n_bins+L-1      -> s_xy[l]
          ... next L entries           -> s_zz[l]
          ... next L*n_qubits entries  -> phases phi[l, w]
          ... next L entries (optional)-> tau[l] on-site ZZ if enabled
          ... remaining                 -> kappa_d over circulant distances
        """
        self._prepare_hf_state()

        # Local helpers
        def ab_wires(p: int) -> Tuple[int, int]:
            return 2 * p, 2 * p + 1

        # Unpack index ranges
        idx = 0
        n_bins = self.n_bins
        L = self.L_main
        # Base per-distance angles
        theta_bins: List[float] = []  # XY base
        zeta_bins: List[float] = []   # ZZ base
        for _ in range(n_bins):
            theta_bins.append(params[idx])
            idx += 1
        for _ in range(n_bins):
            zeta_bins.append(params[idx])
            idx += 1
        # Per-layer scalars
        s_xy: List[float] = []
        for _ in range(L):
            s_xy.append(params[idx])
            idx += 1
        s_zz: List[float] = []
        for _ in range(L):
            s_zz.append(params[idx])
            idx += 1
        # Per-layer phases (flattened layer-major)
        phase_params: List[List[float]] = []
        for _l in range(L):
            row = []
            for _w in range(self.n_qubits):
                row.append(params[idx])
                idx += 1
            phase_params.append(row)
        # Optional on-site ZZ per layer
        tau_params: List[float] = []
        if self.include_onsite_zz:
            for _ in range(L):
                tau_params.append(params[idx])
                idx += 1
        # Circulant kappa per distance
        kappa_params: List[float] = []
        for _ in range(len(self.circ_distances)):
            kappa_params.append(params[idx])
            idx += 1

        # Precompute distance -> bin index
        dist_to_bin: Dict[int, int] = {d: i for i, d in enumerate(self.bin_distances)}

        # Main layers with color scheduling
        for l in range(L):
            # XY block
            if self.colors:
                for color_edges in self.colors:
                    for (p, q) in color_edges:
                        # Edge may not be in selected O*
                        d = self._ring_distance(p, q, self.M)
                        if d not in dist_to_bin:
                            continue
                        b = dist_to_bin[d]
                        if b < len(self.mask_xy[l]) and int(self.mask_xy[l][b]) == 0:
                            continue
                        angle = s_xy[l] * theta_bins[b]
                        a_alpha, a_beta = ab_wires(p)
                        b_alpha, b_beta = ab_wires(q)
                        # IsingXY(phi) = exp(i*phi/4*(XX+YY)); choose phi=-2*angle -> exp(-i*angle/2*(XX+YY))
                        qml.IsingXY(phi=-2.0 * angle, wires=[a_alpha, b_alpha])
                        qml.IsingXY(phi=-2.0 * angle, wires=[a_beta, b_beta])
            # ZZ block
            if self.colors:
                for color_edges in self.colors:
                    for (p, q) in color_edges:
                        d = self._ring_distance(p, q, self.M)
                        if d not in dist_to_bin:
                            continue
                        b = dist_to_bin[d]
                        if b < len(self.mask_zz[l]) and int(self.mask_zz[l][b]) == 0:
                            continue
                        angle = s_zz[l] * zeta_bins[b]
                        a_alpha, a_beta = ab_wires(p)
                        b_alpha, b_beta = ab_wires(q)
                        # IsingZZ(phi) = exp(-i*phi/2 ZZ)
                        qml.IsingZZ(phi=angle, wires=[a_alpha, b_alpha])
                        qml.IsingZZ(phi=angle, wires=[a_beta, b_beta])
            # Optional on-site ZZ within each spatial orbital
            if self.include_onsite_zz and self.M > 0:
                tau = tau_params[l]
                for p in range(self.M):
                    a_alpha, a_beta = ab_wires(p)
                    qml.IsingZZ(phi=tau, wires=[a_alpha, a_beta])
            # Per-qubit Z phases
            for w in range(self.n_qubits):
                qml.RZ(phi=phase_params[l][w], wires=w)

        # Circulant booster (distance-shared parameters)
        if self.M >= 2:
            for d_idx, d in enumerate(self.circ_distances):
                if d_idx < len(self.mask_circ) and int(self.mask_circ[d_idx]) == 0:
                    continue
                kappa = kappa_params[d_idx] if d_idx < len(kappa_params) else 0.0
                for p in range(self.M):
                    q = (p + d) % self.M
                    a_alpha, a_beta = ab_wires(p)
                    b_alpha, b_beta = ab_wires(q)
                    qml.IsingXY(phi=-2.0 * kappa, wires=[a_alpha, b_alpha])
                    qml.IsingXY(phi=-2.0 * kappa, wires=[a_beta, b_beta])

        # No measurements here; handled externally.

    # ---------- small utilities ----------
    @staticmethod
    def _ring_distance(p: int, q: int, M: int) -> int:
        if M <= 0:
            return 0
        d = abs(p - q) % M
        return min(d, M - d)
