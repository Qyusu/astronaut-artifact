from typing import cast, Dict, List, Optional, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import warnings

# Suppress third-party deprecation warnings related to __array_wrap__ (NumPy 2.0)
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class OVSeededKHybridMinTail(BaseVQEAnsatz):
    """OV-Seeded kHybrid MinTail ansatz.

    Design summary (robust, geometry-agnostic implementation):
    - Builds an HF reference on n=2M wires ordered (1α,1β,...,Mα,Mβ).
    - Constructs heuristic occ-vir seed matchings and screened XY edge sets purely from sizes,
      ensuring number-independent safety fallbacks.
    - Implements tied-spin fermionic Givens (FermionicSingleExcitation) for FLO, seeds, XY layers.
    - Pair hopping via FermionicDoubleExcitation using distance-binned shared parameters.
    - Long-range Jastrow via IsingZZ with density and spin-resolved components.
    - Hybrid delocalizer via circulant XY and pair hopping on clusters with shared |k|-like
      (distance) parameters; small clusters get cluster-local circulants, plus a boundary circulant.
    - Optional minimal diagonal/exchange tails are hard-gated (default off).

    Hyperparameters have safe defaults tuned to be effective across system sizes without geometry.

    Args:
        device: QXMT device
        hamiltonian: MolecularHamiltonian (only .get_* methods are used)
        mapping (str, optional): 'bk' or 'jw' (informational; gates are mapping-agnostic). Defaults to 'bk'.
        flo_s (Optional[int], optional): FLO virtuals per occupied. Defaults to min(3, ceil(log2 M)).
        degree_cap_flo (int, optional): Degree cap for FLO edges per occupied. Defaults to 3.
        degree_cap_main (int, optional): Degree cap for main XY edges per orbital. Defaults to 3.
        degree_cap_pair (int, optional): Per-orbital cap for early pair hopping. Defaults to 1.
        degree_cap_J (int, optional): Degree cap per orbital for Jastrow graph. Defaults to 3.
        k_clusters (int, optional): Max number of delocalization clusters. Defaults to 3.
        use_tail (bool, optional): Enable minimal tail diagonals/exchange. Defaults to False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        flo_s: Optional[int] = None,
        degree_cap_flo: int = 3,
        degree_cap_main: int = 3,
        degree_cap_pair: int = 1,
        degree_cap_J: int = 3,
        k_clusters: int = 3,
        use_tail: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.M: int = self.n_qubits // 2  # number of spatial orbitals

        # Electrons (active if available)
        e_active: Optional[int] = None
        try:
            e_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            e_active = None
        if e_active is None:
            try:
                e_active = int(self.hamiltonian.get_electrons())
            except Exception:
                e_active = min(self.n_qubits, 2 * self.M)
        self.n_elec: int = max(0, min(e_active, self.n_qubits))

        # Mapping tag (informational)
        self.mapping: str = mapping.lower() if mapping.lower() in ("bk", "jw") else "bk"

        # Hyperparameters / caps
        self.degree_cap_flo: int = max(1, int(degree_cap_flo))
        self.degree_cap_main: int = max(1, int(degree_cap_main))
        self.degree_cap_pair: int = max(1, int(degree_cap_pair))
        self.degree_cap_J: int = max(1, int(degree_cap_J))
        self.k_clusters: int = max(1, int(k_clusters))
        self.use_tail: bool = bool(use_tail)

        # FLO selection parameter default
        default_s = max(1, min(3, int(math.ceil(math.log2(self.M))) if self.M > 1 else 1))
        self.flo_s: int = int(default_s if flo_s is None else max(1, min(int(flo_s), self.M)))

        # Precompute HF reference and derived sets
        self.hf_state = self._build_hf_state()
        self.occ_pairs = self.n_elec // 2  # number of doubly occupied spatial orbitals
        self.occ_full: List[int] = list(range(min(self.occ_pairs, self.M)))
        self.vir_full: List[int] = list(range(self.occ_pairs, self.M))

        # Connectivity construction
        self.edges_flo: List[Tuple[int, int]] = self._build_flo_edges()
        self.match_A, self.match_B = self._build_seed_matchings()
        self.edges_xy1: List[Tuple[int, int]] = self._build_main_xy_edges()
        self.edges_pair_early: List[Tuple[int, int]] = self._build_pair_edges_early()
        self.jastrow_edges: List[Tuple[int, int]] = self._build_jastrow_edges()
        self.edges_xy2: List[Tuple[int, int]] = list(self.edges_xy1)

        # Clusters (contiguous partition into up to k_clusters)
        self.clusters: List[List[int]] = self._build_clusters()
        self.small_clusters: List[List[int]] = [c for c in self.clusters if len(c) < 4]

        # Inter-cluster connectors (two bins)
        self.connectors_len1, self.connectors_len2 = self._build_intercluster_connectors()

        # NN booster edges (two-color; we reuse single shared angle)
        self.nn_color0, self.nn_color1 = self._build_nn_edges()

        # Distance bins
        self.dist_bins_global: List[int] = [1, 2]
        self.dist_bins_early: List[int] = [1]  # early thin bins
        self.dist_bins_late: List[int] = [1, 2]

        # Parameter bookkeeping
        # 1) FLO: per selected (i,a)
        n_flo = len(self.edges_flo)
        # 2) Seed A, B: 2 scalars
        n_seed = 2
        # 3) XY(1): per edge
        n_xy1 = len(self.edges_xy1)
        # 4) Pair early: per distance bin (here {1})
        n_pair_early = len(self.dist_bins_early)
        # 5) Jastrow: mu_p, nu_p (each size M)
        n_mu = self.M
        n_nu = self.M
        # 6) XY(2): per edge
        n_xy2 = len(self.edges_xy2)
        # 7) kHybrid: kappa_{|k|} (2), eta_{|k|} (2), boundary gamma (2)
        n_kappa = len(self.dist_bins_global)
        n_eta_k = len(self.dist_bins_global)
        n_gamma_boundary = len(self.dist_bins_global)
        #     small clusters gammas: 2 per small cluster
        n_gamma_small = 2 * len(self.small_clusters)
        # 8) Inter-cluster connectors: two bins
        n_xc = 2
        # 9) Late NN XY booster: 1 scalar
        n_nn = 1
        # 10) Optional tails: 2 (exchange, pair-density Jastrow)
        n_tail = 2 if self.use_tail else 0
        # 11) Pair late: per bin {1,2}
        n_pair_late = len(self.dist_bins_late)

        # Slices
        idx = 0
        self.slices: Dict[str, Tuple[int, int]] = {}
        def take(name: str, count: int) -> None:
            nonlocal idx
            self.slices[name] = (idx, count)
            idx += count

        take("flo", n_flo)
        take("seed", n_seed)
        take("xy1", n_xy1)
        take("pair_early", n_pair_early)
        take("mu", n_mu)
        take("nu", n_nu)
        take("xy2", n_xy2)
        take("kappa", n_kappa)
        take("eta_k", n_eta_k)
        take("gamma_boundary", n_gamma_boundary)
        take("gamma_small", n_gamma_small)
        take("xc", n_xc)
        take("nn", n_nn)
        if self.use_tail:
            take("tail", n_tail)
        take("pair_late", n_pair_late)

        self.n_params = idx

    # -----------------------------
    # Helper: HF state
    # -----------------------------
    def _build_hf_state(self) -> qml.numpy.ndarray:
        occ = np.zeros(self.n_qubits, dtype=int)
        e = int(self.n_elec)
        # Fill doubly occupied spatial orbitals first, then a single alpha if odd
        num_pairs = min(self.M, e // 2)
        for p in range(num_pairs):
            occ[2 * p] = 1  # alpha
            occ[2 * p + 1] = 1  # beta
        if e % 2 == 1 and num_pairs < self.M:
            occ[2 * num_pairs] = 1  # extra alpha
        return qml.numpy.array(occ, dtype=int)

    # -----------------------------
    # Connectivity construction
    # -----------------------------
    def _build_flo_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.M <= 1 or len(self.vir_full) == 0 or len(self.occ_full) == 0:
            return edges
        for i in self.occ_full:
            chosen = 0
            for off in range(1, self.M + 1):
                a = i + off
                if a in self.vir_full:
                    edges.append((i, a))
                    chosen += 1
                    if chosen >= min(self.flo_s, self.degree_cap_flo):
                        break
        # FLO safety: ensure at least one per occupied if possible
        if len(edges) == 0:
            for i in self.occ_full:
                a = self.occ_pairs if self.occ_pairs < self.M else None
                if a is not None:
                    edges.append((i, a))
        # Deduplicate
        dedup = list(dict.fromkeys(edges))
        return dedup

    def _build_seed_matchings(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        A: List[Tuple[int, int]] = []
        B: List[Tuple[int, int]] = []
        if len(self.vir_full) == 0 or len(self.occ_full) == 0:
            return A, B
        # Weighted by proximity: w = 1/(1+|a-i|)
        all_edges: List[Tuple[float, Tuple[int, int]]] = []
        for i in self.occ_full:
            for a in self.vir_full:
                w = 1.0 / (1.0 + abs(a - i))
                all_edges.append((w, (i, a)))
        all_edges.sort(key=lambda x: (-x[0], x[1][0], x[1][1]))

        used_occ: set = set()
        used_vir: set = set()
        for _, (i, a) in all_edges:
            if i in used_occ or a in used_vir:
                continue
            A.append((i, a))
            used_occ.add(i)
            used_vir.add(a)
        # Second matching on remaining
        used_occ_B: set = set(used_occ)
        used_vir_B: set = set(used_vir)
        for _, (i, a) in all_edges:
            if i in used_occ_B or a in used_vir_B:
                continue
            B.append((i, a))
            used_occ_B.add(i)
            used_vir_B.add(a)
        # Seed safety: ensure at least 1 pair if possible
        if len(A) == 0 and len(all_edges) > 0:
            A.append(all_edges[0][1])
        remaining = [ea for ea in all_edges if ea[1] not in set(A)]
        if len(B) == 0 and len(remaining) > 0:
            B.append(remaining[0][1])
        return A, B

    def _build_main_xy_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.M <= 1:
            return edges
        # Prefer occ->vir short distances with degree caps
        deg: Dict[int, int] = {p: 0 for p in range(self.M)}
        for i in self.occ_full:
            for off in range(1, self.M + 1):
                a = i + off
                if a in self.vir_full and deg[i] < self.degree_cap_main and deg[a] < self.degree_cap_main:
                    edges.append((i, a))
                    deg[i] += 1
                    deg[a] += 1
                if deg[i] >= self.degree_cap_main:
                    break
        # XY safety: ensure at least 2 edges by adding ring edges in spatial order
        if len(edges) < 2:
            for p in range(self.M - 1):
                if deg[p] < self.degree_cap_main and deg[p + 1] < self.degree_cap_main:
                    edges.append((p, p + 1))
                    deg[p] += 1
                    deg[p + 1] += 1
                if len(edges) >= 2:
                    break
        # Deduplicate
        dedup = list(dict.fromkeys(tuple(sorted(e)) for e in edges))
        return [(a, b) for (a, b) in dedup]

    def _build_pair_edges_early(self) -> List[Tuple[int, int]]:
        # Early thin: only distance 1 pairs from O* with per-orbital cap
        edges: List[Tuple[int, int]] = []
        if self.M <= 1:
            return edges
        deg: Dict[int, int] = {p: 0 for p in range(self.M)}
        for (p, q) in self.edges_xy1:
            if abs(q - p) == 1:
                if deg[p] < self.degree_cap_pair and deg[q] < self.degree_cap_pair:
                    edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        return list(dict.fromkeys(tuple(sorted(e)) for e in edges))

    def _build_jastrow_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.M <= 1:
            return edges
        deg: Dict[int, int] = {p: 0 for p in range(self.M)}
        for p in range(self.M):
            added = 0
            for d in range(1, self.M):
                for q in [p - d, p + d]:
                    if 0 <= q < self.M and p < q:
                        if deg[p] < self.degree_cap_J and deg[q] < self.degree_cap_J:
                            edges.append((p, q))
                            deg[p] += 1
                            deg[q] += 1
                            added += 1
                    if added >= self.degree_cap_J:
                        break
                if added >= self.degree_cap_J:
                    break
        return list(dict.fromkeys(edges))

    def _build_clusters(self) -> List[List[int]]:
        if self.M == 0:
            return []
        K = min(self.k_clusters, max(1, self.M))
        # contiguous partition
        base = self.M // K
        rem = self.M % K
        clusters: List[List[int]] = []
        start = 0
        for k in range(K):
            size = base + (1 if k < rem else 0)
            if size == 0:
                continue
            clusters.append(list(range(start, start + size)))
            start += size
        return clusters

    def _build_intercluster_connectors(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # connectors between cluster medoids; two bins (len1: adjacent clusters, len2: skip-one if possible)
        if len(self.clusters) <= 1:
            return [], []
        medoids = [c[len(c) // 2] for c in self.clusters]
        len1: List[Tuple[int, int]] = []
        len2: List[Tuple[int, int]] = []
        for i in range(len(medoids) - 1):
            len1.append((medoids[i], medoids[i + 1]))
        for i in range(len(medoids) - 2):
            len2.append((medoids[i], medoids[i + 2]))
        # limit connectors per cluster
        return len1[: max(1, min(2, len(len1)))], len2[: max(0, min(2, len(len2)))]

    def _build_nn_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        color0: List[Tuple[int, int]] = []  # (0,1),(2,3),...
        color1: List[Tuple[int, int]] = []  # (1,2),(3,4),...
        for p in range(0, self.M - 1, 2):
            color0.append((p, p + 1))
        for p in range(1, self.M - 1, 2):
            color1.append((p, p + 1))
        return color0, color1

    # -----------------------------
    # Wire helpers
    # -----------------------------
    @staticmethod
    def _w_alpha(p: int) -> int:
        return 2 * p

    @staticmethod
    def _w_beta(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _parity_path(w0: int, w1: int) -> List[int]:
        a, b = (w0, w1) if w0 <= w1 else (w1, w0)
        return list(range(a, b + 1))

    # -----------------------------
    # Circuit
    # -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-Seeded kHybrid MinTail ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # 0) Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_qubits)))

        # Helper to fetch parameter blocks
        def block(name: str) -> qml.numpy.ndarray:
            s, c = self.slices[name]
            return params[s : s + c]

        # 1) U_FLO: screened occ<->vir fermionic Givens (α/β tied)
        flo_angles = block("flo")
        for idx, (i, a) in enumerate(self.edges_flo):
            theta = flo_angles[idx]
            # alpha
            wia_a = self._parity_path(self._w_alpha(i), self._w_alpha(a))
            qml.FermionicSingleExcitation(weight=theta, wires=wia_a)
            # beta
            wia_b = self._parity_path(self._w_beta(i), self._w_beta(a))
            qml.FermionicSingleExcitation(weight=theta, wires=wia_b)

        # 2) U_seed^A and 3) U_seed^B: occupation-aware seeds (single shared angle per seed)
        seedA, seedB = block("seed")
        for (i, a) in self.match_A:
            # alpha and beta tied
            w_a = self._parity_path(self._w_alpha(i), self._w_alpha(a))
            qml.FermionicSingleExcitation(weight=seedA, wires=w_a)
            w_b = self._parity_path(self._w_beta(i), self._w_beta(a))
            qml.FermionicSingleExcitation(weight=seedA, wires=w_b)
        for (i, a) in self.match_B:
            w_a = self._parity_path(self._w_alpha(i), self._w_alpha(a))
            qml.FermionicSingleExcitation(weight=seedB, wires=w_a)
            w_b = self._parity_path(self._w_beta(i), self._w_beta(a))
            qml.FermionicSingleExcitation(weight=seedB, wires=w_b)

        # 4) U_XY^(1): per-pair XY (fermionic single excitations, α/β tied)
        xy1_angles = block("xy1")
        for idx, (p, q) in enumerate(self.edges_xy1):
            phi = xy1_angles[idx]
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_b)

        # 5) U_pair^(1): early thin singlet pair-hopping (distance-bin shared)
        pair1 = block("pair_early")
        if len(self.edges_pair_early) > 0:
            eta1 = pair1[0]
            for (p, q) in self.edges_pair_early:
                # Beta path and alpha path for parity in JW
                w1 = self._parity_path(self._w_beta(p), self._w_alpha(p))
                w2 = self._parity_path(self._w_beta(q), self._w_alpha(q))
                qml.FermionicDoubleExcitation(weight=eta1, wires1=w1, wires2=w2)

        # 6) U_J^lr: sparse spin-resolved Jastrow (density + spin terms)
        mu = block("mu")  # per orbital
        nu = block("nu")  # per orbital
        for (p, q) in self.jastrow_edges:
            mu_pq = mu[p] + mu[q]
            nu_pq = nu[p] + nu[q]
            # Density part: add ZZ on all spin combinations with phi = (mu_pq)/2
            phi_d = mu_pq / 2.0
            qml.IsingZZ(phi=phi_d, wires=[self._w_alpha(p), self._w_alpha(q)])
            qml.IsingZZ(phi=phi_d, wires=[self._w_alpha(p), self._w_beta(q)])
            qml.IsingZZ(phi=phi_d, wires=[self._w_beta(p), self._w_alpha(q)])
            qml.IsingZZ(phi=phi_d, wires=[self._w_beta(p), self._w_beta(q)])
            # Spin-resolved: coefficients with signs; phi = (nu_pq)/2 times sign
            phi_sr = nu_pq / 2.0
            qml.IsingZZ(phi=phi_sr, wires=[self._w_alpha(p), self._w_alpha(q)])
            qml.IsingZZ(phi=-phi_sr, wires=[self._w_alpha(p), self._w_beta(q)])
            qml.IsingZZ(phi=-phi_sr, wires=[self._w_beta(p), self._w_alpha(q)])
            qml.IsingZZ(phi=phi_sr, wires=[self._w_beta(p), self._w_beta(q)])

        # 7) U_XY^(2): second XY layer
        xy2_angles = block("xy2")
        for idx, (p, q) in enumerate(self.edges_xy2):
            phi = xy2_angles[idx]
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=phi, wires=w_b)

        # 8) U_k^Hybrid (circulant approximation with shared |k| parameters)
        kappa = block("kappa")  # len 2 for distances 1,2 (XY-like)
        eta_k = block("eta_k")  # len 2 for distances 1,2 (pair-hopping)
        # Large clusters (>=4): shared across clusters
        for c in self.clusters:
            if len(c) >= 4:
                for d_idx, d in enumerate(self.dist_bins_global):
                    if d >= len(c):
                        continue
                    # XY circulant for distance d
                    for i in range(len(c) - d):
                        p = c[i]
                        q = c[i + d]
                        phi = kappa[d_idx]
                        w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_a)
                        w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_b)
                    # Pair hopping per distance d (shared)
                    eta_val = eta_k[d_idx]
                    for i in range(len(c) - d):
                        p = c[i]
                        q = c[i + d]
                        w1 = self._parity_path(self._w_beta(p), self._w_alpha(p))
                        w2 = self._parity_path(self._w_beta(q), self._w_alpha(q))
                        qml.FermionicDoubleExcitation(weight=eta_val, wires1=w1, wires2=w2)
            else:
                # Small clusters: cluster-local circulant with two angles (gamma_small consumed later)
                pass
        # Small-cluster local circulants
        gamma_small = block("gamma_small") if self.slices.get("gamma_small", (0, 0))[1] > 0 else qml.numpy.array([])
        gidx = 0
        for c in self.clusters:
            if len(c) < 4 and len(c) >= 2:
                # two distances bins: d=1 and d=2 if available
                for d in self.dist_bins_global:
                    if gidx + 1 > len(gamma_small):
                        break
                    phi = gamma_small[gidx]
                    gidx += 1
                    if d >= len(c):
                        continue
                    for i in range(len(c) - d):
                        p = c[i]
                        q = c[i + d]
                        w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_a)
                        w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                        qml.FermionicSingleExcitation(weight=phi, wires=w_b)
        # Boundary circulant across full chain (shared gamma for d=1,2)
        gamma_boundary = block("gamma_boundary")
        for d_idx, d in enumerate(self.dist_bins_global):
            if d >= self.M:
                continue
            phi = gamma_boundary[d_idx]
            for p in range(self.M - d):
                q = p + d
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=phi, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=phi, wires=w_b)

        # 9) U_XY^xc: inter-cluster XY connectors (two bins, shared angles)
        xc = block("xc")
        if len(xc) >= 1:
            lam1 = xc[0]
            for (p, q) in self.connectors_len1:
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=lam1, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=lam1, wires=w_b)
        if len(xc) >= 2:
            lam2 = xc[1]
            for (p, q) in self.connectors_len2:
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=lam2, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=lam2, wires=w_b)

        # 10) U_XY^NN: late NN-XY booster (two-color, shared angle)
        lam_nn = block("nn")[0]
        for (p, q) in self.nn_color0:
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_b)
        for (p, q) in self.nn_color1:
            w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_a)
            w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
            qml.FermionicSingleExcitation(weight=lam_nn, wires=w_b)

        # 11) Optional minimal tails (hard-gated, default off)
        if self.use_tail and self.slices.get("tail", (0, 0))[1] == 2:
            chi, xi1 = block("tail")  # exchange micro-layer, pair-density Jastrow (d=1 bin)
            # Exchange micro-layer: small XY on a tiny screened set (here nearest two pairs)
            ex_pairs = self.nn_color0[:1] + self.nn_color1[:1]
            for (p, q) in ex_pairs:
                w_a = self._parity_path(self._w_alpha(p), self._w_alpha(q))
                qml.FermionicSingleExcitation(weight=chi, wires=w_a)
                w_b = self._parity_path(self._w_beta(p), self._w_beta(q))
                qml.FermionicSingleExcitation(weight=chi, wires=w_b)
            # Pair-density Jastrow (d=1 only): ZZ on nearest neighbors with xi1/2
            for p in range(self.M - 1):
                q = p + 1
                phi_pd = xi1 / 2.0
                qml.IsingZZ(phi=phi_pd, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=phi_pd, wires=[self._w_alpha(p), self._w_beta(q)])
                qml.IsingZZ(phi=phi_pd, wires=[self._w_beta(p), self._w_alpha(q)])
                qml.IsingZZ(phi=phi_pd, wires=[self._w_beta(p), self._w_beta(q)])

        # 12) U_pair^(2): late singlet pair-hopping using all distance bins {1,2}
        pair2 = block("pair_late")
        for d_idx, d in enumerate(self.dist_bins_late):
            if d >= self.M:
                continue
            eta2 = pair2[d_idx]
            for p in range(self.M - d):
                q = p + d
                w1 = self._parity_path(self._w_beta(p), self._w_alpha(p))
                w2 = self._parity_path(self._w_beta(q), self._w_alpha(q))
                qml.FermionicDoubleExcitation(weight=eta2, wires1=w1, wires2=w2)
