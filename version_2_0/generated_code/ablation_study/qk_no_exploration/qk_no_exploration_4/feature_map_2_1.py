import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import List, Tuple, Dict, Optional


class DACZZIQPv12FeatureMap(BaseFeatureMap):
    """DAC‑ZZ‑IQP v1.2 feature map with coherence‑aware scheduling and redundancy‑preserving ZZ.

    This implementation is qubit‑agnostic (dynamic with n_qubits), deterministic and non‑trainable.

    Args:
        n_qubits (int): Number of qubits (wires) used by the device.
        k (int, optional): Feature support size for data‑dependent ZZ angles (sparsity of h_e). Defaults to 4.
        L (Optional[int], optional): Circuit depth (layers). If None, set to ceil(80/n_qubits) and may increase
            deterministically to avoid redundancy, capped by L_max. Defaults to None.
        L_max (int, optional): Maximum allowed depth when increasing layers to avoid redundancy. Defaults to 10.
        gamma_x (float, optional): Fixed RX angle per layer per qubit. Defaults to 0.7.
        fixed_zz_angle (float, optional): Fixed ZZ ring angle per layer for coherence mixing. Defaults to 0.3.
        mu_thresh (float, optional): Coherence threshold for row block acceptance (diagnostic only). Defaults to 0.10.
        rho_thresh (float, optional): Effective rank threshold for row block acceptance (diagnostic only). Defaults to 0.90.
    """

    def __init__(
        self,
        n_qubits: int,
        k: int = 4,
        L: Optional[int] = None,
        L_max: int = 10,
        gamma_x: float = 0.7,
        fixed_zz_angle: float = 0.3,
        mu_thresh: float = 0.10,
        rho_thresh: float = 0.90,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.k: int = max(2, int(k))
        self.gamma_x: float = float(gamma_x)
        self.fixed_zz_angle: float = float(fixed_zz_angle)
        self.mu_thresh: float = float(mu_thresh)
        self.rho_thresh: float = float(rho_thresh)
        self._N_feat: int = 80  # PCA-compressed feature dimension

        # Determine base depth from coverage and allow deterministic increase to avoid redundancy
        base_L = math.ceil(self._N_feat / max(1, self.n_qubits)) if L is None else int(L)
        self.L_max: int = max(1, int(L_max))

        # Precompute orthogonal family and coherence-aware row selection per layer
        self._O_base: np.ndarray = self._orthonormal_dct(self._N_feat)  # 80x80
        self._permutations: List[np.ndarray] = self._build_permutations(self._N_feat)
        self._sign_flips: List[np.ndarray] = self._build_sign_patterns(self._N_feat)

        # Build ZZ scheduling with redundancy-aware distribution
        self._L, self._E_per_layer, self._zz_sched = self._build_zz_schedule(base_L)

        # Row selection for each layer (coherence-aware, deterministic)
        self._row_blocks: List[np.ndarray] = []   # list of (n_qubits x 80) row matrices
        self._alpha_hard: List[float] = []        # per-layer alpha hard cap 1/(2*M_l)
        self._coherence_logs: List[Dict[str, float]] = []
        for l in range(self._L):
            R_l, log = self._select_rows_for_layer(layer=l)
            # Hard cap for alpha: 1/(2 * max L1 row norm)
            M_l = float(np.max(np.sum(np.abs(R_l), axis=1)))
            alpha_hard_l = 1.0 / (2.0 * max(M_l, 1e-12))
            self._row_blocks.append(R_l)
            self._alpha_hard.append(alpha_hard_l)
            self._coherence_logs.append(log)

        # Beta hard cap (preferred case r≈1 by construction)
        self._beta_hard: float = 1.0 / (2.0 * math.sqrt(self.k * max(1, int(self._redundancy_eff))))

        # Precompute ring pairs and per-layer offsets for entanglers
        self._ring_pairs: List[Tuple[int, int]] = [(i, (i + 1) % self.n_qubits) for i in range(self.n_qubits)]

    # --------------- Core helpers (deterministic construction) ---------------
    @staticmethod
    def _orthonormal_dct(n: int) -> np.ndarray:
        """Construct an orthonormal DCT-II basis (n x n). Deterministic, full-rank.
        """
        M = np.zeros((n, n), dtype=float)
        factor0 = math.sqrt(1.0 / n)
        factor = math.sqrt(2.0 / n)
        j = np.arange(n)
        for i in range(n):
            if i == 0:
                M[i, :] = factor0 * np.ones(n, dtype=float)
            else:
                M[i, :] = factor * np.cos((math.pi * (j + 0.5) * i) / n)
        return M

    @staticmethod
    def _build_permutations(n: int) -> List[np.ndarray]:
        """Deterministic list of index permutations (length n)."""
        perms: List[np.ndarray] = []
        # Linear congruential style permutations with a coprime multiplier to n
        candidates = [(1, 0), (3, 0), (5, 7), (7, 11), (9, 13), (11, 17), (13, 19), (17, 23)]
        for a, b in candidates:
            if math.gcd(a, n) != 1:
                continue
            p = np.mod(a * np.arange(n) + b, n).astype(int)
            perms.append(p)
        # Ensure identity present
        if len(perms) == 0 or not np.all(perms[0] == np.arange(n)):
            perms.insert(0, np.arange(n))
        return perms[:8]

    @staticmethod
    def _build_sign_patterns(n: int) -> List[np.ndarray]:
        """Deterministic list of ±1 sign patterns for rows (length n)."""
        patterns: List[np.ndarray] = []
        patterns.append(np.ones(n, dtype=float))
        alt = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n)], dtype=float)
        patterns.append(alt)
        blk = np.ones(n, dtype=float)
        blk[n // 2 :] *= -1.0
        patterns.append(blk)
        tri = np.ones(n, dtype=float)
        tri[::3] *= -1.0
        patterns.append(tri)
        return patterns

    def _coherence_metrics(self, R: np.ndarray) -> Tuple[float, float]:
        """Compute mutual coherence (max pairwise normalized inner product magnitude) and
        normalized effective rank via participation ratio."""
        # Normalize rows
        norms = np.linalg.norm(R, axis=1)
        norms = np.where(norms < 1e-12, 1.0, norms)
        X = (R.T / norms).T  # shape (n_rows, 80)
        G = X @ X.T
        np.fill_diagonal(G, 0.0)
        mu = float(np.max(np.abs(G))) if G.size > 0 else 0.0
        # Effective rank via singular values
        s = np.linalg.svd(R, full_matrices=False, compute_uv=False)
        if np.all(s < 1e-12):
            eff_rank_norm = 0.0
        else:
            pr = float((np.sum(s) ** 2) / max(np.sum(s ** 2), 1e-12))
            eff_rank_norm = pr / float(min(R.shape[0], R.shape[1]))
        return mu, eff_rank_norm

    def _select_rows_for_layer(self, layer: int) -> Tuple[np.ndarray, Dict[str, float]]:
        """Deterministically select n_qubits rows from the 80x80 orthogonal family for the layer.
        Applies remediation if needed. Returns (R_l, diagnostics)."""
        n = self.n_qubits
        N = self._N_feat
        start0 = (layer * n) % N

        best_R = None
        best_log = {
            "layer": float(layer),
            "mu": 1.0,
            "eff_rank": 0.0,
            "start": float(start0),
            "perm_idx": 0.0,
            "sign_idx": 0.0,
            "remedy": 0.0,  # 0=none,1=shift,2=perm/sign,3=greedy
        }

        # Try permutations and sign flips deterministically
        for perm_idx, perm in enumerate(self._permutations):
            for sign_idx, signpat in enumerate(self._sign_flips):
                # Define a view of rows: row index i corresponds to base row perm[i], signed by signpat[i]
                def get_rows_from_start(s: int) -> np.ndarray:
                    idxs = [(s + t) % N for t in range(n)]
                    rows = self._O_base[perm[idxs], :].copy()
                    rows *= signpat[idxs][:, None]
                    return rows

                # Initial candidate
                R_cand = get_rows_from_start(start0)
                mu, eff = self._coherence_metrics(R_cand)
                if mu <= self.mu_thresh and eff >= self.rho_thresh:
                    best_R = R_cand
                    best_log.update({
                        "mu": mu,
                        "eff_rank": eff,
                        "start": float(start0),
                        "perm_idx": float(perm_idx),
                        "sign_idx": float(sign_idx),
                        "remedy": 0.0,
                    })
                    return best_R, best_log

                # Remedy A: search all shifts for minimal mu (tie: highest eff, then smallest s)
                cand_metrics = []
                for s in range(N):
                    R_try = get_rows_from_start(s)
                    mu_s, eff_s = self._coherence_metrics(R_try)
                    cand_metrics.append((mu_s, -eff_s, s, R_try))
                cand_metrics.sort(key=lambda t: (t[0], t[1], t[2]))
                mu_best, neg_eff_best, s_best, R_best = cand_metrics[0]
                eff_best = -neg_eff_best
                if mu_best <= self.mu_thresh and eff_best >= self.rho_thresh:
                    best_R = R_best
                    best_log.update({
                        "mu": mu_best,
                        "eff_rank": eff_best,
                        "start": float(s_best),
                        "perm_idx": float(perm_idx),
                        "sign_idx": float(sign_idx),
                        "remedy": 1.0,
                    })
                    return best_R, best_log

                # Keep the best seen so far in case no pass occurs across variants
                if mu_best < best_log["mu"] or (
                    abs(mu_best - best_log["mu"]) < 1e-12 and eff_best > best_log["eff_rank"]
                ):
                    best_R = R_best
                    best_log.update({
                        "mu": mu_best,
                        "eff_rank": eff_best,
                        "start": float(s_best),
                        "perm_idx": float(perm_idx),
                        "sign_idx": float(sign_idx),
                        "remedy": 1.0,
                    })

        # Remedy D: greedy maximal-incoherence selection using the current best permutation/sign
        # Use indices implied by best_log's perm_idx/sign_idx
        perm = self._permutations[int(best_log["perm_idx"])]
        signpat = self._sign_flips[int(best_log["sign_idx"])]
        all_rows = self._O_base[perm, :].copy()
        all_rows *= signpat[:, None]
        chosen: List[int] = []
        available = list(range(N))
        # Seed with start index chosen
        s_seed = int(best_log["start"]) % N
        chosen.append(s_seed)
        available.remove(s_seed)

        def normed(r):
            nr = np.linalg.norm(r)
            return r / (nr if nr > 1e-12 else 1.0)

        while len(chosen) < n:
            # Select next index that minimizes max coherence with chosen set
            best_j = None
            best_mu = 1e9
            for j in available:
                rj = normed(all_rows[j])
                mu_j = 0.0
                for i_idx in chosen:
                    ri = normed(all_rows[i_idx])
                    mu_j = max(mu_j, abs(float(np.dot(ri, rj))))
                if mu_j < best_mu - 1e-15 or (abs(mu_j - best_mu) < 1e-15 and (best_j is None or j < best_j)):
                    best_mu = mu_j
                    best_j = j
            chosen.append(best_j)  # type: ignore
            available.remove(best_j)  # type: ignore

        R_greedy = all_rows[chosen, :]
        mu_g, eff_g = self._coherence_metrics(R_greedy)
        best_log.update({"mu": mu_g, "eff_rank": eff_g, "remedy": 3.0})
        return R_greedy, best_log

    def _build_zz_schedule(
        self, base_L: int
    ) -> Tuple[int, List[int], List[List[Dict[str, np.ndarray]]]]:
        """Construct redundancy-preserving ZZ supports across layers.

        Returns:
            L_eff: effective number of layers after possible increase
            E_per_layer: list of edge counts per layer
            zz_sched: per-layer list of entries {"pair": (i,j), "supp": idx_array, "weights": w_array}
        """
        n = self.n_qubits
        N = self._N_feat
        k = self.k

        # Edge cap per layer (disjoint k-supports)
        E_cap = max(1, N // k)

        # Determine effective depth to avoid redundancy where possible
        # Total edges requested with base_L: total_edges = n * base_L
        total_edges = n * max(1, base_L)
        # Minimum layers needed to pack without exceeding cap
        L_needed = math.ceil(total_edges / E_cap)
        L_eff = max(base_L, L_needed)
        L_eff = min(L_eff, self.L_max)

        # Effective unavoidable redundancy factor if capacity still insufficient
        capacity = L_eff * E_cap
        self._redundancy_eff = int(math.ceil(max(1, total_edges) / max(1, capacity)))

        # Distribute total_edges over L_eff with per-layer cap E_cap deterministically (cyclic)
        E_per_layer = [0 for _ in range(L_eff)]
        edges_left = total_edges
        l = 0
        while edges_left > 0:
            if E_per_layer[l] < E_cap:
                E_per_layer[l] += 1
                edges_left -= 1
            l = (l + 1) % L_eff
            # If all layers at cap but edges remain, break (redundancy unavoidable but we keep schedule at cap)
            if all(e == E_cap for e in E_per_layer) and edges_left > 0:
                break

        # Build supports and pair assignment per layer
        ring_pairs = [(i, (i + 1) % n) for i in range(n)]
        zz_sched: List[List[Dict[str, np.ndarray]]] = []

        for l in range(L_eff):
            E_l = E_per_layer[l]
            layer_sched: List[Dict[str, np.ndarray]] = []
            # Start feature index for cyclic contiguous assignment
            start_feat = (l * E_cap * k) % N
            for e_idx in range(E_l):
                # Support indices (contiguous block of size k)
                base = (start_feat + e_idx * k) % N
                supp = np.mod(np.arange(base, base + k), N).astype(int)
                # Weights in {±1/sqrt(k)} with deterministic alternating signs
                signs = np.array([1.0 if ((t + e_idx + l) % 2 == 0) else -1.0 for t in range(k)], dtype=float)
                weights = (signs / math.sqrt(k)).astype(float)
                # Assign a qubit pair (ring, with per-layer offset)
                pair = ring_pairs[(l + e_idx) % n]
                layer_sched.append({
                    "pair": np.array(pair, dtype=int),
                    "supp": supp,
                    "weights": weights,
                })
            zz_sched.append(layer_sched)

        return L_eff, E_per_layer, zz_sched

    # --------------- PennyLane circuit (feature map) ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of DAC‑ZZ‑IQP v1.2 feature map.

        The input data x is length-80 in [0,1]. This method applies:
            H^{⊗n} -> [ fixed ZZ ring, data ZZ from k-sparse features, RZ from orthogonal rows, RX(gamma) ] x L -> H^{⊗n}
        No measurement is performed here.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Input normalization to [-0.5, 0.5]
        if x.ndim != 1:
            x = np.asarray(x).reshape(-1)
        assert x.shape[0] == self._N_feat, "Expected input of shape (80,)"
        x_center = np.asarray(x, dtype=float) - 0.5

        # Apply initial Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Per-layer operations
        for l in range(self._L):
            # Optional fixed ZZ ring to promote mixing
            for (i, j) in self._ring_pairs:
                qml.IsingZZ(phi=self.fixed_zz_angle, wires=(i, j))

            # Data-dependent ZZ with redundancy-preserving scheduling
            beta = self._beta_hard  # preferred case; redundancy handled in constructor if needed
            for entry in self._zz_sched[l]:
                pair = tuple(entry["pair"].tolist())
                supp = entry["supp"].astype(int)
                weights = entry["weights"].astype(float)
                dot_val = float(np.dot(weights, x_center[supp]))
                # ϑ = 2π β (h_e · x'); PennyLane IsingZZ uses exp(-i φ/2 Z⊗Z) => φ = 2*ϑ
                phi = 2.0 * (2.0 * math.pi * beta * dot_val)
                qml.IsingZZ(phi=phi, wires=pair)

            # Single-qubit RZ from orthogonal rows
            R_l = self._row_blocks[l]  # shape (n_qubits, 80)
            alpha = self._alpha_hard[l]
            theta_vec = 2.0 * math.pi * alpha * (R_l @ x_center)
            for w in range(self.n_qubits):
                qml.RZ(phi=float(theta_vec[w]), wires=w)

            # Fixed RX mixer per layer
            for w in range(self.n_qubits):
                qml.RX(phi=self.gamma_x, wires=w)

        # Final Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
