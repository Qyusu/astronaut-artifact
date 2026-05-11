import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, List, Dict, Tuple


class IPQLRAGPMCZZFeatureMap(BaseFeatureMap):
    """IPQ-LRA-GP-MCZZ: depth-stable template, exact projection, greedy Golomb selection.

    Deterministic, device-agnostic feature map with:
    - Latin time-tiling per-qubit row assignment from fixed 80-row banks (DCT-II and DCT-IV).
    - Exact Euclidean projection onto Box∩L2-ball via Dykstra per layer/channel.
    - Greedy totative multiplier selection for multiscale ZZ supports to reduce collisions.

    Args:
        n_qubits (int): number of qubits
        depth (Optional[int], optional): number of layers; defaults to ceil(80 / n_qubits)
        theta_max (float, optional): global angle cap used to derive per-row/ZZ caps. Defaults to 0.8
        budget_z (float, optional): L2 budget S_Z for Z channel. Defaults to 1.0
        budget_y (float, optional): L2 budget S_Y for Y channel. Defaults to 1.0
        budget_zz_small (float, optional): L2 budget S_ZZ for smallest scale (k=2). Defaults to 0.2
        budget_zz_mid (float, optional): L2 budget S_ZZ for mid scale (k=8). Defaults to 0.5
        budget_zz_large (float, optional): L2 budget S_ZZ for large scale (k=20). Defaults to 0.3
        k_scales (Optional[List[int]], optional): multiscale ZZ support sizes. Defaults to [2, 8, 20]
        seed (int, optional): deterministic seed for all internal choices. Defaults to 13
    """

    def __init__(
        self,
        n_qubits: int,
        depth: Optional[int] = None,
        theta_max: float = 0.8,
        budget_z: float = 1.0,
        budget_y: float = 1.0,
        budget_zz_small: float = 0.2,
        budget_zz_mid: float = 0.5,
        budget_zz_large: float = 0.3,
        k_scales: Optional[List[int]] = None,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth) if depth is not None else max(1, int(np.ceil(80 / max(1, n_qubits))))
        self.theta_max: float = float(theta_max)
        self.budget_z: float = float(budget_z)
        self.budget_y: float = float(budget_y)
        self.budget_zz_small: float = float(budget_zz_small)
        self.budget_zz_mid: float = float(budget_zz_mid)
        self.budget_zz_large: float = float(budget_zz_large)
        self.k_scales: List[int] = list(k_scales) if k_scales is not None else [2, 8, 20]
        self.seed: int = int(seed)

        # fixed constants
        self._M: int = 80  # PCA feature count
        self._pi: float = float(np.pi)
        self._tol_proj: float = 1e-8
        self._max_iter_proj: int = 200

        # Banks: DCT-II (Z) and DCT-IV (Y), 80x80 orthonormal matrices
        self._bank_Z: np.ndarray = self._build_dct2(self._M)
        self._bank_Y: np.ndarray = self._build_dct4(self._M)

        # Latin time-tiling indices r_{t,q} = (t + q) mod 80 for both banks
        self._row_idx: np.ndarray = self._plan_latin_rows()

        # Per-row caps for each bank based on L1 norms: c_r = theta_max / (pi * ||r||_1)
        self._cap_rows_Z: np.ndarray = self._row_caps(self._bank_Z)
        self._cap_rows_Y: np.ndarray = self._row_caps(self._bank_Y)

        # L2 radii per layer for single-qubit channels (R = sqrt(S / n_qubits))
        self._R_Z: float = math.sqrt(max(0.0, self.budget_z) / float(self.n_qubits))
        self._R_Y: float = math.sqrt(max(0.0, self.budget_y) / float(self.n_qubits))

        # Multiscale ZZ setup
        self._N_mod: int = self._M  # modulus for supports
        self._totatives: List[int] = [m for m in range(1, self._N_mod) if math.gcd(m, self._N_mod) == 1]
        rng = np.random.RandomState(self.seed)
        # Base near-Sidon supports per k via greedy construction
        self._base_supports: Dict[int, np.ndarray] = {
            k: self._greedy_sidon_support(k) for k in set(self.k_scales)
        }
        # Caps for ZZ per k: c_k = theta_max / (pi * sqrt(k))
        self._cap_zz_by_k: Dict[int, float] = {k: self.theta_max / (self._pi * math.sqrt(float(k))) for k in set(self.k_scales)}
        # Budgets mapping per k
        self._budget_zz_by_k: Dict[int, float] = {}
        for k in set(self.k_scales):
            if k == 2:
                self._budget_zz_by_k[k] = self.budget_zz_small
            elif k == 8:
                self._budget_zz_by_k[k] = self.budget_zz_mid
            elif k == 20:
                self._budget_zz_by_k[k] = self.budget_zz_large
            else:
                # reasonable default for any other scale
                self._budget_zz_by_k[k] = 0.3
        # Layer schedule of k and greedy multiplier per layer to reduce collisions
        self._k_for_layer: List[int] = [self.k_scales[l % len(self.k_scales)] for l in range(self.depth)]
        self._mult_for_layer: List[int] = self._greedy_multipliers_per_layer()

    # -------------------------- Utility builders --------------------------
    def _build_dct2(self, N: int) -> np.ndarray:
        C = np.zeros((N, N), dtype=float)
        factor0 = math.sqrt(1.0 / N)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                val = math.cos(self._pi / N * (n + 0.5) * k)
                C[k, n] = factor0 * val if k == 0 else factor * val
        return C

    def _build_dct4(self, N: int) -> np.ndarray:
        C = np.zeros((N, N), dtype=float)
        factor = math.sqrt(2.0 / N)
        for k in range(N):
            for n in range(N):
                C[k, n] = factor * math.cos(self._pi / N * (n + 0.5) * (k + 0.5))
        return C

    def _plan_latin_rows(self) -> np.ndarray:
        idx = np.zeros((self.depth, self.n_qubits), dtype=int)
        for t in range(self.depth):
            for q in range(self.n_qubits):
                idx[t, q] = (t + q) % self._M
        return idx

    def _row_caps(self, bank: np.ndarray) -> np.ndarray:
        # c_r = theta_max / (pi * ||r||_1)
        caps = np.zeros(bank.shape[0], dtype=float)
        for r in range(bank.shape[0]):
            l1 = float(np.sum(np.abs(bank[r])))
            l1 = max(l1, 1e-12)
            caps[r] = self.theta_max / (self._pi * l1)
        return caps

    # ----------------- Greedy Sidon base support and multipliers -----------------
    def _greedy_sidon_support(self, k: int) -> np.ndarray:
        # Try to build near-Sidon set of size k modulo N by greedy difference-uniqueness
        N = self._N_mod
        support: List[int] = []
        diff_used = set()  # store ordered positive differences modulo N (excluding 0)
        for candidate in range(N):
            if len(support) == 0:
                support.append(candidate)
                continue
            ok = True
            for s in support:
                d1 = (candidate - s) % N
                d2 = (s - candidate) % N
                if d1 == 0 or d2 == 0 or d1 in diff_used or d2 in diff_used:
                    ok = False
                    break
            if ok:
                # accept and record differences
                for s in support:
                    d1 = (candidate - s) % N
                    d2 = (s - candidate) % N
                    if d1 != 0:
                        diff_used.add(d1)
                    if d2 != 0:
                        diff_used.add(d2)
                support.append(candidate)
                if len(support) >= k:
                    break
        # If not enough, fill remaining deterministically (still unique elements)
        if len(support) < k:
            for candidate in range(N):
                if candidate not in support:
                    support.append(candidate)
                    if len(support) >= k:
                        break
        return np.array(sorted([s % N for s in support[:k]]), dtype=int)

    def _diff_frequency(self, support: np.ndarray, N: int) -> np.ndarray:
        # multiplicity of differences (a-b) mod N for a!=b
        freq = np.zeros(N, dtype=int)
        k = int(support.size)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                d = (int(support[i]) - int(support[j])) % N
                freq[d] += 1
        freq[0] = 0
        return freq

    def _apply_multiplier_to_diff_freq(self, freq: np.ndarray, m: int, N: int) -> np.ndarray:
        # If Δ is base diff freq, then m·Δ permutes indices: f_m[(m*r) mod N] = f[r]
        out = np.zeros_like(freq)
        for r in range(N):
            out[(m * r) % N] = freq[r]
        return out

    def _greedy_multipliers_per_layer(self) -> List[int]:
        # Choose multipliers per layer independently for each scale k
        N = self._N_mod
        chosen_mult: List[int] = [1 for _ in range(self.depth)]
        # Precompute for each k
        base_diff_by_k: Dict[int, np.ndarray] = {
            k: self._diff_frequency(self._base_supports[k], N) for k in set(self.k_scales)
        }
        # Maintain per-k list of previously chosen diff-freq arrays
        prev_freqs: Dict[int, List[np.ndarray]] = {k: [] for k in set(self.k_scales)}
        for l in range(self.depth):
            k = self._k_for_layer[l]
            base_freq = base_diff_by_k[k]
            best_m = None
            best_score = None
            for m in self._totatives:
                f_m = self._apply_multiplier_to_diff_freq(base_freq, m, N)
                # sum overlaps with previous of same k
                score = 0
                for f_prev in prev_freqs[k]:
                    # overlap count ~ sum(min(freqs))
                    score += int(np.minimum(f_m, f_prev).sum())
                if best_score is None or score < best_score or (score == best_score and (best_m is None or m < best_m)):
                    best_score = score
                    best_m = m
            if best_m is None:
                best_m = 1
            chosen_mult[l] = best_m
            prev_freqs[k].append(self._apply_multiplier_to_diff_freq(base_freq, best_m, N))
        return chosen_mult

    # -------------------------- Matching and supports --------------------------
    def _edges_for_layer(self, l: int) -> List[Tuple[int, int]]:
        if self.n_qubits <= 1:
            return []
        # round-robin perfect matching with layer shift
        wires = list(range(self.n_qubits))
        shift = l % self.n_qubits
        wires = wires[shift:] + wires[:shift]
        edges: List[Tuple[int, int]] = []
        for i in range(0, len(wires) - 1, 2):
            a, b = wires[i], wires[i + 1]
            if a < b:
                edges.append((a, b))
            else:
                edges.append((b, a))
        return edges

    # ------------------------------ Projections ------------------------------
    def _proj_box(self, v: np.ndarray, c: np.ndarray) -> np.ndarray:
        return np.minimum(np.maximum(v, 0.0), c)

    def _proj_ball(self, y: np.ndarray, R: float) -> np.ndarray:
        nrm = float(np.linalg.norm(y))
        if nrm <= R or R <= 0.0:
            return y if R > 0.0 else np.zeros_like(y)
        return (R / nrm) * y

    def _proj_dykstra_box_ball(self, v: np.ndarray, c: np.ndarray, R: float) -> np.ndarray:
        # exact Euclidean projection onto {0<=a<=c, ||a||_2<=R}
        a = v.astype(float).copy()
        p = np.zeros_like(a)
        q = np.zeros_like(a)
        for _ in range(self._max_iter_proj):
            y = self._proj_box(a + p, c)
            p = a + p - y
            z = y + q
            a_new = self._proj_ball(z, R)
            q = z - a_new
            if np.linalg.norm(a_new - a) <= self._tol_proj * max(1.0, np.linalg.norm(a)):
                a = a_new
                break
            a = a_new
        return a

    # ------------------------------ Feature map ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the IPQ-LRA-GP-MCZZ feature map.
        The input data is a sample decomposed to 80 PCA features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._M:
            raise ValueError(f"Expected input of length {self._M}, got {x.size}")
        xc = x - 0.5  # center to [-0.5, 0.5]

        # Pre-H layer
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Per-layer encoding
        for t in range(self.depth):
            # Single-qubit Z/Y channels with exact projection per layer
            vZ = np.zeros(self.n_qubits, dtype=float)
            vY = np.zeros(self.n_qubits, dtype=float)
            cZ = np.zeros(self.n_qubits, dtype=float)
            cY = np.zeros(self.n_qubits, dtype=float)
            dotsZ = np.zeros(self.n_qubits, dtype=float)
            dotsY = np.zeros(self.n_qubits, dtype=float)
            for q in range(self.n_qubits):
                rid = self._row_idx[t, q]
                rZ = self._bank_Z[rid]
                rY = self._bank_Y[rid]
                dz = float(np.dot(rZ, xc))
                dy = float(np.dot(rY, xc))
                dotsZ[q] = dz
                dotsY[q] = dy
                vZ[q] = abs(dz)
                vY[q] = abs(dy)
                cZ[q] = self._cap_rows_Z[rid]
                cY[q] = self._cap_rows_Y[rid]
            alphaZ = self._proj_dykstra_box_ball(v=vZ, c=cZ, R=self._R_Z)
            alphaY = self._proj_dykstra_box_ball(v=vY, c=cY, R=self._R_Y)
            for q in range(self.n_qubits):
                theta_z = 2.0 * self._pi * float(alphaZ[q]) * float(dotsZ[q])
                theta_y = 2.0 * self._pi * float(alphaY[q]) * float(dotsY[q])
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # Multiscale ZZ packing with greedy Golomb-permuted supports
            edges = self._edges_for_layer(t)
            m_edges = len(edges)
            if m_edges > 0:
                k = self._k_for_layer[t]
                base = self._base_supports[k]
                m_mult = self._mult_for_layer[t]
                # per-edge shifted supports to diversify spatially
                vZZ = np.zeros(m_edges, dtype=float)
                mean_vals = np.zeros(m_edges, dtype=float)
                cZZ = np.full(m_edges, self._cap_zz_by_k[k], dtype=float)
                for ei, (i, j) in enumerate(edges):
                    supp = (m_mult * base + t + ei) % self._N_mod
                    mval = float(np.mean(xc[supp]))
                    mean_vals[ei] = mval
                    vZZ[ei] = abs(mval)
                Rzz = math.sqrt(max(0.0, self._budget_zz_by_k[k]) / float(m_edges)) if m_edges > 0 else 0.0
                beta = self._proj_dykstra_box_ball(v=vZZ, c=cZZ, R=Rzz)
                for ei, (i, j) in enumerate(edges):
                    phi = 2.0 * self._pi * float(beta[ei]) * float(mean_vals[ei])
                    qml.IsingZZ(phi=phi, wires=[i, j])

        # Post-H layer
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
