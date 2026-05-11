import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import List, Tuple, Optional


class WaDCTSCCFeatureMap(BaseFeatureMap):
    """WaDCT‑SCC (final): Walsh–DCT Multi‑Basis Tiling with Sparse Co‑Prime Chords.

    Design summary:
    - Alternating Walsh/DCT rows (R=160 by default) with deterministic ordering.
    - Per-row train-safe scaling (p95 shrinkage/clamping; defaults to s_r=1/4 if no stats provided).
    - Depth cap via deterministic grouping of rows into per-qubit RZ angles.
    - Layer structure per layer: H^⊗Q → RZ(θ) → ZZ ring (π/4) → optional sparse co-prime chord ZZ → RX(π/2)^⊗Q.
    - Chord schedule: low-discrepancy distances (van-der-Corput) with tiny deterministic modulation.

    Works for any number of qubits (n_qubits ≥ 1). No measurements are included.
    """

    # fixed feature dimension (PCA-compressed sample)
    _D: int = 80

    # p95 shrinkage hyperparameters (fixed defaults per design)
    _N0: int = 100
    _S_BASE: float = 1.0
    _S_MIN: float = 1.0 / 16.0
    _S_DEFAULT: float = 0.25  # equals 1 / (4 * p95_pool) with p95_pool=1

    # chord modulation constants
    _TAU: float = (np.sqrt(5.0) - 1.0) / 2.0

    def __init__(
        self,
        n_qubits: int,
        R: int = 160,
        L_target: Optional[int] = None,
        zeta_ring: float = np.pi / 4.0,
        zeta2: float = np.pi / 12.0,
        chord_every: int = 3,
        delta_chord: float = 0.125,
        beta_supp: float = 0.5,
        p95_fold: Optional[np.ndarray] = None,
        n_fold: Optional[int] = None,
        p95_pool: Optional[np.ndarray] = None,
    ) -> None:
        """Initialize the WaDCT‑SCC feature map.

        Args:
            n_qubits (int): number of qubits
            R (int): total number of canonical rows to encode (default 160)
            L_target (Optional[int]): depth cap; if None, chosen by rules (12 for 9-16 qubits)
            zeta_ring (float): ZZ ring coupling strength per layer
            zeta2 (float): base ZZ chord strength (modulated per layer deterministically)
            chord_every (int): add chord layer every k-th layer (default 3)
            delta_chord (float): tiny modulation amplitude for chord strength
            beta_supp (float): supplemental-row downscale factor in grouped sum
            p95_fold (Optional[np.ndarray]): per-row p95 on |⟨r, x_c⟩| from training fold (shape (R,))
            n_fold (Optional[int]): training fold size used to compute p95_fold (for shrinkage)
            p95_pool (Optional[np.ndarray]): pooled prior p95 per row (shape (R,)) or scalar
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # core settings
        self.n_qubits: int = int(n_qubits)
        self.D: int = self._D
        self.R: int = int(R)
        self.zeta_ring: float = float(zeta_ring)
        self.zeta2_base: float = float(zeta2)
        self.chord_every: int = max(1, int(chord_every))
        self.delta_chord: float = float(delta_chord)
        self.beta_supp: float = float(beta_supp)

        # determine L_target per recommended rules
        L_basis = int(np.ceil(self.R / max(1, self.n_qubits)))
        L_nom = 2 * L_basis
        if L_target is None:
            if self.n_qubits <= 8:
                self.L_target = min(20, L_nom)
            elif self.n_qubits <= 16:
                self.L_target = 12
            else:
                self.L_target = L_nom
        else:
            self.L_target = int(L_target)

        # Build canonical row set (Walsh + DCT) and per-row scales
        walsh_rows = self._build_walsh_rows(dim=self.D, source_pow2=128)  # list of 80 vectors, low→high
        dct_rows = self._build_dct2_rows(dim=self.D)  # list of 80 vectors, low→high
        self._rows: np.ndarray = self._interleave_rows(walsh_rows, dct_rows)  # shape (R=160, 80)

        self._s_row: np.ndarray = self._compute_row_scales(
            p95_fold=p95_fold, n_fold=n_fold, p95_pool=p95_pool
        )  # shape (R,)

        # Depth reduction via grouping
        k = int(np.ceil(L_nom / max(1, self.L_target)))  # grouping factor
        # Hybrid primary/supplemental scheme
        P = int(np.floor(self.n_qubits * self.L_target / 2.0))  # primary capacity
        primary_end = min(P, self.R)
        primary_groups: List[List[int]] = [[i] for i in range(primary_end)]
        supp_idx = list(range(primary_end, self.R))
        supp_groups: List[List[int]] = [supp_idx[i : i + k] for i in range(0, len(supp_idx), k)]
        self._groups: List[List[int]] = primary_groups + supp_groups

        # Layer/slot mapping for groups
        self.L_new: int = int(np.ceil(len(self._groups) / max(1, self.n_qubits)))
        # Ensure we do not exceed L_target too much; k derived should keep L_new <= L_target in practice
        # but we allow slight exceed if rounding causes off-by-one; no truncation for coverage.

        # Precompute chord schedule per layer (distance and modulated strength)
        self._chord_d: List[int] = []
        self._chord_phi: List[float] = []
        for ell in range(self.L_new):
            d_ell = self._ld_coprime_distance(layer_index=ell, Q=self.n_qubits)
            mod = 1.0 + self.delta_chord * (2.0 * (self._frac(ell * self._TAU)) - 1.0)
            self._chord_d.append(d_ell)
            self._chord_phi.append(self.zeta2_base * mod)

    # ------------------------ basis construction helpers ------------------------

    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _build_dct2_rows(self, dim: int) -> List[np.ndarray]:
        """Create orthonormal DCT-II basis rows (k=0..dim-1), low→high frequency order."""
        N = dim
        n = np.arange(N, dtype=float)
        rows: List[np.ndarray] = []
        for k in range(N):
            if k == 0:
                scale = np.sqrt(1.0 / N)
            else:
                scale = np.sqrt(2.0 / N)
            row = scale * np.cos(np.pi * (n + 0.5) * (k / N))
            # L2-normalize defensively
            row = row / (np.linalg.norm(row) + 1e-12)
            rows.append(row.astype(float))
        return rows

    def _hadamard(self, n: int) -> np.ndarray:
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two")
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        H = H / np.sqrt(n)
        return H

    def _walsh_sequency_order_indices(self, n: int) -> np.ndarray:
        # sequency order via Gray-coded indices
        idx = np.arange(n, dtype=int)
        gray = idx ^ (idx >> 1)
        # surrogate sequency by Hamming weight of gray code
        hw = np.array([bin(g).count("1") for g in gray])
        order = np.lexsort((gray, hw))  # sort by hw then by gray for determinism
        return order

    def _build_walsh_rows(self, dim: int, source_pow2: int = 128) -> List[np.ndarray]:
        """Construct dim Walsh-like rows by cropping a larger sequency-ordered Hadamard and normalizing.
        Returns dim vectors of length dim in low→high sequency order (approximate after cropping).
        """
        N = int(source_pow2)
        H = self._hadamard(N)  # N x N
        order = self._walsh_sequency_order_indices(N)
        H = H[order, :]
        # crop to first 'dim' columns then take first 'dim' rows
        Hc = H[:dim, :dim]  # dim x dim top-left block
        rows: List[np.ndarray] = []
        for r in range(dim):
            v = Hc[r].copy()
            v = v / (np.linalg.norm(v) + 1e-12)
            rows.append(v.astype(float))
        return rows

    def _interleave_rows(self, A: List[np.ndarray], B: List[np.ndarray]) -> np.ndarray:
        assert len(A) == self.D and len(B) == self.D
        rows: List[np.ndarray] = []
        for i in range(self.D):
            rows.append(A[i])
            rows.append(B[i])
        M = np.stack(rows, axis=0)
        return M  # shape (2*D, D)

    # ------------------------- scaling (p95 shrinkage) -------------------------

    def _compute_row_scales(
        self,
        p95_fold: Optional[np.ndarray],
        n_fold: Optional[int],
        p95_pool: Optional[np.ndarray],
    ) -> np.ndarray:
        R = self.R
        if p95_fold is None or n_fold is None:
            return np.full(R, self._S_DEFAULT, dtype=float)
        p95_fold = np.asarray(p95_fold, dtype=float).reshape(-1)
        if p95_fold.size != R:
            # fallback to default if shape mismatch
            return np.full(R, self._S_DEFAULT, dtype=float)
        # pooled prior
        if p95_pool is None:
            p95_pool_vec = np.ones(R, dtype=float)
        else:
            p95_pool_arr = np.asarray(p95_pool, dtype=float)
            if p95_pool_arr.size == 1:
                p95_pool_vec = np.full(R, float(p95_pool_arr.item()), dtype=float)
            else:
                p95_pool_arr = p95_pool_arr.reshape(-1)
                if p95_pool_arr.size != R:
                    p95_pool_vec = np.ones(R, dtype=float)
                else:
                    p95_pool_vec = p95_pool_arr
        alpha = min(1.0, float(n_fold) / float(self._N0))
        p95_shrink = alpha * p95_fold + (1.0 - alpha) * p95_pool_vec
        s_candidate = 1.0 / (4.0 * (p95_shrink + 1e-12))
        s_clamped = np.clip(s_candidate, self._S_MIN, self._S_BASE)
        return s_clamped.astype(float)

    # --------------------------- chord scheduling ---------------------------

    def _vdc(self, n: int, base: int = 2) -> float:
        # van-der-Corput sequence (base-2)
        vdc = 0.0
        denom = 1.0
        nn = n + 1  # start from 1 for better spread
        while nn > 0:
            nn, rem = divmod(nn, base)
            denom *= base
            vdc += rem / denom
        return vdc

    def _nearest_coprime_distance(self, cand: int, Q: int) -> int:
        if Q <= 1:
            return 0
        # search nearest candidate with gcd(..., Q)=1 in wrap-around distance
        offsets = [0]
        for t in range(1, Q):
            offsets.extend([t, -t])
        for off in offsets:
            d = 1 + ((cand - 1 + off) % (Q - 1))
            if gcd(d, Q) == 1:
                return d
        return 1

    def _ld_coprime_distance(self, layer_index: int, Q: int) -> int:
        if Q <= 1:
            return 0
        u = self._vdc(layer_index, base=2)
        cand = 1 + int(np.floor(u * (Q - 1)))
        return self._nearest_coprime_distance(cand, Q)

    def _unique_pairs_distance(self, Q: int, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        seen = set()
        for i in range(Q):
            j = (i + d) % Q
            if i == j:
                continue
            a, b = (i, j) if i < j else (j, i)
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    # ------------------------------ feature map ------------------------------

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of WaDCT‑SCC feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        xc = np.asarray(x, dtype=float).reshape(-1)
        if xc.shape[0] != self.D:
            raise ValueError(f"Expected input of shape ({self.D},), got {xc.shape}")
        xc = xc - 0.5

        Q = self.n_qubits
        wires = list(range(Q))

        # iterate layers
        total_groups = len(self._groups)
        for ell in range(self.L_new):
            # H layer
            for q in wires:
                qml.Hadamard(wires=q)

            # RZ encoding (grouped linear sums)
            for q in wires:
                m = ell * Q + q
                theta = 0.0
                if m < total_groups:
                    grp = self._groups[m]
                    for r_idx in grp:
                        # supplemental downscale beyond primary block
                        s_eff = self._s_row[r_idx]
                        if r_idx >= min(int(np.floor(Q * self.L_target / 2.0)), self.R):
                            s_eff *= self.beta_supp
                        theta += s_eff * float(np.dot(self._rows[r_idx], xc))
                theta = 2.0 * np.pi * theta
                qml.RZ(phi=theta, wires=q)

            # ZZ ring entangler
            if Q >= 2:
                for i in range(Q):
                    j = (i + 1) % Q
                    if i < j:
                        qml.IsingZZ(phi=self.zeta_ring, wires=[i, j])

            # Sparse co-prime chord every k-th layer
            if self.chord_every > 0 and (ell % self.chord_every == 0) and Q >= 2:
                d = self._chord_d[ell]
                phi = self._chord_phi[ell]
                for (i, j) in self._unique_pairs_distance(Q=Q, d=d):
                    qml.IsingZZ(phi=phi, wires=[i, j])

            # RX mixer
            for q in wires:
                qml.RX(phi=np.pi / 2.0, wires=q)
