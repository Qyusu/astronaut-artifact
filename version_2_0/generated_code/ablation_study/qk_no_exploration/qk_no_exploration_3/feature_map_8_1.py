import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class PalEchoXYZQ95FeatureMap(BaseFeatureMap):
    """PalEcho-XYZ-Q95 feature map (refined, Ω3-aware + CV-safe).

    This implementation follows the provided design: single-qubit Z encodings, palindromic
    two-qubit pair encoders cycling XX/YY/ZZ frames, optional 3-body ZZZ gadgets (triads),
    and simple mixers. Angles are linear functionals of the input x.

    Notes:
    - Scales s_phi, s_gamma, s_3 are deterministically calibrated at init time via
      unlabeled synthetic sampling in [0,1]^80 (q95 aggregation, clamped).
    - Pair and triad sets are deterministic, qubit-count agnostic, and vary by layer.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of logical layers L. Defaults to 2.
        pal_segments (int, optional): number of palindromic segments for pair encoders (odd recommended).
            Defaults to 5.
        triad_density (float, optional): fraction of disjoint triads per layer in [0,1]. Defaults to 0.25.
        theta_95 (float, optional): target per-segment 95th-percentile angle (radians) used in scale calibration.
            Defaults to np.pi/2.
        s_min (float, optional): lower clamp for scales. Defaults to 1e-6.
        s_max (float, optional): upper clamp for scales. Defaults to 10.0.
        alpha (float, optional): RX mixer angle per layer. Defaults to 0.6.
        beta (float, optional): RY mixer angle per layer. Defaults to 0.8.
        use_post_h_on_even (bool, optional): apply H^⊗n after even-indexed layers (1-based). Defaults to True.
        seed (int, optional): RNG seed for deterministic banks and schedules. Defaults to 777.
    """

    # internal calibration sample size (deterministic unlabeled sampler)
    _CALIB_M: int = 512
    _DIM_X: int = 80

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        pal_segments: int = 5,
        triad_density: float = 0.25,
        theta_95: float = np.pi / 2,
        s_min: float = 1e-6,
        s_max: float = 10.0,
        alpha: float = 0.6,
        beta: float = 0.8,
        use_post_h_on_even: bool = True,
        seed: int = 777,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.pal_segments: int = int(max(1, pal_segments))
        self.triad_density: float = float(np.clip(triad_density, 0.0, 1.0))
        self.theta_95: float = float(theta_95)
        self.s_min: float = float(s_min)
        self.s_max: float = float(s_max)
        self.alpha_base: float = float(alpha)
        self.beta_base: float = float(beta)
        self.use_post_h_on_even: bool = bool(use_post_h_on_even)
        self.seed: int = int(seed)

        # per-layer mixers (small per-layer variation for diversity, deterministic)
        self.alpha_l: List[float] = [self.alpha_base * (1.0 + 0.07 * l) for l in range(self.n_layers)]
        self.beta_l: List[float] = [self.beta_base * (1.0 - 0.05 * l) for l in range(self.n_layers)]

        # deterministic banks and combinations
        self._rng = np.random.default_rng(self.seed)
        self._dim_x: int = PalEchoXYZQ95FeatureMap._DIM_X
        self._build_banks_and_combos()
        self._build_pairs_and_triads()
        self._calibrate_scales_by_sampling()

    # ---------- deterministic construction helpers ----------
    def _make_bank(self, rows: int, cols: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        M = rng.standard_normal((rows, cols))
        # row-normalize to unit norm (CV-safe, stable)
        norms = np.linalg.norm(M, axis=1, keepdims=True) + 1e-12
        return M / norms

    def _combo_indices(self, q: int, l: int, size: int) -> Tuple[int, int, int]:
        r1 = (q + 3 * l + 1) % size
        r2 = (7 * q + 11 * l + 2) % size
        r3 = (13 * q + 5 * l + 3) % size
        return r1, r2, r3

    def _combo_signs(self, q: int, l: int) -> Tuple[int, int, int]:
        # deterministic ±1 based on bit-parity
        s1 = 1 if ((q + l) & 1) == 0 else -1
        s2 = 1 if ((q ^ l) & 1) == 0 else -1
        s3 = 1 if (((q * 3 + l * 5) % 4) < 2) else -1
        return s1, s2, s3

    def _build_banks_and_combos(self) -> None:
        n, d, L = self.n_qubits, self._dim_x, self.n_layers
        # bank sizes (have enough rows per qubit)
        size_a = max(3 * n, 64)
        size_b = max(3 * n, 64)
        size_c = max(3 * n, 64)
        # banks per layer (deterministic seeds offset)
        self.A_banks: List[np.ndarray] = [self._make_bank(size_a, d, self.seed + 101 + 31 * l) for l in range(L)]
        self.B_banks: List[np.ndarray] = [self._make_bank(size_b, d, self.seed + 202 + 37 * l) for l in range(L)]
        self.C_banks: List[np.ndarray] = [self._make_bank(size_c, d, self.seed + 303 + 41 * l) for l in range(L)]
        # precompute 3-row signed combinations per layer & qubit
        rt3 = np.sqrt(3.0)
        self.A_tilde: List[np.ndarray] = []  # shape per layer: (n_qubits, d)
        self.B_tilde: List[np.ndarray] = []
        self.C_tilde: List[np.ndarray] = []
        for l in range(L):
            Atil = np.zeros((n, d), dtype=float)
            Btil = np.zeros((n, d), dtype=float)
            Ctil = np.zeros((n, d), dtype=float)
            for q in range(n):
                r1, r2, r3 = self._combo_indices(q=q, l=l, size=self.A_banks[l].shape[0])
                s1, s2, s3 = self._combo_signs(q=q, l=l)
                Atil[q] = (s1 * self.A_banks[l][r1] + s2 * self.A_banks[l][r2] + s3 * self.A_banks[l][r3]) / rt3

                r1, r2, r3 = self._combo_indices(q=q, l=l, size=self.B_banks[l].shape[0])
                s1, s2, s3 = self._combo_signs(q=(q + 1), l=l)
                Btil[q] = (s1 * self.B_banks[l][r1] + s2 * self.B_banks[l][r2] + s3 * self.B_banks[l][r3]) / rt3

                r1, r2, r3 = self._combo_indices(q=q, l=l, size=self.C_banks[l].shape[0])
                s1, s2, s3 = self._combo_signs(q=(q + 2), l=l)
                Ctil[q] = (s1 * self.C_banks[l][r1] + s2 * self.C_banks[l][r2] + s3 * self.C_banks[l][r3]) / rt3
            self.A_tilde.append(Atil)
            self.B_tilde.append(Btil)
            self.C_tilde.append(Ctil)

    def _build_pairs_and_triads(self) -> None:
        n, L = self.n_qubits, self.n_layers
        # disjoint pairs per layer via cyclic offset
        self.pairs: List[List[Tuple[int, int]]] = []
        self.parity_bits: List[List[int]] = []  # p_{ij}
        for l in range(L):
            start = (l % n) if n > 0 else 0
            layer_pairs: List[Tuple[int, int]] = []
            layer_par: List[int] = []
            taken = set()
            idx = start
            while len(layer_pairs) < (n // 2):
                i = idx % n
                j = (idx + 1) % n
                if i not in taken and j not in taken:
                    layer_pairs.append((i, j))
                    taken.add(i)
                    taken.add(j)
                    # deterministic parity bit
                    p = (i + 3 * j + l) & 1
                    layer_par.append(p)
                idx += 2
            self.pairs.append(layer_pairs)
            self.parity_bits.append(layer_par)

        # disjoint triads per layer with density
        self.triads: List[List[Tuple[int, int, int]]] = []
        max_triad = n // 3
        K = int(np.floor(self.triad_density * max_triad))
        for l in range(L):
            layer_triads: List[Tuple[int, int, int]] = []
            if K > 0:
                start = (2 * l) % n
                for k in range(K):
                    i = (start + 3 * k) % n
                    j = (start + 3 * k + 1) % n
                    kq = (start + 3 * k + 2) % n
                    layer_triads.append((i, j, kq))
            self.triads.append(layer_triads)

    def _aggregate(self, arr: np.ndarray) -> float:
        return float(np.median(arr))

    def _q95(self, arr: np.ndarray) -> float:
        return float(np.quantile(arr, 0.95))

    def _calibrate_scales_by_sampling(self) -> None:
        # unlabeled deterministic sampler in [0,1]^d
        rng = np.random.default_rng(self.seed + 999)
        Xs = rng.uniform(low=0.0, high=1.0, size=(self._CALIB_M, self._dim_x))
        L, n = self.n_layers, self.n_qubits
        # pal segments for pair encoders (subsegment scaling)
        Mseg = max(1, self.pal_segments)
        theta_sub = self.theta_95 / float(Mseg)

        self.s_phi: List[float] = []
        self.s_gamma: List[float] = []
        self.s_3: List[float] = []

        for l in range(L):
            # singles
            q95_list = []
            for q in range(n):
                vals = np.abs(Xs @ self.A_tilde[l][q])
                q95_list.append(self._q95(vals))
            agg = self._aggregate(np.asarray(q95_list) + 1e-12)
            s_phi_l = np.clip(theta_sub / agg, self.s_min, self.s_max)
            self.s_phi.append(s_phi_l)

            # pairs
            q95_pairs = []
            if len(self.pairs[l]) > 0:
                Bdot = Xs @ self.B_tilde[l].T  # (m, n)
                for (pidx, (i, j)) in enumerate(self.pairs[l]):
                    pbit = self.parity_bits[l][pidx]
                    comb = (Bdot[:, i] + ((-1) ** pbit) * Bdot[:, j]) / np.sqrt(2.0)
                    q95_pairs.append(self._q95(np.abs(comb)))
                agg = self._aggregate(np.asarray(q95_pairs) + 1e-12)
            else:
                agg = 1.0
            s_g_l = np.clip(theta_sub / agg, self.s_min, self.s_max)
            self.s_gamma.append(s_g_l)

            # triads
            q95_tr = []
            if len(self.triads[l]) > 0:
                Cdot = Xs @ self.C_tilde[l].T  # (m, n)
                for (i, j, kq) in self.triads[l]:
                    comb = (Cdot[:, i] + Cdot[:, j] + Cdot[:, kq]) / np.sqrt(3.0)
                    q95_tr.append(self._q95(np.abs(comb)))
                agg = self._aggregate(np.asarray(q95_tr) + 1e-12)
            else:
                agg = 1.0
            s3_l = np.clip(theta_sub / agg, self.s_min, self.s_max)
            self.s_3.append(s3_l)

        # precompute palindromic frame sequence (XX/YY/ZZ palindrome)
        self._pal_frames: List[str] = self._build_pal_frames(self.pal_segments)

    def _build_pal_frames(self, pal_segments: int) -> List[str]:
        # base cycle
        cycle = ["XX", "YY", "ZZ"]
        half_up = (pal_segments + 1) // 2
        frames_half = [cycle[i % 3] for i in range(half_up)]
        frames = frames_half + list(reversed(frames_half[:-1])) if pal_segments > 1 else frames_half
        return frames

    # ---------- feature map circuit ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Input checks (lightweight)
        if x.ndim != 1 or x.shape[0] != self._dim_x:
            raise ValueError(f"Expected x shape ({self._dim_x},), got {x.shape}.")

        n, L = self.n_qubits, self.n_layers
        wires = list(range(n))

        # initial Hadamards
        for q in wires:
            qml.Hadamard(wires=q)

        for l in range(L):
            # U_Z singles: phi_{l,q}(x) = s_phi^{(l)} * (\tilde a_{l,q}^T x)
            Atil = self.A_tilde[l]
            phi_vec = self.s_phi[l] * (Atil @ x)
            for q in range(n):
                qml.RZ(phi=float(phi_vec[q]), wires=q)

            # pre-mixers: M_pre^{(l)} = RY(beta_l) RX(alpha_l)
            alpha_l = float(self.alpha_l[l])
            beta_l = float(self.beta_l[l])
            for q in range(n):
                qml.RY(phi=beta_l, wires=q)
                qml.RX(phi=alpha_l, wires=q)

            # palindromic pairs E^{(2-pal)} with frames XX/YY/ZZ
            if len(self.pairs[l]) > 0:
                Btil = self.B_tilde[l]
                bdot = Btil @ x  # (n,)
                for pidx, (i, j) in enumerate(self.pairs[l]):
                    pbit = self.parity_bits[l][pidx]
                    gamma = self.s_gamma[l] * (bdot[i] + ((-1) ** pbit) * bdot[j]) / np.sqrt(2.0)
                    # palindrome over frames, equal segmenting
                    seg_phi = float(gamma) / float(max(1, self.pal_segments))
                    for fr in self._pal_frames:
                        if fr == "XX":
                            qml.IsingXX(phi=seg_phi, wires=[i, j])
                        elif fr == "YY":
                            qml.IsingYY(phi=seg_phi, wires=[i, j])
                        else:  # "ZZ"
                            qml.IsingZZ(phi=seg_phi, wires=[i, j])

            # triads E^{(3)} as ZZZ rotations (data-linear, diagonal)
            if len(self.triads[l]) > 0:
                Ctil = self.C_tilde[l]
                cdot = Ctil @ x  # (n,)
                for (i, j, kq) in self.triads[l]:
                    eta = self.s_3[l] * (cdot[i] + cdot[j] + cdot[kq]) / np.sqrt(3.0)
                    # MultiRZ(theta) = exp(i theta/2 Z^{\otimes m}); choose theta=-2*eta for exp(-i eta ZZZ)
                    qml.MultiRZ(theta=float(-2.0 * eta), wires=[i, j, kq])

            # post-layer mixer M_post^{(l)} = H^{\otimes n} for even l (1-based indexing)
            if self.use_post_h_on_even and ((l + 1) % 2 == 0):
                for q in wires:
                    qml.Hadamard(wires=q)
