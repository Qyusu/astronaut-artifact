import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class SDDExRMKFeatureMap(BaseFeatureMap):
    """SD-DEx-RMK (final refined) feature map.

    Linear, non-trainable feature map with deterministic mask composition, block-local rows,
    dual shift-and-swap echo shells, Gray-axis single-qubit uploads, and high-percentile scaling.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of logical layers. Defaults to 2.
        percentile (float, optional): calibration percentile p0 in [99, 99.9]. Defaults to 99.5.
        mu_coherence (float, optional): mutual-coherence cap for row selection. Defaults to 0.22.
        frac_global_dense (float, optional): fraction of wires using dense spectral rows in post stage. Defaults to 0.10.
        seed (int, optional): deterministic seed for all constructions. Defaults to 2027.

    Notes:
        - Input x must be shape (80,), values typically in [0,1].
        - All rotation angles are linear in x and non-trainable; angles are clipped to |theta|<=0.95*pi.
        - Pattern is device-agnostic and scales to arbitrary n_qubits.
    """

    # Fixed design constants (non-essential hyperparameters)
    D_INPUT: int = 80
    EPS_COORD: float = 1e-6
    EPS_ROW: float = 1e-6
    THETA_CLIP: float = 0.95 * np.pi
    # Stage caps (radians)
    THETA_CAPS: Dict[str, float] = {
        "pre": 0.45 * np.pi,
        "cenA": 0.50 * np.pi,
        "cenB": 0.50 * np.pi,
        "post": 0.55 * np.pi,
    }
    # Gray triad axes
    G_AXES: Tuple[str, str, str, str] = ("X", "Y", "Z", "Y")

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        percentile: float = 99.5,
        mu_coherence: float = 0.22,
        frac_global_dense: float = 0.10,
        seed: int = 2027,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = max(1, int(n_layers))
        self.percentile: float = float(percentile)
        self.mu: float = float(mu_coherence)
        self.frac_global_dense: float = float(frac_global_dense)
        self.seed: int = int(seed)

        # RNG
        self._rng = np.random.RandomState(self.seed)

        # Pseudo calibration set in [0,1]^80
        self._n_cal: int = max(8 * self.D_INPUT, 640)
        self._X_cal: np.ndarray = self._rng.rand(self._n_cal, self.D_INPUT)

        # Coordinate scaling S from high percentile of |x_j|
        self.coord_scale: np.ndarray = self._build_coord_scale(self._X_cal, self.percentile)
        self._X_cal_tilde: np.ndarray = self._X_cal * self.coord_scale[None, :]
        # Numeric safety to avoid inf/nan during matmul
        self._X_cal_tilde = np.nan_to_num(self._X_cal_tilde, copy=False, nan=0.0, posinf=1e6, neginf=-1e6)

        # Deterministic block-local base rows and dense spectral rows
        self.local_rows: np.ndarray = self._build_block_local_rows(d=self.D_INPUT)
        self.dense_rows: np.ndarray = self._build_dense_rows(d=self.D_INPUT)

        # Low-coherence selection (greedy, |<ri,rj>|<=mu)
        self.local_rows = self._select_low_coherence_rows(self.local_rows, self.mu)
        self.dense_rows = self._select_low_coherence_rows(self.dense_rows, self.mu)

        # Layerwise ±1 bank H_l
        self.H_bank: List[np.ndarray] = [self._layer_sign_bank(l) for l in range(self.n_layers)]

        # Precompute per-stage row scales using sampled masks (with H_l composition)
        self.scale_local: Dict[str, np.ndarray] = {}
        self.scale_dense: Dict[str, np.ndarray] = {}
        for stage in ("pre", "cenA", "cenB", "post"):
            self.scale_local[stage] = self._calibrate_row_scales(self.local_rows, stage)
            self.scale_dense[stage] = self._calibrate_row_scales(self.dense_rows, stage)

        # Ring-chord steps and A/B split
        self.S_all: List[int] = self._ring_chord_steps(self.n_qubits)
        self.S_A: List[int] = [s for i, s in enumerate(self.S_all) if i % 2 == 0]
        self.S_B: List[int] = [s for i, s in enumerate(self.S_all) if i % 2 == 1]

        # Global-dense wire selection for post stage
        self.global_dense_wires: List[int] = self._select_global_dense_wires(self.n_qubits, self.frac_global_dense)

    # --------------------- Calibration helpers ---------------------
    def _build_coord_scale(self, X_cal: np.ndarray, percentile: float) -> np.ndarray:
        p = np.percentile(np.abs(X_cal), q=percentile, axis=0)
        s = 1.0 / np.maximum(self.EPS_COORD, p)
        s = np.nan_to_num(s, nan=1.0, posinf=1e6, neginf=1e6)
        return s.astype(float)

    def _mean_center_norm(self, r: np.ndarray) -> np.ndarray:
        r_mc = r - np.mean(r)
        nrm = np.linalg.norm(r_mc) + 1e-12
        return (r_mc / nrm).astype(float)

    def _build_block_local_rows(self, d: int) -> np.ndarray:
        # Deterministic grouping into B blocks; emphasize inside block, small ±1 tails outside
        B = 10  # matches 10-qubit eval but map stays data-agnostic
        sizes = [d // B + (1 if i < (d % B) else 0) for i in range(B)]
        starts = np.cumsum([0] + sizes[:-1]).tolist()
        rows: List[np.ndarray] = []
        j = np.arange(d)
        tail_amp = 0.15
        for b, start in enumerate(starts):
            width = sizes[b]
            center = start + width / 2.0
            sigma = max(1.0, width / 3.0)
            # Gaussian-like local
            r_g = np.exp(-0.5 * ((j - center) / sigma) ** 2)
            tail = self._rng.choice([-1.0, 1.0], size=d)
            r_g = r_g + tail_amp * tail
            rows.append(self._mean_center_norm(r_g))
            # Triangular ramp over block
            r_t = np.zeros(d)
            blk = slice(start, start + width)
            if width > 1:
                r_t[blk] = np.linspace(-1.0, 1.0, width)
            tail2 = self._rng.choice([-1.0, 1.0], size=d)
            r_t = r_t + tail_amp * tail2
            rows.append(self._mean_center_norm(r_t))
        # Add a few dilated locals to vary supports
        for s in (2, 4):
            step = max(1, width // s)
            for start in range(0, d, max(7, step)):
                sigma = max(1.0, 0.75 * step)
                r = np.exp(-0.5 * ((j - start) / sigma) ** 2)
                r += tail_amp * self._rng.choice([-1.0, 1.0], size=d)
                rows.append(self._mean_center_norm(r))
        return np.array(rows, dtype=float)

    def _build_dense_rows(self, d: int) -> np.ndarray:
        # Dense low-frequency sin/cos with incommensurate freqs and two random dense rows
        freqs = [3, 5, 7, 11]
        j = np.arange(d)
        rows: List[np.ndarray] = []
        for f in freqs:
            rows.append(self._mean_center_norm(np.sin(2 * np.pi * f * j / d)))
            rows.append(self._mean_center_norm(np.cos(2 * np.pi * f * j / d)))
        self._rng.seed(self.seed + 4049)
        for _ in range(2):
            rows.append(self._mean_center_norm(self._rng.randn(d)))
        return np.array(rows, dtype=float)

    def _select_low_coherence_rows(self, rows: np.ndarray, mu: float) -> np.ndarray:
        selected: List[np.ndarray] = []
        for r in rows:
            if not selected:
                selected.append(r)
                continue
            ip = np.abs(np.dot(np.array(selected), r))
            if np.all(ip <= mu):
                selected.append(r)
        return np.array(selected, dtype=float)

    # --------------------- Masks and banks ---------------------
    def _walsh_mask(self, index: int, d: int) -> np.ndarray:
        j = np.arange(d)
        parity = np.vectorize(lambda x: bin(x & index).count("1") % 2)(j)
        return np.where(parity == 0, 1.0, -1.0).astype(float)

    def _kerdock_like_mask(self, index: int, d: int) -> np.ndarray:
        rng = np.random.RandomState(self.seed + 1543 * (1 + index))
        m = rng.randn(d)
        return np.where(m >= 0.0, 1.0, -1.0).astype(float)

    def _layer_sign_bank(self, layer: int) -> np.ndarray:
        # Deterministic ±1 pattern not factorable across contiguous blocks
        d = self.D_INPUT
        j = np.arange(d)
        f1 = 3 + (2 * layer) % 13
        f2 = 5 + (3 * layer) % 17
        sgn = np.sign(np.sin(2 * np.pi * f1 * j / d) + 0.6 * np.cos(2 * np.pi * f2 * j / d))
        sgn[sgn == 0.0] = 1.0
        return sgn.astype(float)

    def _compose_mask(self, stage: str, layer: int, index: int, d: int) -> np.ndarray:
        if stage in ("pre", "cenA"):
            base = self._walsh_mask(index=index, d=d)
        else:
            base = self._kerdock_like_mask(index=index, d=d)
        return base * self.H_bank[layer]

    def _calibrate_row_scales(self, rows: np.ndarray, stage: str) -> np.ndarray:
        # Sample a small set of composed masks to compute robust percentile scale
        d = rows.shape[1] if rows.ndim == 2 else self.D_INPUT
        mask_inds = list(range(0, 12))
        cap = float(self.THETA_CAPS[stage])
        scales: List[float] = []
        for r in rows:
            percs: List[float] = []
            for mi in mask_inds:
                # compose with layer-0 and layer-1 banks to capture variation
                for lprobe in range(min(2, self.n_layers)):
                    m = self._compose_mask(stage=stage, layer=lprobe, index=mi, d=d)
                    rr = m * r
                    # safe projection to mitigate overflow/invalid warnings
                    xt = self._X_cal_tilde
                    proj = xt @ rr
                    p = np.percentile(np.abs(proj), q=self.percentile)
                    percs.append(float(p))
            p_med = float(np.median(percs))
            s_val = cap / max(self.EPS_ROW, p_med)
            scales.append(s_val)
        return np.array(scales, dtype=float)

    # --------------------- Ring-chord echoes ---------------------
    def _ring_chord_steps(self, n: int) -> List[int]:
        S = [1]
        if n // 2 > 0:
            S.append(n // 2)
        if n // 3 > 0:
            S.append(n // 3)
        S = [s for s in sorted(set(S)) if s > 0]
        return S

    def _coprime_tau(self, n: int) -> int:
        for t in range(2, n):
            if np.gcd(t, n) == 1:
                return t
        return 1

    def _E_shell_family(self, step: int, tau: int, offset: int) -> None:
        # Windows W_s(k) built from anchors q_k = (k*tau + offset) mod n
        n = self.n_qubits
        m_win = max(1, int(np.ceil(self.D_INPUT / n)))
        anchors = [int((k * tau + offset) % n) for k in range(m_win)]
        # First set of parallel CZ edges (q, q+step)
        for q in anchors:
            a = q
            b = (q + step) % n
            if a != b:
                qml.CZ(wires=[a, b])
        # Second set (q+step, q+2*step)
        for q in anchors:
            a = (q + step) % n
            b = (q + 2 * step) % n
            if a != b:
                qml.CZ(wires=[a, b])

    # --------------------- Twirl and axes ---------------------
    def _apply_twirl(self, layer: int, dagger: bool = False) -> None:
        for q in range(self.n_qubits):
            if not dagger:
                qml.Hadamard(wires=q)
                if ((layer + q) % 2) == 0:
                    qml.S(wires=q)
                else:
                    qml.adjoint(qml.S)(wires=q)
            else:
                if ((layer + q) % 2) == 0:
                    qml.adjoint(qml.S)(wires=q)
                else:
                    qml.S(wires=q)
                qml.Hadamard(wires=q)

    def _axis_gate(self, axis: str):
        if axis == "X":
            return qml.RX
        if axis == "Y":
            return qml.RY
        if axis == "Z":
            return qml.RZ
        raise ValueError(f"Unsupported axis: {axis}")

    def _stage_axis(self, stage: str, layer: int, wire: int) -> str:
        if stage == "pre":
            return self.G_AXES[(layer + wire) % 4]
        if stage == "post":
            return self.G_AXES[(layer + wire + 1) % 4]
        # centers: checkerboard X/Y with swap between A and B
        if stage == "cenA":
            return "X" if ((wire + layer) % 2 == 0) else "Y"
        if stage == "cenB":
            return "Y" if ((wire + layer) % 2 == 0) else "X"
        return "X"

    # --------------------- Scheduling helpers ---------------------
    def _row_index(self, layer: int, wire: int, stage: str, bank_size: int) -> int:
        stage_id = {"pre": 0, "cenA": 1, "cenB": 2, "post": 3}[stage]
        idx = (37 * (layer + 1) + 29 * (wire + 3) + 17 * (stage_id + 5)) % max(1, bank_size)
        return int(idx)

    def _codeword_index(self, layer: int, wire: int, stage: str, pool_size: int) -> int:
        # Deterministic, wide-stride schedule for large Hamming distance
        stage_id = {"pre": 0, "cenA": 1, "cenB": 2, "post": 3}[stage]
        step = 2 * (stage_id + 3) + 1
        idx = (step * (wire + 1) + (11 * (layer + 1))) % max(1, pool_size)
        return int(idx)

    def _select_global_dense_wires(self, n_qubits: int, frac: float) -> List[int]:
        """Deterministically select a subset of wires to use dense rows in the post stage.
        Uses a seed-based permutation for reproducibility.
        """
        if n_qubits <= 0 or frac <= 0.0:
            return []
        k = int(np.ceil(max(0.0, min(1.0, float(frac))) * n_qubits))
        if k <= 0:
            return []
        rng = np.random.RandomState(self.seed + 7001)
        perm = rng.permutation(n_qubits).tolist()
        sel = sorted(perm[:k])
        return sel

    # --------------------- Core application ---------------------
    def _apply_stage(self, x_tilde: np.ndarray, stage: str, layer: int, use_dense_post: bool = False) -> None:
        # Choose row bank and per-stage scales
        if stage == "post" and use_dense_post:
            bank_rows = self.dense_rows
            bank_scales = self.scale_dense[stage]
        else:
            bank_rows = self.local_rows
            bank_scales = self.scale_local[stage]
        bank_size = bank_rows.shape[0]
        d = self.D_INPUT
        pool_size = 256  # codeword pool size for mask index space
        # sanitize x_tilde to prevent invalid/overflow in matmul
        x_tilde_safe = np.nan_to_num(x_tilde, nan=0.0, posinf=1e6, neginf=-1e6)
        for q in range(self.n_qubits):
            idx_r = self._row_index(layer=layer, wire=q, stage=stage, bank_size=bank_size)
            r = bank_rows[idx_r]
            # Compose mask = codeword ⊙ H_l
            cw_idx = self._codeword_index(layer=layer, wire=q, stage=stage, pool_size=pool_size)
            m = self._compose_mask(stage=stage, layer=layer, index=cw_idx, d=d)
            r_masked = m * r
            s_rg = bank_scales[idx_r]
            # safe dot to avoid overflow warnings
            dp = float(np.dot(r_masked, x_tilde_safe))
            dp = float(np.clip(dp, -1e12, 1e12))
            theta = float(s_rg * dp)
            theta = float(np.clip(theta, -self.THETA_CLIP, self.THETA_CLIP))
            axis = self._stage_axis(stage=stage, layer=layer, wire=q)
            self._axis_gate(axis)(phi=theta, wires=q)

    # --------------------- Public API ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare x (trim/pad) and coordinate scaling
        if x.ndim != 1:
            x = np.ravel(x)
        if x.shape[0] < self.D_INPUT:
            x_pad = np.zeros(self.D_INPUT, dtype=float)
            x_pad[: x.shape[0]] = x.astype(float)
            x = x_pad
        elif x.shape[0] > self.D_INPUT:
            x = x[: self.D_INPUT]
        x = x.astype(float)
        x_tilde = x * self.coord_scale
        x_tilde = np.nan_to_num(x_tilde, nan=0.0, posinf=1e6, neginf=-1e6)

        # Entanglement scheduling params
        tau = self._coprime_tau(self.n_qubits)

        # Logical layers
        for l in range(self.n_layers):
            # Twirl T_l
            self._apply_twirl(layer=l, dagger=False)

            # Pre uploads
            self._apply_stage(x_tilde=x_tilde, stage="pre", layer=l)

            # Center echoes: A then B for odd l, swap for even l
            order = ("A", "B") if (l % 2 == 1) else ("B", "A")
            for fam in order:
                if fam == "A":
                    for s in self.S_A:
                        self._E_shell_family(step=s, tau=tau, offset=(3 * l + 1) % self.n_qubits)
                        self._apply_stage(x_tilde=x_tilde, stage="cenA", layer=l)
                        self._E_shell_family(step=s, tau=tau, offset=(3 * l + 1) % self.n_qubits)
                else:
                    for s in self.S_B:
                        self._E_shell_family(step=s, tau=tau, offset=(3 * l + 2) % self.n_qubits)
                        self._apply_stage(x_tilde=x_tilde, stage="cenB", layer=l)
                        self._E_shell_family(step=s, tau=tau, offset=(3 * l + 2) % self.n_qubits)

            # Post uploads: dense rows on selected wires, local on the rest
            dense_set = set(self.global_dense_wires)
            # Dense wires
            if len(dense_set) > 0 and self.dense_rows.shape[0] > 0:
                for q in range(self.n_qubits):
                    if q not in dense_set:
                        continue
                    # apply only to this wire
                    # Choose bank/scales
                    bank_rows = self.dense_rows
                    bank_scales = self.scale_dense["post"]
                    bank_size = bank_rows.shape[0]
                    d = self.D_INPUT
                    idx_r = self._row_index(layer=l, wire=q, stage="post", bank_size=bank_size)
                    r = bank_rows[idx_r]
                    cw_idx = self._codeword_index(layer=l, wire=q, stage="post", pool_size=256)
                    m = self._compose_mask(stage="post", layer=l, index=cw_idx, d=d)
                    r_masked = m * r
                    s_rg = bank_scales[idx_r]
                    dp = float(np.dot(r_masked, x_tilde))
                    dp = float(np.clip(dp, -1e12, 1e12))
                    theta = float(s_rg * dp)
                    theta = float(np.clip(theta, -self.THETA_CLIP, self.THETA_CLIP))
                    axis = self._stage_axis(stage="post", layer=l, wire=q)
                    self._axis_gate(axis)(phi=theta, wires=q)
            # Remaining wires use local rows
            for q in range(self.n_qubits):
                if q in dense_set:
                    continue
                bank_rows = self.local_rows
                bank_scales = self.scale_local["post"]
                bank_size = bank_rows.shape[0]
                d = self.D_INPUT
                idx_r = self._row_index(layer=l, wire=q, stage="post", bank_size=bank_size)
                r = bank_rows[idx_r]
                cw_idx = self._codeword_index(layer=l, wire=q, stage="post", pool_size=256)
                m = self._compose_mask(stage="post", layer=l, index=cw_idx, d=d)
                r_masked = m * r
                s_rg = bank_scales[idx_r]
                dp = float(np.dot(r_masked, x_tilde))
                dp = float(np.clip(dp, -1e12, 1e12))
                theta = float(s_rg * dp)
                theta = float(np.clip(theta, -self.THETA_CLIP, self.THETA_CLIP))
                axis = self._stage_axis(stage="post", layer=l, wire=q)
                self._axis_gate(axis)(phi=theta, wires=q)

            # Twirl T_l^†
            self._apply_twirl(layer=l, dagger=True)
