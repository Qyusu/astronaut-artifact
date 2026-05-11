import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class DuETDS99RMKFeatureMap(BaseFeatureMap):
    """DuET-DS99-RMK (refined) feature map.

    Linear, non-trainable, device-agnostic feature map with incremental data uploads,
    ring-chord echo shells, and deterministic offline-style calibration.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of logical layers L. Defaults to 2.
        m_micro (int, optional): number of micro-uploads per upload class. Defaults to 2.
        percentile (float, optional): percentile p in [99, 99.5] used for calibration. Defaults to 99.2.
        mu_coherence (float, optional): mutual coherence cap for row selection. Defaults to 0.22.
        seed (int, optional): deterministic seed for constructions. Defaults to 1337.

    Notes:
        - Input x is assumed to have shape (80,) with values in [0, 1].
        - All encodings are linear in x and non-trainable.
        - Angles are deterministically clipped to |theta| <= 0.95*pi.
    """

    # fixed design constants (non-essential hyperparameters)
    D_INPUT: int = 80
    EPS_COORD: float = 1e-6
    EPS_ROW: float = 1e-6
    FRAC_GLOBAL_DENSE: float = 0.15
    THETA_CLIP: float = 0.95 * np.pi
    # stage angle caps used for calibration (fraction of pi)
    THETA_CAPS: Dict[str, float] = {
        "pre": 0.45 * np.pi,
        "cenA": 0.50 * np.pi,
        "cenB": 0.50 * np.pi,
        "post": 0.55 * np.pi,
    }
    # Gray schedule base
    G_AXES: Tuple[str, str, str, str] = ("X", "Y", "Z", "Y")

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 2,
        m_micro: int = 2,
        percentile: float = 99.2,
        mu_coherence: float = 0.22,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = max(1, int(n_layers))
        self.m_micro: int = max(1, int(m_micro))
        self.percentile: float = float(percentile)
        self.mu: float = float(mu_coherence)
        self.seed: int = int(seed)

        # deterministic RNG
        self._rng = np.random.RandomState(self.seed)

        # Build deterministic pseudo-calibration dataset X_cal in [0,1]^{80}
        self._n_cal: int = max(8 * self.D_INPUT, 512)
        self._X_cal: np.ndarray = self._rng.rand(self._n_cal, self.D_INPUT)

        # Coordinate scaling S = diag(s_j) from percentile of |x_j|
        self.coord_scale: np.ndarray = self._build_coord_scale(
            X_cal=self._X_cal, percentile=self.percentile
        )
        self._X_cal_tilde: np.ndarray = self._X_cal * self.coord_scale[None, :]

        # Construct row banks (local and dense) and select with coherence cap
        local_candidates = self._build_local_rows(d=self.D_INPUT)
        dense_candidates = self._build_dense_rows(d=self.D_INPUT)

        self.local_rows: np.ndarray = self._select_low_coherence_rows(
            rows=local_candidates, mu=self.mu
        )
        self.dense_rows: np.ndarray = self._select_low_coherence_rows(
            rows=dense_candidates, mu=self.mu
        )

        # Precompute per-stage row scales via percentile calibration (masked variants sampled)
        self.scale_local: Dict[str, np.ndarray] = {}
        self.scale_dense: Dict[str, np.ndarray] = {}
        for stage in ("pre", "cenA", "cenB", "post"):
            self.scale_local[stage] = self._calibrate_row_scales(
                rows=self.local_rows, stage=stage
            )
            self.scale_dense[stage] = self._calibrate_row_scales(
                rows=self.dense_rows, stage=stage
            )

        # Determine ring-chord steps and split to A/B families
        self.S_all: List[int] = self._ring_chord_steps(self.n_qubits)
        self.S_A: List[int] = [s for i, s in enumerate(self.S_all) if i % 2 == 0]
        self.S_B: List[int] = [s for i, s in enumerate(self.S_all) if i % 2 == 1]

        # Select global-dense wires for post stage (fixed deterministic spread)
        self.global_dense_wires: List[int] = self._select_global_dense_wires(
            n_qubits=self.n_qubits, frac=self.FRAC_GLOBAL_DENSE
        )

    # --------------------- Calibration helpers ---------------------
    def _build_coord_scale(self, X_cal: np.ndarray, percentile: float) -> np.ndarray:
        # s_j = 1 / max(eps, perc_p(|x_j|))
        p = np.percentile(np.abs(X_cal), q=percentile, axis=0)
        s = 1.0 / np.maximum(self.EPS_COORD, p)
        return s.astype(float)

    def _mean_center_norm(self, r: np.ndarray) -> np.ndarray:
        r_mc = r - np.mean(r)
        nrm = np.linalg.norm(r_mc) + 1e-12
        return (r_mc / nrm).astype(float)

    def _build_local_rows(self, d: int) -> np.ndarray:
        # Families with widths w in {3,5} and dilations s in {1,2,4}
        rows: List[np.ndarray] = []
        for s in (1, 2, 4):
            stride = 5 * s
            centers = list(range(0, d, stride))
            for w in (3, 5):
                sigma = max(1.0, (w * s) / 2.0)
                for c in centers:
                    j = np.arange(d)
                    r = np.exp(-0.5 * ((j - c) / sigma) ** 2)
                    rows.append(self._mean_center_norm(r))
        # Add a few ramp-style local rows (triangular windows)
        for s in (1, 2):
            win = max(6, 10 // s)
            for start in range(0, d - win + 1, 7 * s):
                j = np.arange(d)
                wmask = (j >= start) & (j < start + win)
                if not np.any(wmask):
                    continue
                r = np.zeros(d)
                ramp = np.linspace(-1.0, 1.0, np.sum(wmask))
                r[wmask] = ramp
                rows.append(self._mean_center_norm(r))
        return np.array(rows, dtype=float)

    def _build_dense_rows(self, d: int) -> np.ndarray:
        # Dense spectral rows: sin/cos at incommensurate frequencies
        freqs = [3, 5, 7, 11, 13, 17]
        j = np.arange(d)
        rows: List[np.ndarray] = []
        for f in freqs:
            rows.append(self._mean_center_norm(np.sin(2 * np.pi * f * j / d)))
            rows.append(self._mean_center_norm(np.cos(2 * np.pi * f * j / d)))
        # Add two dense random orthogonal-like rows (deterministic)
        self._rng.seed(self.seed + 101)
        for _ in range(2):
            v = self._rng.randn(d)
            rows.append(self._mean_center_norm(v))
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

    def _rm_mask(self, index: int, d: int) -> np.ndarray:
        # Reed-Muller-like (Walsh) mask via parity of bitwise AND
        j = np.arange(d)
        # parity of popcount(index & j)
        parity = np.vectorize(lambda x: bin(x & index).count("1") % 2)(j)
        mask = np.where(parity == 0, 1.0, -1.0)
        return mask.astype(float)

    def _lfsr_like_mask(self, index: int, d: int) -> np.ndarray:
        # Deterministic pseudo-random +/-1 using RNG seeded by index
        rng = np.random.RandomState(self.seed + 7919 * (1 + index))
        mask = rng.randn(d)
        mask = np.where(mask >= 0.0, 1.0, -1.0)
        return mask.astype(float)

    def _calibrate_row_scales(self, rows: np.ndarray, stage: str) -> np.ndarray:
        # Sample a small set of masks per stage and take median percentile to compute scale
        if stage in ("pre", "cenA"):
            mask_fn = self._rm_mask
            mask_count = 6
        else:
            mask_fn = self._lfsr_like_mask
            mask_count = 6
        d = rows.shape[1]
        # Precompute masks
        masks = [mask_fn(i, d) for i in range(mask_count)]
        scales: List[float] = []
        cap = float(self.THETA_CAPS[stage])
        for r in rows:
            # projections across calibration set for each mask
            percs: List[float] = []
            for m in masks:
                rr = m * r
                proj = self._X_cal_tilde @ rr  # shape (n_cal,)
                p = np.percentile(np.abs(proj), q=self.percentile)
                percs.append(float(p))
            p_med = float(np.median(percs))
            s_val = cap / max(self.EPS_ROW, p_med)
            scales.append(s_val)
        return np.array(scales, dtype=float)

    def _ring_chord_steps(self, n: int) -> List[int]:
        S = [1]
        if n // 2 > 0:
            S.append(n // 2)
        if n // 3 > 0 and (n // 3) not in S:
            S.append(n // 3)
        # remove duplicates and zeros; keep ascending but unique
        S = [s for s in sorted(set(S)) if s > 0]
        return S

    def _select_global_dense_wires(self, n_qubits: int, frac: float) -> List[int]:
        k = max(1, int(round(frac * n_qubits)))
        # spread deterministically
        wires = [((3 * i + 1) % n_qubits) for i in range(k)]
        return sorted(list(set(wires)))

    # --------------------- Circuit helpers ---------------------
    def _axis_gate(self, axis: str):
        if axis == "X":
            return qml.RX
        if axis == "Y":
            return qml.RY
        if axis == "Z":
            return qml.RZ
        raise ValueError(f"Unsupported axis: {axis}")

    def _apply_twirl(self, layer: int, dagger: bool = False) -> None:
        # Fixed H and S/S† pattern per layer and wire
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

    def _E_shell(self, step: int) -> None:
        # Two sublayers to avoid collisions, device-agnostic
        n = self.n_qubits
        # sublayer 1: even q
        for q in range(0, n, 2):
            t = (q + step) % n
            if q != t:
                qml.CZ(wires=[q, t])
        # sublayer 2: odd q
        for q in range(1, n, 2):
            t = (q + step) % n
            if q != t:
                qml.CZ(wires=[q, t])

    def _row_index(self, layer: int, q: int, mu: int, stage: str, bank_size: int) -> int:
        # Deterministic row index mapping
        stage_id = {"pre": 0, "cenA": 1, "cenB": 2, "post": 3}[stage]
        idx = (17 * layer + 31 * q + 13 * mu + 7 * stage_id + 97) % max(1, bank_size)
        return int(idx)

    def _stage_axis(self, stage: str, layer: int, q: int, mu: int) -> str:
        if stage == "pre":
            return self.G_AXES[(layer + q) % 4]
        if stage == "post":
            return self.G_AXES[(layer + q + 1) % 4]
        # centerA and centerB: checkerboard X/Y with swap
        parity = (q + layer + mu) % 2
        if stage == "cenA":
            return "X" if parity == 0 else "Y"
        if stage == "cenB":
            return "Y" if parity == 0 else "X"
        return "X"

    def _masked_row(self, stage: str, base_row: np.ndarray, mask_index: int) -> np.ndarray:
        d = base_row.shape[0]
        if stage in ("pre", "cenA"):
            m = self._rm_mask(mask_index, d)
        else:
            m = self._lfsr_like_mask(mask_index, d)
        return m * base_row

    def _apply_micro_uploads(
        self,
        x_tilde: np.ndarray,
        stage: str,
        layer: int,
        bank_rows: np.ndarray,
        bank_scales: np.ndarray,
        micro_index: int,
        dense_only: bool = False,
    ) -> None:
        # Apply a single micro-upload across all wires for a given stage
        bank_size = bank_rows.shape[0]
        for q in range(self.n_qubits):
            # choose row index; for dense_only wires use given bank_rows externally
            idx = self._row_index(layer=layer, q=q, mu=micro_index, stage=stage, bank_size=bank_size)
            r = bank_rows[idx]
            # stage-specific mask index derived from same mapping for variety
            mask_idx = (idx + 19 * (layer + 1) + 23 * (micro_index + 1)) % 256
            r_tilde = self._masked_row(stage=stage, base_row=r, mask_index=mask_idx)
            # per-row per-stage calibration scale
            s_rg = bank_scales[idx]
            # per micro split (equal split)
            c_micro = 1.0 / float(self.m_micro)
            theta = c_micro * s_rg * float(np.dot(r_tilde, x_tilde))
            # final deterministic clip
            theta = float(np.clip(theta, -self.THETA_CLIP, self.THETA_CLIP))
            axis = self._stage_axis(stage=stage, layer=layer, q=q, mu=micro_index)
            gate = self._axis_gate(axis)
            gate(phi=theta, wires=q)

    # --------------------- Public API ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare input vector (trim/pad to D_INPUT) and apply coordinate scaling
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

        # Precompute banks for stages
        local_rows = self.local_rows
        dense_rows = self.dense_rows
        local_scales = self.scale_local
        dense_scales = self.scale_dense

        # Build ring-chord families
        S_A = self.S_A
        S_B = self.S_B

        # logical layers
        for l in range(self.n_layers):
            # Clifford twirl T_l
            self._apply_twirl(layer=l, dagger=False)

            # pre micro-uploads
            for mu in range(self.m_micro):
                self._apply_micro_uploads(
                    x_tilde=x_tilde,
                    stage="pre",
                    layer=l,
                    bank_rows=local_rows,
                    bank_scales=local_scales["pre"],
                    micro_index=mu,
                )

            # Family A echoes + centerA uploads
            for s in S_A:
                self._E_shell(step=s)
                for mu in range(self.m_micro):
                    self._apply_micro_uploads(
                        x_tilde=x_tilde,
                        stage="cenA",
                        layer=l,
                        bank_rows=local_rows,
                        bank_scales=local_scales["cenA"],
                        micro_index=mu,
                    )
                self._E_shell(step=s)

            # Family B echoes + centerB uploads
            for s in S_B:
                self._E_shell(step=s)
                for mu in range(self.m_micro):
                    self._apply_micro_uploads(
                        x_tilde=x_tilde,
                        stage="cenB",
                        layer=l,
                        bank_rows=local_rows,
                        bank_scales=local_scales["cenB"],
                        micro_index=mu,
                    )
                self._E_shell(step=s)

            # post micro-uploads (allocate dense rows to selected wires)
            # Strategy: apply dense_rows to wires in self.global_dense_wires using separate calls
            dense_wires = set(self.global_dense_wires)
            # First, dense wires
            if len(dense_wires) > 0 and dense_rows.shape[0] > 0:
                for mu in range(self.m_micro):
                    # Apply dense uploads only on dense_wires by temporarily skipping others
                    bank_rows = dense_rows
                    bank_scales = dense_scales["post"]
                    bank_size = bank_rows.shape[0]
                    for q in range(self.n_qubits):
                        if q not in dense_wires:
                            continue
                        idx = self._row_index(layer=l, q=q, mu=mu, stage="post", bank_size=bank_size)
                        r = bank_rows[idx]
                        mask_idx = (idx + 19 * (l + 1) + 23 * (mu + 1)) % 256
                        r_tilde = self._masked_row(stage="post", base_row=r, mask_index=mask_idx)
                        s_rg = bank_scales[idx]
                        c_micro = 1.0 / float(self.m_micro)
                        theta = c_micro * s_rg * float(np.dot(r_tilde, x_tilde))
                        theta = float(np.clip(theta, -self.THETA_CLIP, self.THETA_CLIP))
                        axis = self._stage_axis(stage="post", layer=l, q=q, mu=mu)
                        self._axis_gate(axis)(phi=theta, wires=q)
            # Then, local rows for the remaining wires
            rem_wires = [q for q in range(self.n_qubits) if q not in dense_wires]
            if len(rem_wires) > 0 and local_rows.shape[0] > 0:
                for mu in range(self.m_micro):
                    bank_rows = local_rows
                    bank_scales = local_scales["post"]
                    bank_size = bank_rows.shape[0]
                    for q in rem_wires:
                        idx = self._row_index(layer=l, q=q, mu=mu, stage="post", bank_size=bank_size)
                        r = bank_rows[idx]
                        mask_idx = (idx + 19 * (l + 1) + 23 * (mu + 1)) % 256
                        r_tilde = self._masked_row(stage="post", base_row=r, mask_index=mask_idx)
                        s_rg = bank_scales[idx]
                        c_micro = 1.0 / float(self.m_micro)
                        theta = c_micro * s_rg * float(np.dot(r_tilde, x_tilde))
                        theta = float(np.clip(theta, -self.THETA_CLIP, self.THETA_CLIP))
                        axis = self._stage_axis(stage="post", layer=l, q=q, mu=mu)
                        self._axis_gate(axis)(phi=theta, wires=q)

            # Clifford twirl T_l^†
            self._apply_twirl(layer=l, dagger=True)
