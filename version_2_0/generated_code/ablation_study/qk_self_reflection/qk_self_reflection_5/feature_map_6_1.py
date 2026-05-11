import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, List, Optional


class TDEKRMFeatureMap(BaseFeatureMap):
    """TDE-KRM: Triad Double-Echo with Kerdock/Reed–Muller Masks and robust dataset scaling.

    Deterministic, depth-limited, linear feature map with locality-aware triad rows,
    double-echo entangling blocks on disjoint neighborhoods, and low-coherence masks.

    Notes:
    - Angles are linear forms in the input x and non-trainable.
    - Optional dataset calibration can be performed via the calibrate method.
    - The construction is independent of the number of qubits (n_qubits) and adapts dynamically.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of encoding layers (circuit depth). Defaults to 3.
        alpha (float, optional): per-layer pre-upload strength coefficient. Defaults to 0.8.
        beta (float, optional): per-layer post-upload strength coefficient. Defaults to 0.8.
        gamma_a (float, optional): center A echo block strength. Defaults to 0.9.
        gamma_b (float, optional): center B echo block strength. Defaults to 0.9.
        theta_cap (float, optional): angle cap used for scaling. Defaults to 0.9 * np.pi.
        seed (int, optional): deterministic seed for mask/codeword scheduling. Defaults to 13.

    Example:
        fm = TDEKRMFeatureMap(10)
        # optionally, provide a calibration set X_cal (num_samples, 80)
        # fm.calibrate(X_cal)
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        alpha: float = 0.8,
        beta: float = 0.8,
        gamma_a: float = 0.9,
        gamma_b: float = 0.9,
        theta_cap: float = 0.9 * np.pi,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.gamma_a: float = float(gamma_a)
        self.gamma_b: float = float(gamma_b)
        self.theta_cap: float = float(theta_cap)
        self.seed: int = int(seed)

        # deterministic wiring parameters
        self._steps: List[int] = self._default_steps(self.n_qubits)
        # deterministic partition of S into S_A and S_B (alternate by index)
        self._steps_A: List[int] = [s for i, s in enumerate(self._steps) if i % 2 == 0]
        self._steps_B: List[int] = [s for i, s in enumerate(self._steps) if i % 2 == 1]
        if len(self._steps_A) == 0 and len(self._steps) > 0:
            # ensure at least one step in A
            self._steps_A = [self._steps[0]]
        if len(self._steps_B) == 0 and len(self._steps) > 1:
            self._steps_B = [self._steps[1]]

        # caches and calibration data
        self._coord_scale: Optional[np.ndarray] = None  # shape (d,)
        self._row_scale: Dict[Tuple[int, int, str], float] = {}
        self._d_cached: Optional[int] = None
        self._mask_cache: Dict[Tuple[str, int, int], np.ndarray] = {}
        self._bit_table_cache: Dict[int, np.ndarray] = {}
        self._coprimes_cache: Dict[int, List[int]] = {}

        # constants for triad pool
        self._triad_shapes: Tuple[str, ...] = ("D", "L", "G")
        self._triad_widths: Tuple[int, ...] = (3, 5)
        self._triad_dilations: Tuple[int, ...] = (1, 2, 4)
        self._eps: float = 1e-9

    # ============================= Public API ============================= #
    def calibrate(self, X_cal: np.ndarray) -> None:
        """Compute dataset-calibrated coordinate and row scalings.

        Args:
            X_cal (np.ndarray): Calibration set of shape (N, d). Values should be in [0, 1].
        """
        if X_cal.ndim != 2:
            raise ValueError("X_cal must be a 2D array of shape (N, d)")
        N, d = X_cal.shape
        self._ensure_prepared(d)

        # Stage 1: coordinate scaling using robust percentile (95th)
        M_coord = np.percentile(np.abs(X_cal), q=95, axis=0)
        M_coord = np.maximum(M_coord, self._eps)
        self._coord_scale = 1.0 / M_coord

        # Prepare scaled calibration set
        Xs = X_cal * self._coord_scale[None, :]

        # Stage 2: row scaling per (layer, qubit, kind)
        kinds = ("pre", "A", "B", "post")
        for l in range(self.layers):
            for q in range(self.n_qubits):
                for kind in kinds:
                    row_vec, _ = self._row_vector(l=l, q=q, kind=kind, d=d)
                    # masked row already normalized; compute robust 95th of |row^T x|
                    projections = Xs @ row_vec
                    M_row = np.percentile(np.abs(projections), q=95)
                    M_row = max(M_row, self._eps)
                    s_row = self.theta_cap / M_row
                    self._row_scale[(l, q, kind)] = float(s_row)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the TDE-KRM feature map.
        The input data is a sample of MNIST image data decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x.ndim != 1:
            raise ValueError("x must be a 1D array of shape (d,)")
        d = x.shape[0]
        self._ensure_prepared(d)

        # Stage 1 coordinate scaling (if not calibrated, use identity)
        if self._coord_scale is None or self._coord_scale.shape[0] != d:
            self._coord_scale = np.ones(d, dtype=float)
        x_tilde = x * self._coord_scale

        # Gray schedule for pre/post axes
        gray_axes = ("X", "Y", "Z", "Y")

        # layer-wise encoding
        for l in range(self.layers):
            # Layer twirl T_l
            for q in range(self.n_qubits):
                if (q + l) % 2 == 0:
                    qml.Hadamard(wires=q)
                else:
                    qml.Hadamard(wires=q)
                    qml.adjoint(qml.S)(wires=q)

            # Pre-upload single-qubit rotations
            for q in range(self.n_qubits):
                row_vec, s_row = self._row_vector(l=l, q=q, kind="pre", d=d)
                angle = self.alpha * s_row * float(np.dot(row_vec, x_tilde))
                axis = gray_axes[(l + q) % 4]
                self._apply_rotation(axis=axis, angle=angle, wire=q)

            # Double-echo center block A
            perm = self._perm_for_layer(l=l)
            if len(self._steps_A) > 0:
                for s in self._steps_A:
                    self._apply_echo_block(perm=perm, step=s)
                for q in range(self.n_qubits):
                    row_vec, s_row = self._row_vector(l=l, q=q, kind="A", d=d)
                    angle = self.gamma_a * s_row * float(np.dot(row_vec, x_tilde))
                    axis = "X" if ((q + l) % 2 == 0) else "Y"
                    self._apply_rotation(axis=axis, angle=angle, wire=q)
                for s in self._steps_A:
                    self._apply_echo_block(perm=perm, step=s)

            # Double-echo center block B (disjoint steps)
            if len(self._steps_B) > 0:
                for s in self._steps_B:
                    self._apply_echo_block(perm=perm, step=s)
                for q in range(self.n_qubits):
                    row_vec, s_row = self._row_vector(l=l, q=q, kind="B", d=d)
                    angle = self.gamma_b * s_row * float(np.dot(row_vec, x_tilde))
                    axis = "Y" if ((q + l) % 2 == 0) else "X"
                    self._apply_rotation(axis=axis, angle=angle, wire=q)
                for s in self._steps_B:
                    self._apply_echo_block(perm=perm, step=s)

            # Post-upload single-qubit rotations
            for q in range(self.n_qubits):
                row_vec, s_row = self._row_vector(l=l, q=q, kind="post", d=d)
                angle = self.beta * s_row * float(np.dot(row_vec, x_tilde))
                axis = gray_axes[(l + q + 1) % 4]
                self._apply_rotation(axis=axis, angle=angle, wire=q)

            # Inverse layer twirl T_l^†
            for q in range(self.n_qubits):
                if (q + l) % 2 == 0:
                    qml.Hadamard(wires=q)
                else:
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)

    # ============================= Internals ============================= #
    def _ensure_prepared(self, d: int) -> None:
        if self._d_cached != d:
            self._d_cached = d
            self._mask_cache.clear()
            # coordinate scale reset deferred until first use/calibration

    @staticmethod
    def _default_steps(n: int) -> List[int]:
        if n <= 1:
            return []
        S = [1]
        if n // 2 > 0 and n % 2 == 0:
            S.append(n // 2)
        if n // 3 > 0:
            S.append(max(1, n // 3))
        # ensure unique and valid (< n)
        S = sorted(list({s for s in S if 0 < s < n}))
        return S

    def _perm_for_layer(self, l: int) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return list(range(n))
        coprimes = self._coprimes_cache.get(n)
        if coprimes is None:
            coprimes = [p for p in range(1, n) if np.gcd(p, n) == 1]
            if len(coprimes) == 0:
                coprimes = [1]
            self._coprimes_cache[n] = coprimes
        p_l = coprimes[l % len(coprimes)]
        o_l = l % n
        return [int((p_l * q + o_l) % n) for q in range(n)]

    def _apply_echo_block(self, perm: List[int], step: int) -> None:
        # sliding windows W_s(k) = {q_k, q_k+s, q_k+2s}, disjoint by step 3*s
        n = self.n_qubits
        if n <= 2 or step <= 0:
            return
        used: set = set()
        stride = 3 * step
        for k in range(0, n, max(1, stride)):
            a = perm[k % n]
            b = perm[(k + step) % n]
            c = perm[(k + 2 * step) % n]
            win = tuple(sorted((a, b, c)))
            if win in used or len({a, b, c}) < 3:
                continue
            used.add(win)
            qml.CZ(wires=[a, b])
            qml.CZ(wires=[b, c])

    @staticmethod
    def _apply_rotation(axis: str, angle: float, wire: int) -> None:
        if axis == "X":
            qml.RX(phi=angle, wires=wire)
        elif axis == "Y":
            qml.RY(phi=angle, wires=wire)
        elif axis == "Z":
            qml.RZ(phi=angle, wires=wire)
        else:
            # default safeguard
            qml.RY(phi=angle, wires=wire)

    # ------------------------ Triad row generation ------------------------ #
    def _row_vector(self, l: int, q: int, kind: str, d: int) -> Tuple[np.ndarray, float]:
        # Deterministic selection of center, shape, width, dilation
        kind_code = {"pre": 0, "A": 1, "B": 2, "post": 3}[kind]
        # center selection with uniform tiling
        stride = max(1, d // max(1, self.n_qubits))
        center = int(((7 * l + 3 * q + 11 * kind_code) * stride + 5 * l + q) % d)

        # width/dilation schedule biased to locality
        width = self._triad_widths[0] if ((l + 2 * q + kind_code) % 5 != 0) else self._triad_widths[1]
        dil_idx = (l + q + 2 * kind_code) % len(self._triad_dilations)
        dilation = self._triad_dilations[dil_idx]
        shape = self._triad_shapes[(l + 3 * q + 2 * kind_code) % len(self._triad_shapes)]

        base_row = self._triad_row(d=d, center=center, shape=shape, width=width, dilation=dilation)
        # apply low-coherence deterministic mask
        mask = self._mask(family=kind, index=(l * self.n_qubits + q), d=d)
        masked_row = base_row * mask

        # L2 normalize (mask preserves norm; normalize for numerical stability)
        nrm = float(np.linalg.norm(masked_row))
        if nrm > self._eps:
            masked_row = masked_row / nrm

        # Row-stage scaling: use calibrated value if present, else robust fallback
        s_row = self._row_scale.get((l, q, kind))
        if s_row is None:
            # heuristic bound for 95th percentile on |row^T x| with x in [0,1]
            coord_scale = self._coord_scale if self._coord_scale is not None else np.ones(d)
            denom = 0.5 * float(np.sum(np.abs(masked_row) * coord_scale))
            denom = max(denom, self._eps)
            s_row = self.theta_cap / denom
            self._row_scale[(l, q, kind)] = float(s_row)
        return masked_row.astype(float), float(s_row)

    def _triad_row(self, d: int, center: int, shape: str, width: int, dilation: int) -> np.ndarray:
        row = np.zeros(d, dtype=float)
        half = width // 2
        if shape == "D":
            if width == 3:
                weights = np.array([-1.0, 0.0, 1.0], dtype=float)
            else:
                weights = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float)
        elif shape == "L":
            if width == 3:
                weights = np.array([1.0, -2.0, 1.0], dtype=float)
            else:
                weights = np.array([1.0, -4.0, 6.0, -4.0, 1.0], dtype=float)
        else:  # "G"
            if width == 3:
                weights = np.array([1.0, 2.0, 1.0], dtype=float)
            else:
                weights = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=float)
        # place weights with dilation
        idx = 0
        for k in range(-half, half + 1):
            j = (center + k * dilation) % d
            row[j] += float(weights[idx])
            idx += 1
        # L2 normalize triad row to equalize magnitude across configs
        nrm = float(np.linalg.norm(row))
        if nrm > self._eps:
            row = row / nrm
        return row

    # ----------------------- Mask generation (RM2) ------------------------ #
    def _mask(self, family: str, index: int, d: int) -> np.ndarray:
        key = (family, d, index)
        if key in self._mask_cache:
            return self._mask_cache[key]
        mask = self._rm2_mask(d=d, index=index, family=family)
        self._mask_cache[key] = mask
        return mask

    def _rm2_mask(self, d: int, index: int, family: str) -> np.ndarray:
        # generate length L = 2^m >= d and evaluate a quadratic Boolean form f(v)
        m = int(np.ceil(np.log2(max(d, 8))))
        L = 1 << m
        bits = self._bit_table_cache.get(L)
        if bits is None:
            # bits table shape (L, m), little-endian bit order
            bits = np.zeros((L, m), dtype=np.uint8)
            for i in range(L):
                for j in range(m):
                    bits[i, j] = (i >> j) & 1
            self._bit_table_cache[L] = bits

        # family-specific parameters to diversify codewords deterministically
        fam_shift = {
            "pre": 0x9E3779B1,
            "post": 0x85EBCA77,
            "A": 0xC2B2AE3D,
            "B": 0x27D4EB2F,
        }.get(family, 0x165667B1)
        h = (index * 0x9E3779B97F4A7C15 + fam_shift) & ((1 << 64) - 1)
        # derive linear and quadratic coefficients from hash
        a = np.zeros(m, dtype=np.uint8)
        for j in range(m):
            a[j] = (h >> (j % 32)) & 1
        # upper-triangular quadratic coefficients b_ij
        b_pairs: List[Tuple[int, int]] = []
        for i in range(m):
            for j in range(i + 1, m):
                b_pairs.append((i, j))
        b = np.zeros(len(b_pairs), dtype=np.uint8)
        for t in range(len(b_pairs)):
            b[t] = (h >> ((t + m) % 32)) & 1
        c = np.uint8((h >> 61) & 1)

        # evaluate f(v) = c ^ (a·v) ^ sum_{i<j} b_ij v_i v_j over all v
        lin = (bits @ a) & 1
        quad = np.zeros(L, dtype=np.uint8)
        for idx_pair, (i, j) in enumerate(b_pairs):
            if b[idx_pair]:
                quad ^= (bits[:, i] & bits[:, j])
        f = (lin ^ quad) ^ c
        codeword = (1 - 2 * f).astype(np.int8)  # map {0,1} -> {+1,-1}

        # apply a family-dependent permutation P(i) = (a*i + b) mod L, with a coprime to L
        a_perm = (3 + (fam_shift & 7)) | 1  # odd ensures coprime to 2^m
        b_perm = index % L
        permuted = np.take(codeword, [(a_perm * i + b_perm) % L for i in range(L)], mode="wrap")

        # truncate to d
        mask = permuted[:d].astype(float)
        return mask

