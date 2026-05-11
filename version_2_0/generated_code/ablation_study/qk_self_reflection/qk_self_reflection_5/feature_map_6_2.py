import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, List, Optional
import math


class DCETriadRMFeatureMap(BaseFeatureMap):
    """DCE‑Triad‑RM: Dual Commutator Echo with Triad Uploads and Reed–Muller masking.

    Deterministic, linear, non-trainable feature map with triad/DCT uploads, RM masks,
    robust scaling, and dual disjoint commutator echo blocks. Works for any n_qubits.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of encoding layers. Defaults to 3.
        alpha (float, optional): pre-upload strength. Defaults to 0.8.
        beta (float, optional): post-upload strength. Defaults to 0.8.
        gamma_a (float, optional): center echo A strength. Defaults to 0.9.
        gamma_b (float, optional): center echo B strength. Defaults to 0.9.
        theta_cap (float, optional): angle cap for robust scaling. Defaults to 0.9 * np.pi.
        seed (int, optional): deterministic seed for scheduling. Defaults to 7.

    Example:
        fm = DCETriadRMFeatureMap(10)
        # fm.calibrate(X_cal)  # optional robust dataset calibration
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
        seed: int = 7,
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

        # deterministic steps and partition for echoes
        self._steps: List[int] = self._default_steps(self.n_qubits)
        self._steps_A: List[int] = [s for i, s in enumerate(self._steps) if i % 2 == 0]
        self._steps_B: List[int] = [s for i, s in enumerate(self._steps) if i % 2 == 1]
        if len(self._steps_A) == 0 and len(self._steps) > 0:
            self._steps_A = [self._steps[0]]
        if len(self._steps_B) == 0 and len(self._steps) > 1:
            self._steps_B = [self._steps[1]]

        # caches and calibration
        self._coord_scale: Optional[np.ndarray] = None  # shape (d,)
        self._row_scale: Dict[Tuple[int, int, str], float] = {}
        self._d_cached: Optional[int] = None
        self._mask_cache: Dict[Tuple[str, int, int], np.ndarray] = {}
        self._bit_table_cache: Dict[int, np.ndarray] = {}
        self._coprimes_cache: Dict[int, List[int]] = {}

        # fixed constants (not exposed as __init__ args)
        self._eps: float = 1e-9
        self._winsor_p: float = 0.92
        self._mad_kappa: float = 1.4826
        self._triad_shapes: Tuple[str, ...] = ("D", "L", "G", "C")  # include limited DCT as 'C'
        self._triad_widths: Tuple[int, ...] = (3, 5)
        self._triad_dilations: Tuple[int, ...] = (1, 2, 4)

    # ============================= Public API ============================= #
    def calibrate(self, X_cal: np.ndarray) -> None:
        """Compute robust dataset-calibrated coordinate and row scalings.

        Args:
            X_cal (np.ndarray): calibration set of shape (N, d).
        """
        if X_cal.ndim != 2:
            raise ValueError("X_cal must be 2D array (N, d)")
        N, d = X_cal.shape
        self._ensure_prepared(d)

        # robust coordinate scaling: combine winsorized percentile and median+MAD
        absX = np.abs(X_cal)
        perc = np.percentile(absX, q=100 * self._winsor_p, axis=0)
        med = np.median(absX, axis=0)
        mad = np.median(np.abs(absX - med[None, :]), axis=0)
        robust_mag = np.maximum(perc, med + self._mad_kappa * mad)
        robust_mag = np.maximum(robust_mag, self._eps)
        self._coord_scale = 1.0 / robust_mag

        Xs = X_cal * self._coord_scale[None, :]

        # per-row robust scaling for all rows used by the circuit
        kinds = ("pre", "A", "B", "post")
        for l in range(self.layers):
            for q in range(self.n_qubits):
                for kind in kinds:
                    row_vec, _ = self._row_vector(l=l, q=q, kind=kind, d=d)
                    proj = Xs @ row_vec
                    mag = self._robust_mag(np.abs(proj))
                    mag = max(mag, self._eps)
                    s_row = self.theta_cap / mag
                    self._row_scale[(l, q, kind)] = float(s_row)

    def feature_map(self, x: np.ndarray) -> None:
        """Build the DCE‑Triad‑RM feature map circuit for a single sample.

        Args:
            x (np.ndarray): input data shape is (d,), typically d=80.
        """
        if x.ndim != 1:
            raise ValueError("x must be 1D array (d,)")
        d = x.shape[0]
        self._ensure_prepared(d)

        # coordinate scaling (identity if not calibrated)
        if self._coord_scale is None or self._coord_scale.shape[0] != d:
            self._coord_scale = np.ones(d, dtype=float)
        xhat = x * self._coord_scale

        gray_axes = ("X", "Y", "Z", "Y")

        for l in range(self.layers):
            # Twirl T_l
            for q in range(self.n_qubits):
                if (q + l) % 2 == 0:
                    qml.Hadamard(wires=q)
                else:
                    qml.Hadamard(wires=q)
                    qml.adjoint(qml.S)(wires=q)

            # Pre-upload
            for q in range(self.n_qubits):
                row_vec, s_row = self._row_vector(l=l, q=q, kind="pre", d=d)
                theta = self.alpha * s_row * float(np.dot(row_vec, xhat))
                axis = gray_axes[(l + q) % 4]
                self._apply_rotation(axis=axis, angle=theta, wire=q)

            # Echo A
            perm = self._perm_for_layer(l=l)
            if len(self._steps_A) > 0:
                for s in self._steps_A:
                    self._apply_echo_block(perm=perm, step=s)
                for q in range(self.n_qubits):
                    row_vec, s_row = self._row_vector(l=l, q=q, kind="A", d=d)
                    theta = self.gamma_a * s_row * float(np.dot(row_vec, xhat))
                    axis = "X" if ((q + l) % 2 == 0) else "Y"
                    self._apply_rotation(axis=axis, angle=theta, wire=q)
                for s in self._steps_A:
                    self._apply_echo_block(perm=perm, step=s)

            # Echo B (disjoint steps)
            if len(self._steps_B) > 0:
                for s in self._steps_B:
                    self._apply_echo_block(perm=perm, step=s)
                for q in range(self.n_qubits):
                    row_vec, s_row = self._row_vector(l=l, q=q, kind="B", d=d)
                    theta = self.gamma_b * s_row * float(np.dot(row_vec, xhat))
                    axis = "Y" if ((q + l) % 2 == 0) else "X"
                    self._apply_rotation(axis=axis, angle=theta, wire=q)
                for s in self._steps_B:
                    self._apply_echo_block(perm=perm, step=s)

            # Post-upload
            for q in range(self.n_qubits):
                row_vec, s_row = self._row_vector(l=l, q=q, kind="post", d=d)
                theta = self.beta * s_row * float(np.dot(row_vec, xhat))
                axis = gray_axes[(l + q + 1) % 4]
                self._apply_rotation(axis=axis, angle=theta, wire=q)

            # Twirl inverse T_l^†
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
            # do not reset coord/row scales; allow reuse across datasets with same d

    @staticmethod
    def _default_steps(n: int) -> List[int]:
        if n <= 1:
            return []
        S = [1]
        if n % 2 == 0 and n // 2 < n:
            S.append(n // 2)
        if n // 3 > 0:
            S.append(max(1, n // 3))
        S = sorted(list({s for s in S if 0 < s < n}))
        return S

    def _perm_for_layer(self, l: int) -> List[int]:
        n = self.n_qubits
        if n <= 1:
            return list(range(n))
        coprimes = self._coprimes_cache.get(n)
        if coprimes is None:
            coprimes = [p for p in range(1, n) if math.gcd(p, n) == 1]
            if not coprimes:
                coprimes = [1]
            self._coprimes_cache[n] = coprimes
        p_l = coprimes[(l % len(coprimes))]
        o_l = l % n
        return [int((p_l * q + o_l) % n) for q in range(n)]

    def _apply_echo_block(self, perm: List[int], step: int) -> None:
        n = self.n_qubits
        if n <= 2 or step <= 0:
            return
        used: set = set()
        stride = 3 * step
        for k in range(0, n, max(1, stride)):
            a = perm[k % n]
            b = perm[(k + step) % n]
            c = perm[(k + 2 * step) % n]
            if len({a, b, c}) < 3:
                continue
            win = tuple(sorted((a, b, c)))
            if win in used:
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
            qml.RY(phi=angle, wires=wire)

    # ------------------------ Row generation ------------------------ #
    def _row_vector(self, l: int, q: int, kind: str, d: int) -> Tuple[np.ndarray, float]:
        kind_code = {"pre": 0, "A": 1, "B": 2, "post": 3}[kind]
        stride = max(1, d // max(1, self.n_qubits))
        center = int(((5 * l + 3 * q + 17 * kind_code) * stride + 7 * l + q) % d)

        shape = self._triad_shapes[(2 * l + 3 * q + kind_code) % len(self._triad_shapes)]
        width = self._triad_widths[0] if ((l + 2 * q + kind_code) % 5 != 0) else self._triad_widths[1]
        dilation = self._triad_dilations[(l + q + 2 * kind_code) % len(self._triad_dilations)]

        if shape == "C":
            base_row = self._dct_row(d=d, freq=1 + ((l + 2 * q + kind_code) % max(1, min(8, d - 1))), phase=((l + q + kind_code) % 2))
        else:
            base_row = self._triad_row(d=d, center=center, shape=shape, width=width, dilation=dilation)

        mask = self._mask(family=kind, index=(l * self.n_qubits + q), d=d)
        row = base_row * mask
        nrm = float(np.linalg.norm(row))
        if nrm > self._eps:
            row = row / nrm

        s_row = self._row_scale.get((l, q, kind))
        if s_row is None:
            coord_scale = self._coord_scale if self._coord_scale is not None else np.ones(d)
            denom = float(np.sum(np.abs(row) * coord_scale))
            denom = max(denom, self._eps)
            s_row = self.theta_cap / denom
            self._row_scale[(l, q, kind)] = float(s_row)
        return row.astype(float), float(s_row)

    def _triad_row(self, d: int, center: int, shape: str, width: int, dilation: int) -> np.ndarray:
        row = np.zeros(d, dtype=float)
        half = width // 2
        if shape == "D":
            weights = np.array([-1.0, 0.0, 1.0] if width == 3 else [-1.0, -0.5, 0.0, 0.5, 1.0], dtype=float)
        elif shape == "L":
            weights = np.array([1.0, -2.0, 1.0] if width == 3 else [1.0, -4.0, 6.0, -4.0, 1.0], dtype=float)
        else:  # "G"
            weights = np.array([1.0, 2.0, 1.0] if width == 3 else [1.0, 4.0, 6.0, 4.0, 1.0], dtype=float)
        idx = 0
        for k in range(-half, half + 1):
            j = (center + k * dilation) % d
            row[j] += float(weights[idx])
            idx += 1
        nrm = float(np.linalg.norm(row))
        if nrm > self._eps:
            row = row / nrm
        return row

    def _dct_row(self, d: int, freq: int, phase: int) -> np.ndarray:
        # Simple 1D DCT-like vector with optional phase flip
        i = np.arange(d, dtype=float)
        phi = 0.0 if phase == 0 else np.pi / 4.0
        vec = np.cos((np.pi * (i + 0.5) * freq) / d + phi)
        vec = vec - np.mean(vec)
        nrm = float(np.linalg.norm(vec))
        if nrm > self._eps:
            vec = vec / nrm
        return vec

    # ----------------------- RM(2,m) mask generation ---------------------- #
    def _mask(self, family: str, index: int, d: int) -> np.ndarray:
        key = (family, d, index)
        if key in self._mask_cache:
            return self._mask_cache[key]
        mask = self._rm2_mask(d=d, index=index, family=family)
        self._mask_cache[key] = mask
        return mask

    def _rm2_mask(self, d: int, index: int, family: str) -> np.ndarray:
        m = int(np.ceil(np.log2(max(d, 128))))
        L = 1 << m
        bits = self._bit_table_cache.get(L)
        if bits is None:
            bits = np.zeros((L, m), dtype=np.uint8)
            for i in range(L):
                for j in range(m):
                    bits[i, j] = (i >> j) & 1
            self._bit_table_cache[L] = bits

        fam_shift = {
            "pre": 0x9E3779B1,
            "post": 0x85EBCA77,
            "A": 0xC2B2AE3D,
            "B": 0x27D4EB2F,
        }.get(family, 0x165667B1)
        h = (index * 0x9E3779B97F4A7C15 + fam_shift + self.seed) & ((1 << 64) - 1)

        a = np.zeros(m, dtype=np.uint8)
        for j in range(m):
            a[j] = (h >> (j % 32)) & 1
        b_pairs: List[Tuple[int, int]] = []
        for i in range(m):
            for j in range(i + 1, m):
                b_pairs.append((i, j))
        b = np.zeros(len(b_pairs), dtype=np.uint8)
        for t in range(len(b_pairs)):
            b[t] = (h >> ((t + m) % 32)) & 1
        c = np.uint8((h >> 61) & 1)

        lin = (bits @ a) & 1
        quad = np.zeros(L, dtype=np.uint8)
        for idx_pair, (i, j) in enumerate(b_pairs):
            if b[idx_pair]:
                quad ^= (bits[:, i] & bits[:, j])
        f = (lin ^ quad) ^ c
        codeword = (1 - 2 * f).astype(np.int8)

        # length-preserving permutation to decorrelate truncations
        a_perm = (3 + (fam_shift & 7)) | 1  # odd, coprime to 2^m
        b_perm = index % L
        permuted = np.take(codeword, [(a_perm * i + b_perm) % L for i in range(L)], mode="wrap")

        mask = permuted[:d].astype(float)
        return mask

    # ----------------------- Robust statistics utils ---------------------- #
    def _robust_mag(self, vals: np.ndarray) -> float:
        # vals expected >= 0
        p = np.percentile(vals, q=100 * self._winsor_p)
        med = np.median(vals)
        mad = np.median(np.abs(vals - med))
        return float(max(p, med + self._mad_kappa * mad))

