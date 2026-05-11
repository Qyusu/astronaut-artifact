import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Tuple, Optional
import pennylane as qml


class DuETShiftCNOT99FeatureMap(BaseFeatureMap):
    """DuET-Shift-CNOT99 (Refined) feature map.

    Dual-echo, shift-aligned CZ/CNOT shells with strictly linear uploads.
    Angles are linear functionals of the input: theta(x) = a_t^T x~, with
    x~ = (x - input_center) * input_scale (fixed linear pre-processing).

    The circuit scales to any number of qubits and uses deterministic, masked
    stride-aligned finite-difference rows, with Gray-axis scheduling and
    alternating echo order per layer (A→B on odd layers, B→A on even layers).

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers. Defaults to 3.
        s_cz (Tuple[int, ...], optional): CZ echo strides. Defaults to (1, 2).
        s_cn (Tuple[int, ...], optional): CNOT echo strides. Defaults to (1,).
        dilations (Tuple[int, ...], optional): triad dilations. Defaults to (1, 2, 4).
        theta_cap (float, optional): global absolute cap for per-slot angles. Defaults to 0.95*np.pi.
        input_center (float, optional): linear centering constant for inputs. Defaults to 0.5.
        input_scale (float, optional): linear scaling constant for inputs. Defaults to 2.0.
        feat_stride (int, optional): co-prime-like stride used in feature index scheduling. Defaults to 7.
        offset_stride (int, optional): additive offset step in feature scheduling. Defaults to 11.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 3,
        s_cz: Tuple[int, ...] = (1, 2),
        s_cn: Tuple[int, ...] = (1,),
        dilations: Tuple[int, ...] = (1, 2, 4),
        theta_cap: float = 0.95 * np.pi,
        input_center: float = 0.5,
        input_scale: float = 2.0,
        feat_stride: int = 7,
        offset_stride: int = 11,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(L)
        self.s_cz: Tuple[int, ...] = tuple(s_cz)
        self.s_cn: Tuple[int, ...] = tuple(s_cn)
        self.dilations: Tuple[int, ...] = tuple(dilations)
        self.theta_cap: float = float(theta_cap)
        self.input_center: float = float(input_center)
        self.input_scale: float = float(input_scale)
        self.feat_stride: int = int(feat_stride)
        self.offset_stride: int = int(offset_stride)

        # Fixed amplitude budget per stage (fractions of theta_cap used for L1 scaling)
        self.pre_frac: float = 0.27
        self.cenA_frac: float = 0.23
        self.cenB_frac: float = 0.23
        self.post_frac: float = 0.27

        # Mask bank size and storage (Sylvester-Hadamard-derived ±1 masks)
        self.num_masks: int = 4
        self._mask_bank: Optional[np.ndarray] = None  # shape (num_masks, D)

        # Low-frequency post-bank coverage: roughly 10% of wires
        self.post_lowfreq_ratio: float = 0.10
        self.post_block_min: int = 6
        self.post_block_max: int = 12

        # Numerics
        self._eps_norm: float = 1e-9

    # --------------------------- utilities ---------------------------
    @staticmethod
    def _gray(i: int) -> int:
        return i ^ (i >> 1)

    @staticmethod
    def _pow2_ceil(m: int) -> int:
        p = 1
        while p < m:
            p <<= 1
        return p

    def _ensure_masks(self, D: int) -> None:
        if (self._mask_bank is not None) and (self._mask_bank.shape[1] == D):
            return
        Hn = self._pow2_ceil(D)
        H = np.array([[1.0]])
        while H.shape[0] < Hn:
            H = np.block([[H, H], [H, -H]])
        masks = []
        for r in range(self.num_masks):
            row = H[r, :D]
            masks.append(np.sign(row))
        self._mask_bank = np.stack(masks, axis=0).astype(float)

    def _axis_from_gray(self, k: int) -> str:
        # Gray axes G = [X, Y, Z, Y]
        idx = k % 4
        return ("RX", "RY", "RZ", "RY")[idx]

    def _apply_axis(self, axis: str, angle: float, wire: int) -> None:
        if axis == "RX":
            qml.RX(phi=angle, wires=wire)
        elif axis == "RY":
            qml.RY(phi=angle, wires=wire)
        else:
            qml.RZ(phi=angle, wires=wire)

    # --------------------------- row constructors (all linear) ---------------------------
    def _row_triad(self, D: int, offset: int, step: int, shape: str, width: int) -> np.ndarray:
        r = np.zeros(D, dtype=float)
        if shape == "diff":
            if width == 3:
                # [-1, 0, +1] on {o, o+s, o+2s}
                idxs = [(offset + 0 * step) % D, (offset + 1 * step) % D, (offset + 2 * step) % D]
                coeffs = [-1.0, 0.0, 1.0]
            else:  # width 5: linear slope across five points [-1, -0.5, 0, 0.5, 1]
                base = offset - 2 * step
                idxs = [
                    (base + k * step) % D for k in range(5)
                ]
                coeffs = [-1.0, -0.5, 0.0, 0.5, 1.0]
        else:  # shape == "curv"
            if width == 3:
                # curvature [-1, 2, -1] on {o, o+s, o+2s}
                idxs = [(offset + k * step) % D for k in range(3)]
                coeffs = [-1.0, 2.0, -1.0]
            else:  # width 5 curvature: [-1, 4, -6, 4, -1]
                base = offset - 2 * step
                idxs = [
                    (base + k * step) % D for k in range(5)
                ]
                coeffs = [-1.0, 4.0, -6.0, 4.0, 1.0 * -1.0]
        for c, j in zip(coeffs, idxs):
            r[j] += c
        # mean-center and L2-normalize
        r = r - np.mean(r)
        nrm = np.linalg.norm(r)
        if nrm < self._eps_norm:
            return r
        return r / nrm

    def _row_blocksum(self, D: int, start: int, size: int) -> np.ndarray:
        size = max(1, min(size, D))
        r = np.zeros(D, dtype=float)
        for k in range(size):
            r[(start + k) % D] += 1.0 / float(size)
        r = r - np.mean(r)
        nrm = np.linalg.norm(r)
        if nrm < self._eps_norm:
            return r
        return r / nrm

    def _masked_row(self, r: np.ndarray, mask_id: int, roll: int) -> np.ndarray:
        assert self._mask_bank is not None
        m = np.roll(self._mask_bank[mask_id % self.num_masks], shift=roll, axis=0)
        r2 = r * m
        nrm = np.linalg.norm(r2)
        if nrm < self._eps_norm:
            return r2
        return r2 / nrm

    def _angle_linear(self, r: np.ndarray, x_tilde: np.ndarray, cap_frac: float) -> float:
        # scale by L1 norm bound so |theta| <= cap when |x~|_inf <= 1
        L1 = np.sum(np.abs(r))
        scale = (self.theta_cap * cap_frac) / max(L1, self._eps_norm)
        return float(scale * np.dot(r, x_tilde))

    # --------------------------- entangler shells ---------------------------
    def _cz_shell(self, stride: int) -> None:
        n = self.n_qubits
        for q in range(n):
            a = q
            b = (q + stride) % n
            if a != b:
                qml.CZ(wires=[a, b])

    def _cz_shell_second_rung(self, stride: int) -> None:
        n = self.n_qubits
        for q in range(n):
            a = (q + stride) % n
            b = (q + 2 * stride) % n
            if a != b:
                qml.CZ(wires=[a, b])

    def _cnot_shift_shell(self, stride: int) -> None:
        # First rung with +1 site shift
        n = self.n_qubits
        for q in range(n):
            c = (q + 1) % n
            t = (c + stride) % n
            if c != t:
                qml.CNOT(wires=[c, t])

    def _cnot_shift_shell_second_rung(self, stride: int) -> None:
        n = self.n_qubits
        for q in range(n):
            c = (q + 1 + stride) % n
            t = (c + stride) % n
            if c != t:
                qml.CNOT(wires=[c, t])

    # --------------------------- main feature-map circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the DuET-Shift-CNOT99 feature map circuit.
        The input data is a sample decomposed into 80 PCA features and scaled to [0, 1].

        Args:
            x (np.ndarray): input data shape is (D,).
        """
        D = int(x.shape[0])
        self._ensure_masks(D=D)
        # Fixed linear pre-processing
        x_tilde = (x - self.input_center) * self.input_scale

        for l in range(self.L):
            # Clifford bracket start (deterministic Hadamards on checkerboard)
            for q in range(self.n_qubits):
                if ((q + l) % 2) == 0:
                    qml.Hadamard(wires=q)

            # -------------------- Pre uploads (single per wire, Gray axes) --------------------
            for q in range(self.n_qubits):
                # feature scheduling
                base = (self._gray(q) * self.feat_stride + (l + 1) * self.offset_stride) % D
                step = self.dilations[(l + q) % len(self.dilations)]
                # triad selection: alternate diff/curv and width 3/5
                shape = "diff" if ((l + q) % 2 == 0) else "curv"
                width = 3 if ((l + 2 * q) % 3 != 0) else 5
                r = self._row_triad(D=D, offset=base, step=step, shape=shape, width=width)
                # stage-specific mask
                mask_id = (2 * l + q) % self.num_masks
                r = self._masked_row(r=r, mask_id=mask_id, roll=(l + q) % D)
                th = self._angle_linear(r=r, x_tilde=x_tilde, cap_frac=self.pre_frac)
                axis = self._axis_from_gray(l + q)
                self._apply_axis(axis=axis, angle=th, wire=q)

            # -------------------- Center echoes --------------------
            # Alternating echo order: odd layers A→B, even layers B→A
            do_A_first = ((l % 2) == 1)

            if not do_A_first:
                # Echo-B (CNOT ladders with +1 shift) first
                for s in self.s_cn:
                    self._cnot_shift_shell(stride=s)
                    for q in range(self.n_qubits):
                        base = (self._gray(q) * self.feat_stride + (l + 1) * self.offset_stride + s) % D
                        step = self.dilations[(l + q + s) % len(self.dilations)]
                        shape = "curv" if ((l + q) % 2 == 0) else "diff"
                        width = 5 if ((l + q + s) % 3 == 0) else 3
                        r = self._row_triad(D=D, offset=base, step=step, shape=shape, width=width)
                        r = self._masked_row(r=r, mask_id=(3 * l + q + s) % self.num_masks, roll=(l + 2 * q + s) % D)
                        th = self._angle_linear(r=r, x_tilde=x_tilde, cap_frac=self.cenB_frac)
                        # checkerboard axes swapped vs A
                        axis = "RY" if ((q + l) % 2 == 0) else "RX"
                        self._apply_axis(axis=axis, angle=th, wire=q)
                    self._cnot_shift_shell_second_rung(stride=s)

            # Echo-A (CZ shells)
            for s in self.s_cz:
                self._cz_shell(stride=s)
                for q in range(self.n_qubits):
                    base = (self._gray(q) * self.feat_stride + (l + 1) * self.offset_stride + 2 * s) % D
                    step = self.dilations[(l + q + 2 * s) % len(self.dilations)]
                    shape = "curv" if ((l + q) % 2 == 1) else "diff"
                    width = 3 if ((l + q + 2 * s) % 3 != 0) else 5
                    r = self._row_triad(D=D, offset=base, step=step, shape=shape, width=width)
                    r = self._masked_row(r=r, mask_id=(l + q + 2 * s) % self.num_masks, roll=(l + 3 * q + s) % D)
                    th = self._angle_linear(r=r, x_tilde=x_tilde, cap_frac=self.cenA_frac)
                    axis = "RX" if ((q + l) % 2 == 0) else "RY"
                    self._apply_axis(axis=axis, angle=th, wire=q)
                self._cz_shell_second_rung(stride=s)

            if do_A_first:
                # Echo-B after A on odd layers
                for s in self.s_cn:
                    self._cnot_shift_shell(stride=s)
                    for q in range(self.n_qubits):
                        base = (self._gray(q) * self.feat_stride + (l + 1) * self.offset_stride + s) % D
                        step = self.dilations[(l + q + s) % len(self.dilations)]
                        shape = "curv" if ((l + q) % 2 == 0) else "diff"
                        width = 5 if ((l + q + s) % 3 == 0) else 3
                        r = self._row_triad(D=D, offset=base, step=step, shape=shape, width=width)
                        r = self._masked_row(r=r, mask_id=(3 * l + q + s) % self.num_masks, roll=(l + 2 * q + s) % D)
                        th = self._angle_linear(r=r, x_tilde=x_tilde, cap_frac=self.cenB_frac)
                        axis = "RY" if ((q + l) % 2 == 0) else "RX"
                        self._apply_axis(axis=axis, angle=th, wire=q)
                    self._cnot_shift_shell_second_rung(stride=s)

            # -------------------- Post uploads --------------------
            # Low-frequency post bank applied to ~10% wires deterministically
            use_lowfreq_every = max(1, int(round(1.0 / max(1e-9, self.post_lowfreq_ratio))))
            for q in range(self.n_qubits):
                base = (self._gray(q) * self.feat_stride + (l + 1) * self.offset_stride + 3) % D
                if (q % use_lowfreq_every) == 0:
                    # block-sum row (low-frequency, sparse)
                    blk = self.post_block_min + ((l + q) % (max(1, self.post_block_max - self.post_block_min + 1)))
                    r = self._row_blocksum(D=D, start=base, size=blk)
                else:
                    # fallback triad row
                    step = self.dilations[(l + 2 * q) % len(self.dilations)]
                    shape = "diff" if ((l + q) % 2 == 0) else "curv"
                    width = 3 if ((l + 2 * q) % 3 != 0) else 5
                    r = self._row_triad(D=D, offset=base, step=step, shape=shape, width=width)
                r = self._masked_row(r=r, mask_id=(l + 3 * q) % self.num_masks, roll=(2 * l + q) % D)
                th = self._angle_linear(r=r, x_tilde=x_tilde, cap_frac=self.post_frac)
                axis = self._axis_from_gray(l + q + 1)
                self._apply_axis(axis=axis, angle=th, wire=q)

            # Clifford bracket end
            for q in range(self.n_qubits):
                if ((q + l) % 2) == 0:
                    qml.Hadamard(wires=q)
