import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class MiXEchoPDStride99FeatureMap(BaseFeatureMap):
    """MiXEcho‑PD‑Stride99 feature map.

    A depth-efficient, mixed CZ/CNOT dual-echo embedding that linearly encodes x via
    stride-aligned finite-difference triads with deterministic RM/Hadamard masks.

    The map is strictly linear in the input: theta(x) = A x~, implemented implicitly by
    constructing per-upload rows a_t and taking inner products a_t^T x~ on-the-fly.

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers. Defaults to 2.
        s_cz (Tuple[int, ...], optional): strides for CZ echo shells. Defaults to (1, 2).
        s_cn (Tuple[int, ...], optional): strides for CNOT echo shells. Defaults to (1,).
        dilations (Tuple[int, ...], optional): finite-difference dilations. Defaults to (1, 2, 4).
        alpha_split (Tuple[float, float], optional): pre/post micro-upload amplitude split. Defaults to (2/3, 1/3).
        stride_mod (int, optional): stride used to place offsets (coprime to D recommended). Defaults to 9.
        theta_cap (float, optional): per-slot angle cap. Defaults to 0.95*np.pi.
        input_center (float, optional): linear centering constant for inputs. Defaults to 0.5.
        input_scale (float, optional): linear scaling constant for inputs. Defaults to 2.0.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 2,
        s_cz: Tuple[int, ...] = (1, 2),
        s_cn: Tuple[int, ...] = (1,),
        dilations: Tuple[int, ...] = (1, 2, 4),
        alpha_split: Tuple[float, float] = (2 / 3, 1 / 3),
        stride_mod: int = 9,
        theta_cap: float = 0.95 * np.pi,
        input_center: float = 0.5,
        input_scale: float = 2.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.s_cz: Tuple[int, ...] = tuple(s_cz)
        self.s_cn: Tuple[int, ...] = tuple(s_cn)
        self.dilations: Tuple[int, ...] = tuple(dilations)
        self.alpha_split: Tuple[float, float] = tuple(alpha_split)
        self.stride_mod: int = int(stride_mod)
        self.theta_cap: float = float(theta_cap)
        self.input_center: float = float(input_center)
        self.input_scale: float = float(input_scale)

        # per-stage cap fractions (deterministic, non-trainable)
        self.pre_major_frac: float = 0.22
        self.pre_minor_frac: float = 0.11
        self.centerA_frac: float = 0.18
        self.centerB_frac: float = 0.18
        self.post_major_frac: float = 0.22
        self.post_minor_frac: float = 0.11

        # number of RM/Hadamard masks used (fixed small set)
        self.num_masks: int = 3
        self._mask_bank: Optional[np.ndarray] = None  # shape: (num_masks, D)

        # epsilon constants
        self._eps_norm: float = 1e-9

    # --------------------------- helpers: linear map rows ---------------------------
    @staticmethod
    def _gray(i: int) -> int:
        return i ^ (i >> 1)

    @staticmethod
    def _power_of_two_at_least(m: int) -> int:
        p = 1
        while p < m:
            p <<= 1
        return p

    def _ensure_masks(self, D: int) -> None:
        if (self._mask_bank is not None) and (self._mask_bank.shape[1] == D):
            return
        Hn = self._power_of_two_at_least(D)
        # Sylvester Hadamard construction
        H = np.array([[1.0]])
        while H.shape[0] < Hn:
            H = np.block([[H, H], [H, -H]])
        # take the first num_masks rows and first D columns, normalize to +/-1
        masks = []
        for r in range(self.num_masks):
            row = H[r, :D]
            masks.append(np.sign(row))
        self._mask_bank = np.stack(masks, axis=0).astype(float)

    def _triad_row(self, D: int, offset: int, dilation: int, width: int) -> np.ndarray:
        r = np.zeros(D, dtype=float)
        if width == 3:
            coeffs = [1.0, -2.0, 1.0]
            idxs = [(offset + k * dilation) % D for k in range(3)]
        else:  # width == 5
            coeffs = [-1.0, 4.0, -6.0, 4.0, -1.0]
            base = offset - 2 * dilation
            idxs = [(base + k * dilation) % D for k in range(5)]
        for c, j in zip(coeffs, idxs):
            r[j] += c
        # mean-center (triads sum to 0 already) and L2-normalize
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

    def _slot_cap(self, stage: str, part: Optional[str]) -> float:
        if stage == "pre":
            frac = self.pre_major_frac if part == "major" else self.pre_minor_frac
        elif stage == "centerA":
            frac = self.centerA_frac
        elif stage == "centerB":
            frac = self.centerB_frac
        elif stage == "post":
            frac = self.post_major_frac if part == "major" else self.post_minor_frac
        else:
            frac = 0.18
        return self.theta_cap * frac

    def _slot_angle(
        self,
        x_tilde: np.ndarray,
        stage: str,
        l: int,
        q: int,
        part: Optional[str] = None,
        stride: Optional[int] = None,
        D: Optional[int] = None,
    ) -> float:
        D = int(D if D is not None else x_tilde.shape[0])
        # deterministic offset using Gray code and stride_mod
        base = (self._gray(q) + (l + 1) * self.stride_mod) % D
        if stride is not None:
            base = (base + stride) % D
        # choose width/dilation and mask
        if stage in ("pre", "post"):
            width = 3 if part == "major" else 5
        else:
            # alternate widths for center stages to diversify
            width = 3 if (stage == "centerA") else 5
        dil = self.dilations[(l + q + (0 if stride is None else stride)) % len(self.dilations)]
        mask_id = (l + 2 * q + (0 if stride is None else stride)) % self.num_masks
        roll = (l + q) % D
        r = self._triad_row(D=D, offset=base, dilation=dil, width=width)
        r = self._masked_row(r=r, mask_id=mask_id, roll=roll)
        # cap via L1 bound (|x~|_inf <= 1 under default scaling)
        L1 = np.sum(np.abs(r))
        cap = self._slot_cap(stage=stage, part=part)
        scale = cap / max(L1, self._eps_norm)
        return float(scale * np.dot(r, x_tilde))

    # --------------------------- helpers: circuit structure ---------------------------
    def _cz_layer(self, stride: int) -> None:
        n = self.n_qubits
        for q in range(n):
            t = (q + stride) % n
            if q < t:
                qml.CZ(wires=[q, t])

    def _cnot_layer(self, stride: int) -> None:
        n = self.n_qubits
        for q in range(n):
            t = (q + stride) % n
            qml.CNOT(wires=[q, t])

    def _apply_axis(self, axis: str, angle: float, wire: int) -> None:
        if axis == "RX":
            qml.RX(phi=angle, wires=wire)
        elif axis == "RY":
            qml.RY(phi=angle, wires=wire)
        else:
            qml.RZ(phi=angle, wires=wire)

    # --------------------------- main feature-map circuit ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MiXEcho‑PD‑Stride99 feature map.
        The input data is a sample of MNIST image data decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data, shape (D,), entries in [0, 1].
        """
        # Prepare linear pre-processing x~ = S x with fixed S (center and scale)
        D = int(x.shape[0])
        self._ensure_masks(D=D)
        x_tilde = (x - self.input_center) * self.input_scale

        # Layered structure
        for l in range(self.L):
            # Optional lightweight Clifford twirl bracket (deterministic, depth-2 per layer)
            for q in range(self.n_qubits):
                if (q + l) % 2 == 0:
                    qml.Hadamard(wires=q)

            # Pre micro-uploads (phase-dithered via axis choice and Gray offsets)
            for q in range(self.n_qubits):
                th_major = self._slot_angle(x_tilde, stage="pre", l=l, q=q, part="major", D=D)
                th_minor = self._slot_angle(x_tilde, stage="pre", l=l, q=q, part="minor", D=D)
                # deterministic split over axes
                self._apply_axis(axis="RY", angle=th_major, wire=q)
                self._apply_axis(axis="RZ", angle=th_minor, wire=q)

            # Center echo shell A: CZ
            for s in self.s_cz:
                self._cz_layer(stride=s)
                for q in range(self.n_qubits):
                    # alternate axes per wire/stride for diversity
                    axis = "RX" if ((l + q + s) % 2 == 0) else "RY"
                    th = self._slot_angle(x_tilde, stage="centerA", l=l, q=q, stride=s, D=D)
                    self._apply_axis(axis=axis, angle=th, wire=q)
                self._cz_layer(stride=s)

            # Center echo shell B: CNOT (directional)
            for s in self.s_cn:
                self._cnot_layer(stride=s)
                for q in range(self.n_qubits):
                    axis = "RZ" if ((l + q + s) % 2 == 0) else "RX"
                    th = self._slot_angle(x_tilde, stage="centerB", l=l, q=q, stride=s, D=D)
                    self._apply_axis(axis=axis, angle=th, wire=q)
                self._cnot_layer(stride=s)

            # Post micro-uploads
            for q in range(self.n_qubits):
                th_major = self._slot_angle(x_tilde, stage="post", l=l, q=q, part="major", D=D)
                th_minor = self._slot_angle(x_tilde, stage="post", l=l, q=q, part="minor", D=D)
                # swap axis order vs pre for deterministic phase dither
                self._apply_axis(axis="RZ", angle=th_major, wire=q)
                self._apply_axis(axis="RY", angle=th_minor, wire=q)

            # Close the Clifford bracket
            for q in range(self.n_qubits):
                if (q + l) % 2 == 0:
                    qml.Hadamard(wires=q)
