import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple


class GraceDSFeatureMap(BaseFeatureMap):
    """GRACE-DS: Gray-code R-uploads with Commutator Echo and Dataset-Calibrated Scaling.

    This feature map implements:
      - Gray-code axis cycling for pre/post uploads (A_l, B_l)
      - Deterministic, balanced tiling of input coordinates across layers and qubits
      - Walsh-style (Rademacher) layer masks for sign diversity
      - Robust per-coordinate percentile calibration (non-trainable, linear-in-x at runtime)
      - CZ-based commutator echo with multi-step local windows
      - H-twirl symmetry around each layer boundary

    Notes:
      - No mid-circuit measurement; pure state preparation for kernel methods.
      - Angles are linear in the input x and bounded to avoid numeric extremes.

    Args:
        n_qubits: number of qubits (dynamic; works for any n)
        n_layers: circuit depth (number of GRACE-DS layers)
        input_dim: number of input features (default 80 for PCA-compressed MNIST)
        percentile: robust calibration percentile for |x_j| across a calibration set
        alpha: optional per-layer pre-upload coefficients (shape: (n_layers,))
        beta: optional per-layer post-upload coefficients (shape: (n_layers,))
        gamma: optional per-layer center-upload coefficients (shape: (n_layers,))
        calibration_data: optional array of shape (N, input_dim) used to set robust scaling
                          If None, a conservative default is used.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        input_dim: int = 80,
        percentile: float = 99.5,
        alpha: Optional[np.ndarray] = None,
        beta: Optional[np.ndarray] = None,
        gamma: Optional[np.ndarray] = None,
        calibration_data: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(n_layers)
        self.d: int = int(input_dim)
        self.percentile: float = float(percentile)

        # Gate-axis cycle for Gray code uploads: [X, Y, Z, Y]
        self._axes_cycle: Tuple[str, str, str, str] = ("X", "Y", "Z", "Y")

        # Angle caps per gate type (kept fixed; chosen for strong yet stable encodings)
        # These are multipliers used with per-layer coefficients and robust scaling.
        self.theta_scale_pre: float = 0.55 * np.pi
        self.theta_scale_cen: float = 0.85 * np.pi
        self.theta_scale_post: float = 0.55 * np.pi
        self._angle_clip: float = 0.95 * np.pi
        self._eps: float = 1e-6

        # Default per-layer coefficients if not provided
        if alpha is None:
            # emphasize later layers slightly
            alpha = np.linspace(0.85, 1.00, self.L)
        if beta is None:
            # start strong, slight dip mid, stabilize
            beta = np.array([1.00, 0.90, 0.95][: self.L]) if self.L >= 3 else np.ones(self.L)
        if gamma is None:
            # central upload slightly stronger
            gamma = np.full(self.L, 1.10)

        self.alpha = np.asarray(alpha, dtype=float).reshape(self.L)
        self.beta = np.asarray(beta, dtype=float).reshape(self.L)
        self.gamma = np.asarray(gamma, dtype=float).reshape(self.L)

        # Precompute robust per-feature scales s_j = 1 / max(M_rob_j, eps)
        self._s_row = self._compute_robust_scales(calibration_data)

        # Deterministic, balanced tiling assignments for pre/center/post uploads
        # Build per-layer co-prime offsets and per-type base offsets to diversify indices.
        self._q_offsets = self._layer_coprimes(count=self.L, modulus=self.d)
        base_offsets = {
            "pre": 0,
            "cen": self.d // 3,
            "post": (2 * self.d) // 3,
        }
        self._idx_pre, self._idx_cen, self._idx_post = self._build_assignments(
            base_offsets=base_offsets
        )

        # Precompute echo steps S = {1, floor(n/2), floor(n/3)} with de-duplication
        steps = [1, max(1, self.n_qubits // 2), max(1, self.n_qubits // 3)]
        self.echo_steps: List[int] = []
        for s in steps:
            if s not in self.echo_steps:
                self.echo_steps.append(s)

        # Number of bits used by Walsh (Rademacher) masks
        self._walsh_bits = max(1, int(np.ceil(np.log2(self.d))))

    # -------------------- helpers --------------------
    def _compute_robust_scales(self, calibration_data: Optional[np.ndarray]) -> np.ndarray:
        d = self.d
        if calibration_data is None:
            # Conservative default for [0,1]-normalized PCA features
            mrob = np.full(d, 0.98, dtype=float)
        else:
            X = np.asarray(calibration_data, dtype=float)
            # Pad/truncate to match d
            if X.ndim != 2:
                raise ValueError("calibration_data must be 2D (N, d)")
            if X.shape[1] < d:
                pad = np.zeros((X.shape[0], d - X.shape[1]), dtype=float)
                Xd = np.concatenate([X, pad], axis=1)
            elif X.shape[1] > d:
                Xd = X[:, :d]
            else:
                Xd = X
            mrob = np.percentile(np.abs(Xd), q=self.percentile, axis=0)
            mrob = np.clip(mrob, self._eps, None)
        return 1.0 / np.maximum(mrob, self._eps)

    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _layer_coprimes(self, count: int, modulus: int) -> List[int]:
        # choose small odd numbers co-prime with modulus
        coprimes: List[int] = []
        k = 1
        while len(coprimes) < count:
            if self._gcd(k, modulus) == 1:
                coprimes.append(k)
            k += 2  # odd increments provide diversity
        return coprimes

    def _build_assignments(self, base_offsets: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        L, n, d = self.L, self.n_qubits, self.d
        idx_pre = np.zeros((L, n), dtype=int)
        idx_cen = np.zeros((L, n), dtype=int)
        idx_post = np.zeros((L, n), dtype=int)
        for l in range(L):
            qoff = self._q_offsets[l]
            for q in range(n):
                slot = l * n + q
                # layer-dependent offset encourages coverage and diversity
                layer_bump = l
                idx_pre[l, q] = (slot * qoff + (base_offsets["pre"] + layer_bump)) % d
                idx_cen[l, q] = (slot * qoff + (base_offsets["cen"] + layer_bump)) % d
                idx_post[l, q] = (slot * qoff + (base_offsets["post"] + layer_bump)) % d
        return idx_pre, idx_cen, idx_post

    def _axis_gate(self, axis: str):
        if axis == "X":
            return qml.RX
        if axis == "Y":
            return qml.RY
        if axis == "Z":
            return qml.RZ
        raise ValueError(f"Unknown axis {axis}")

    def _gray_axes(self, l: int, q: int) -> Tuple[str, str]:
        # A_l(q)=G[(l+q)%4], B_l(q)=G[(l+q+1)%4]
        G = self._axes_cycle
        a = G[(l + q) % 4]
        b = G[(l + q + 1) % 4]
        return a, b

    def _walsh_mask_sign(self, layer: int, j: int) -> float:
        # Rademacher-based mask: sign determined by bit (layer % _walsh_bits) of index j
        bit = layer % self._walsh_bits
        return 1.0 if ((j >> bit) & 1) == 0 else -1.0

    def _unique_pairs(self, step: int) -> List[Tuple[int, int]]:
        # Build unique undirected pairs (i, (i+step)%n)
        n = self.n_qubits
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + step) % n
            a, b = (i, j) if i < j else (j, i)
            if a == b:
                continue
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _apply_twirl(self, layer: int) -> None:
        # H-twirl on even layers; identity otherwise. H is self-adjoint, so T_l == T_l^† here.
        if layer % 2 == 0:
            for w in range(self.n_qubits):
                qml.H(wires=w)

    # -------------------- feature map circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the GRACE-DS feature map.

        Args:
            x: input data of shape (input_dim,), values expected in [0,1].
        """
        # Ensure correct length (pad/truncate deterministically)
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.d:
            x = np.concatenate([x, np.zeros(self.d - x.size, dtype=float)])
        elif x.size > self.d:
            x = x[: self.d]

        # Precompute for speed
        s_row = self._s_row
        L = self.L
        n = self.n_qubits

        for l in range(L):
            # Twirl T_l
            self._apply_twirl(layer=l)

            # Pre uploads
            pre_coef = float(self.alpha[l] * self.theta_scale_pre)
            for q in range(n):
                j = int(self._idx_pre[l, q])
                sign = self._walsh_mask_sign(layer=l, j=j)
                ang = pre_coef * s_row[j] * (sign * float(x[j]))
                ang = float(np.clip(ang, -self._angle_clip, self._angle_clip))
                a_axis, _ = self._gray_axes(l=l, q=q)
                gate = self._axis_gate(a_axis)
                gate(phi=ang, wires=q)

            # Commutator-echo with multi-step local windows
            cen_coef = float(self.gamma[l] * self.theta_scale_cen)
            for step in self.echo_steps:
                # E_loc(step)
                for (i, j) in self._unique_pairs(step=step):
                    qml.CZ(wires=[i, j])
                # Center rotations
                for q in range(n):
                    jidx = int(self._idx_cen[l, q])
                    sign = self._walsh_mask_sign(layer=l, j=jidx)
                    ang = cen_coef * s_row[jidx] * (sign * float(x[jidx]))
                    ang = float(np.clip(ang, -self._angle_clip, self._angle_clip))
                    axis = "X" if ((q + l) % 2 == 0) else "Y"
                    gate = self._axis_gate(axis)
                    gate(phi=ang, wires=q)
                # Echo E_loc(step)
                for (i, j) in self._unique_pairs(step=step):
                    qml.CZ(wires=[i, j])

            # Post uploads
            post_coef = float(self.beta[l] * self.theta_scale_post)
            for q in range(n):
                j = int(self._idx_post[l, q])
                sign = self._walsh_mask_sign(layer=l, j=j)
                ang = post_coef * s_row[j] * (sign * float(x[j]))
                ang = float(np.clip(ang, -self._angle_clip, self._angle_clip))
                _, b_axis = self._gray_axes(l=l, q=q)
                gate = self._axis_gate(b_axis)
                gate(phi=ang, wires=q)

            # Twirl T_l^† (same as T_l here since H=H^†)
            self._apply_twirl(layer=l)
