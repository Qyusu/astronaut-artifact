import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Iterable, List, Optional, Tuple


class IDAXGRIMGOv2FeatureMap(BaseFeatureMap):
    """iDAX-GRIM-GO v2 Feature Map (Coherence-Hardened Row Bank).

    This feature map implements a fixed, non-trainable linear encoding using an augmented
    row bank (circulant contrast rows + DCT + coordinate anchors) and deterministic
    entanglement. Angles are linear in x and scaled via a safe calibration rule.

    Args:
        n_qubits (int): number of qubits.
        depth (int, optional): number of encoding layers. Defaults to 3.
        tau_target (float, optional): target std of angles in radians after scaling. Defaults to 0.7.
        theta_min (float, optional): minimum global scale for channels. Defaults to 0.2*np.pi.
        theta_max (float, optional): maximum global scale for channels. Defaults to 0.9*np.pi.
        include_local_ent (bool, optional): include nearest-neighbor ring entanglement per layer. Defaults to True.
        include_chordal_ent (bool, optional): include dilated chordal entanglement per layer. Defaults to True.
        autocalibrate_on_first_sample (bool, optional): if True, uses the first seen sample x to
            compute per-channel theta constants once. Defaults to True.

    Notes:
        - Works with any number of qubits dynamically.
        - Expects x to be 80-D PCA-compressed, each value in [0,1], but supports any d.
        - All rotation angles are linear in x: angle = m_l * theta_c * (a · x).
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        tau_target: float = 0.7,
        theta_min: float = 0.2 * np.pi,
        theta_max: float = 0.9 * np.pi,
        include_local_ent: bool = True,
        include_chordal_ent: bool = True,
        autocalibrate_on_first_sample: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.tau_target: float = float(tau_target)
        self.theta_min: float = float(theta_min)
        self.theta_max: float = float(theta_max)
        self.include_local_ent: bool = bool(include_local_ent)
        self.include_chordal_ent: bool = bool(include_chordal_ent)
        self.autocalibrate_on_first_sample: bool = bool(autocalibrate_on_first_sample)

        # channels used for single-qubit encoding per wire, per layer (fixed)
        # We use three non-commuting axes for expressivity.
        self._channels: Tuple[str, ...] = ("RX", "RY", "RZ")

        # Internal buffers (built lazily on first call with x)
        self._A_rows: Optional[np.ndarray] = None  # shape (R, d)
        self._d_features: Optional[int] = None
        self._theta_per_channel: Optional[np.ndarray] = None  # shape (n_channels,)
        self._theta_calibrated: bool = False

        # Row index mapping parameters (deterministic, coprime-ish strides)
        self._phi_per_channel: Tuple[int, ...] = (7, 11, 13)
        self._psi_stride: int = 5
        self._kappa_per_channel: Tuple[int, ...] = (0, 1, 2)

    # ----------------------------- helper builders -----------------------------
    @staticmethod
    def _l1_normalize(row: np.ndarray, eps: float = 1e-12) -> np.ndarray:
        s = np.sum(np.abs(row))
        if s < eps:
            return row.copy()
        return row / s

    @staticmethod
    def _place_kernel_as_row(d: int, offsets: Iterable[int], weights: Iterable[float], shift: int) -> np.ndarray:
        """Create a length-d row with weights placed at (shift + offset) mod d."""
        r = np.zeros(d, dtype=float)
        for off, w in zip(offsets, weights):
            idx = (shift + off) % d
            r[idx] += w
        return r

    @staticmethod
    def _dct_type_ii_rows(d: int) -> np.ndarray:
        """Return full DCT-II basis rows (k=0..d-1), each then L1-normalized.
        Row k has entries cos(pi/d * (j + 0.5) * k), j=0..d-1.
        """
        j = np.arange(d, dtype=float)
        rows = []
        for k in range(d):
            r = np.cos(np.pi / d * (j + 0.5) * k)
            r = IDAXGRIMGOv2FeatureMap._l1_normalize(r)
            rows.append(r)
        return np.stack(rows, axis=0)

    @staticmethod
    def _coordinate_anchor_rows(d: int, max_rows: int = 8) -> np.ndarray:
        if d <= 0:
            return np.zeros((0, 0))
        idxs = np.linspace(0, d - 1, num=min(max_rows, d), dtype=int)
        rows = []
        for i in idxs:
            r = np.zeros(d, dtype=float)
            r[i] = 1.0
            r = IDAXGRIMGOv2FeatureMap._l1_normalize(r)
            rows.append(r)
        return np.stack(rows, axis=0) if rows else np.zeros((0, d))

    def _build_circulant_bank(self, d: int) -> np.ndarray:
        """Build initial circulant bank A_circ from contrast-like kernels at scales.
        Families:
          - D_s: first derivative (two-point) at spacing s: [+1, -1]
          - L_s: second derivative at spacing s: [1, -2, 1]
          - G_s: odd-symmetric gradient-like [-1, 0, +1]
        Each kernel is shifted across all positions (circular).
        """
        scales = [1, 2, 4]
        rows: List[np.ndarray] = []

        # Amplitude (DC) row included once
        dc = np.ones(d, dtype=float)
        rows.append(self._l1_normalize(dc))

        for s in scales:
            # D_s kernel
            offsets_D = [0, s % d]
            weights_D = [1.0, -1.0]
            # L_s kernel
            offsets_L = [0, s % d, (2 * s) % d]
            weights_L = [1.0, -2.0, 1.0]
            # G_s kernel (odd-symmetric)
            offsets_G = [0, s % d, (2 * s) % d]
            weights_G = [-1.0, 0.0, 1.0]

            for shift in range(d):
                rD = self._place_kernel_as_row(d, offsets_D, weights_D, shift)
                rows.append(self._l1_normalize(rD))
                rL = self._place_kernel_as_row(d, offsets_L, weights_L, shift)
                rows.append(self._l1_normalize(rL))
                rG = self._place_kernel_as_row(d, offsets_G, weights_G, shift)
                rows.append(self._l1_normalize(rG))

        return np.stack(rows, axis=0)

    def _augment_with_anchors(self, A_circ: np.ndarray) -> np.ndarray:
        """Augment circulant bank deterministically using DCT rows and coordinate anchors
        until (near) full column rank in R^d is achieved.
        """
        d = A_circ.shape[1]
        # Compute numerical rank via eigenvalues of C = A^T A
        C = A_circ.T @ A_circ
        w = np.linalg.eigvalsh(C)
        lam_max = float(np.max(w)) if w.size > 0 else 0.0
        tol = 1e-8 * (lam_max if lam_max > 0 else 1.0)
        r_num = int(np.sum(w > tol))

        rows = [A_circ]
        if r_num < d:
            # Add first K DCT rows
            K = d - r_num
            A_dct = self._dct_type_ii_rows(d)
            rows.append(A_dct[:K])
        # Add a few coordinate anchors for locality guarantees
        rows.append(self._coordinate_anchor_rows(d, max_rows=min(8, d)))
        A_aug = np.concatenate(rows, axis=0)

        # Final re-normalization to ensure L1=1 for all rows
        A_aug = np.stack([self._l1_normalize(r) for r in A_aug], axis=0)
        return A_aug

    def _ensure_row_bank(self, x: np.ndarray) -> None:
        d = int(x.shape[0])
        if self._A_rows is not None and self._d_features == d:
            return
        # Build augmented row bank for this feature dimension
        A_circ = self._build_circulant_bank(d)
        A_aug = self._augment_with_anchors(A_circ)
        self._A_rows = A_aug
        self._d_features = d
        # Reset calibration on rebuild
        self._theta_calibrated = False
        # Set initial theta per channel using analytic variance estimate
        # For x_i ~ U[0,1], Var(x_i)=1/12, Var(a·x)=||a||_2^2/12.
        a_l2 = np.linalg.norm(self._A_rows, axis=1)
        sigma_rows = a_l2 / np.sqrt(12.0)
        sigma_est = float(np.median(sigma_rows)) if sigma_rows.size > 0 else 1.0
        m_bar = float(np.mean([self._layer_multiplier(l) for l in range(self.depth)]))
        base_theta = self.tau_target / max(m_bar * sigma_est, 1e-12)
        base_theta = float(np.clip(base_theta, self.theta_min, self.theta_max))
        self._theta_per_channel = np.array([base_theta] * len(self._channels), dtype=float)

    def _calibrate_theta_once(self, x: np.ndarray) -> None:
        if self._theta_calibrated or not self.autocalibrate_on_first_sample:
            return
        if self._A_rows is None:
            return
        # Empirical std of projections across row bank on this first sample
        p = self._A_rows @ x
        sigma_hat = float(np.std(p))
        m_bar = float(np.mean([self._layer_multiplier(l) for l in range(self.depth)]))
        theta = self.tau_target / max(m_bar * sigma_hat, 1e-12)
        theta = float(np.clip(theta, self.theta_min, self.theta_max))
        self._theta_per_channel = np.array([theta] * len(self._channels), dtype=float)
        self._theta_calibrated = True

    def _layer_multiplier(self, l: int) -> float:
        # Linear ramp m_l = clamp(1 + 0.2*l, 1.0, 1.6)
        return float(min(max(1.0 + 0.2 * l, 1.0), 1.6))

    def _row_index(self, l: int, q: int, c_idx: int, R: int) -> int:
        # Deterministic index: (phi_c*(l+1) + psi*q + kappa_c) mod R
        phi = self._phi_per_channel[c_idx % len(self._phi_per_channel)]
        kappa = self._kappa_per_channel[c_idx % len(self._kappa_per_channel)]
        idx = (phi * (l + 1) + self._psi_stride * q + kappa) % max(R, 1)
        return int(idx)

    # ----------------------------- main circuit -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the iDAX-GRIM-GO v2 feature map.

        Args:
            x (np.ndarray): input data shape is (d,), typically d=80 with values in [0,1].
        """
        # Build/refresh row bank for this input dimension and calibrate theta if needed
        self._ensure_row_bank(x)
        self._calibrate_theta_once(x)

        assert self._A_rows is not None
        A = self._A_rows
        R, d = A.shape
        n = self.n_qubits

        # Initial superposition
        for w in range(n):
            qml.H(wires=w)

        # Encoding layers
        for l in range(self.depth):
            m_l = self._layer_multiplier(l)
            # Single-qubit linear rotations per channel
            for q in range(n):
                for c_idx, cname in enumerate(self._channels):
                    r_idx = self._row_index(l=l, q=q, c_idx=c_idx, R=R)
                    # Linear projection
                    proj = float(np.dot(A[r_idx], x))
                    angle = m_l * float(self._theta_per_channel[c_idx]) * proj
                    if cname == "RX":
                        qml.RX(phi=angle, wires=q)
                    elif cname == "RY":
                        qml.RY(phi=angle, wires=q)
                    else:  # "RZ"
                        qml.RZ(phi=angle, wires=q)

            # Deterministic entanglement patterns per layer
            if self.include_local_ent:
                # E1: nearest-neighbor ring CZ
                for i in range(n):
                    j = (i + 1) % n
                    qml.CZ(wires=[i, j])

            if self.include_chordal_ent and n > 2:
                # E2: dilated chords; step grows with layer index
                step = (1 << l) % n
                if step == 0:
                    step = 1
                used = set()
                for i in range(n):
                    j = (i + step) % n
                    if i == j:
                        continue
                    a, b = (i, j) if i < j else (j, i)
                    if (a, b) in used:
                        continue
                    used.add((a, b))
                    qml.CZ(wires=[a, b])
