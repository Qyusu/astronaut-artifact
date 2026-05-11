import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Tuple


class EC3AffineExpanderStrictLINv2(BaseFeatureMap):
    """EC3‑AffineExpander‑StrictLIN‑v2 feature map.

    Implements a depth-structured, EC3 tri-colour pairwise encoding with
    modular-affine data placement and expander-style entangling. Angles are
    calibrated with a robust small-angle policy using MAD-based scales and a
    deterministic global rescale.

    Notes
    - Works for any number of qubits (n_qubits >= 1).
    - Input x is expected in [0, 1]. Internally centered as x - 0.5.
    - No measurements are performed here; only state preparation/feature mapping.
    """

    # Fixed robust constants (do not expose in __init__)
    _MAD_TO_SIGMA: float = 1.4826
    _EPS_SCALE_FRAC: float = 1e-6

    def __init__(
        self,
        n_qubits: int,
        d: int = 3,
        alpha_A: float = 1.0,
        beta_A: float = 1.0,
        alpha_B: float = 1.0,
        beta_B: float = 1.0,
        theta_target_single: float = 0.35,
        theta_med_target: float = 0.35,
        theta_pair_target: float = 0.45,
        kappa_min: float = 0.02,
        kappa_max: float = 0.8,
        gamma_max: float = 1.0,
        fixed_phase: float = 0.20,
        mixer_xx_angle: float = 0.50,
        use_global_H: bool = True,
        tri_color: bool = True,
        pilot_scales: Optional[np.ndarray] = None,
        pilot_pair_scale: Optional[float] = None,
    ) -> None:
        """Initialize the EC3‑AffineExpander‑StrictLIN‑v2 feature map.

        Args:
            n_qubits (int): number of qubits.
            d (int): expander degree (number of circulant edge offsets per layer). Default: 3.
            alpha_A (float): axis multiplier for A-layers RX. Default: 1.0.
            beta_A (float): axis multiplier for A-layers RZ. Default: 1.0.
            alpha_B (float): axis multiplier for B-layers RY. Default: 1.0.
            beta_B (float): axis multiplier for B-layers RZ. Default: 1.0.
            theta_target_single (float): per-feature initial target angle (rad). Default: 0.35.
            theta_med_target (float): desired median single-qubit angle after global rescale. Default: 0.35.
            theta_pair_target (float): desired pairwise angle target (rad). Default: 0.45.
            kappa_min (float): lower clip for kappa_f. Default: 0.02.
            kappa_max (float): upper clip for kappa_f. Default: 0.8.
            gamma_max (float): maximum gamma for pairwise terms. Default: 1.0.
            fixed_phase (float): fixed IsingZZ phase for expander layers (rad). Default: 0.20.
            mixer_xx_angle (float): IsingXX mixer angle (rad) used in B-layers. Default: 0.50.
            use_global_H (bool): insert global H after mixers per layer. Default: True.
            tri_color (bool): enable tri-colour (ZZ/ZX/XZ) for data two-qubit matchings. Default: True.
            pilot_scales (Optional[np.ndarray]): optional robust per-feature scale (sigma-hat via 1.4826*MAD),
                computed on a pilot set, shape (F,). If None, a conservative default is used.
            pilot_pair_scale (Optional[float]): optional robust scale for |x_u +/- x_v|. If None, defaults
                to sqrt(2)*median(pilot_scales) or a conservative constant when pilot_scales is None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.d: int = int(d)
        self.alpha_A: float = float(alpha_A)
        self.beta_A: float = float(beta_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_B: float = float(beta_B)
        self.theta_target_single: float = float(theta_target_single)
        self.theta_med_target: float = float(theta_med_target)
        self.theta_pair_target: float = float(theta_pair_target)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.gamma_max: float = float(gamma_max)
        self.fixed_phase: float = float(fixed_phase)
        self.mixer_xx_angle: float = float(mixer_xx_angle)
        self.use_global_H: bool = bool(use_global_H)
        self.tri_color: bool = bool(tri_color)

        # Optional pilot statistics (used on first call to calibrate kappas and gamma)
        self._pilot_scales: Optional[np.ndarray] = None
        if pilot_scales is not None:
            ps = np.asarray(pilot_scales, dtype=float).copy()
            if ps.ndim == 1 and ps.size > 0:
                self._pilot_scales = ps
        self._pilot_pair_scale: Optional[float] = (
            float(pilot_pair_scale) if pilot_pair_scale is not None else None
        )

        # Lazy-initialized per-feature parameters
        self._F: Optional[int] = None
        self._kappa: Optional[np.ndarray] = None  # shape (F,)
        self._gamma: Optional[float] = None
        self._mA: Optional[int] = None
        self._mB: Optional[int] = None
        self._edges: Optional[List[Tuple[int, int]]] = None  # expander edges for current Q,d

    # --------------------------- Internal utilities ---------------------------
    def _default_single_scale(self) -> float:
        # For x in [0,1], median(|x-0.5|)=0.25 => MAD=0.25; sigma_hat=1.4826*MAD
        return self._MAD_TO_SIGMA * 0.25  # ~0.37065

    def _expander_edges(self, Q: int, d: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for r in range(1, max(1, d) + 1):
            for i in range(Q):
                j = (i + r) % Q
                if i < j:
                    edges.append((i, j))
        return edges

    def _calibrate_if_needed(self, x: np.ndarray) -> None:
        F = int(x.size)
        if self._F == F and self._kappa is not None and self._gamma is not None and self._edges is not None:
            return

        Q = self.n_qubits
        # Data placement strides (modular-affine). Co-prime choices promote coverage.
        mA = (F // max(1, Q)) + 1
        mB = 2 * mA + 1

        # Robust per-feature scales
        if self._pilot_scales is not None and self._pilot_scales.size == F:
            scales = self._pilot_scales.copy()
            # Guard against tiny scales
            med_scale = float(np.median(scales)) if np.isfinite(np.median(scales)) else self._default_single_scale()
            eps = max(self._EPS_SCALE_FRAC * max(med_scale, 1e-12), 1e-12)
            scales = np.maximum(scales, eps)
        else:
            # Conservative default: all features share the same robust scale
            s = self._default_single_scale()
            scales = np.full((F,), s, dtype=float)

        # Preliminary kappa (per feature), clipped
        kappa_raw = np.clip(self.theta_target_single / scales, self.kappa_min, self.kappa_max)

        # Predict median amplitude-changing angle using robust scale proxy (no data yet)
        # Combine A/B layers contributions
        pred_angles = np.concatenate([
            np.abs(self.alpha_A * kappa_raw * scales),
            np.abs(self.alpha_B * kappa_raw * scales),
        ])
        theta_med_pred = float(np.median(pred_angles)) if pred_angles.size else 0.0
        if theta_med_pred <= 0.0:
            r = 1.0
        else:
            r = self.theta_med_target / theta_med_pred
        kappa = np.clip(r * kappa_raw, self.kappa_min, self.kappa_max)

        # Pairwise gamma using robust pair scale
        if self._pilot_pair_scale is not None and np.isfinite(self._pilot_pair_scale) and self._pilot_pair_scale > 0.0:
            s_pair = float(self._pilot_pair_scale)
        else:
            s_pair = float(np.sqrt(2.0) * np.median(scales))
            if not np.isfinite(s_pair) or s_pair <= 0.0:
                s_pair = np.sqrt(2.0) * self._default_single_scale()
        gamma = min(self.gamma_max, self.theta_pair_target / s_pair)

        # Store
        self._F = F
        self._kappa = kappa
        self._gamma = float(gamma)
        self._mA = int(mA)
        self._mB = int(mB)
        self._edges = self._expander_edges(Q=self.n_qubits, d=self.d)

    # --------------------------- Gate building blocks ------------------------
    def _apply_data_single_qubit_A(self, z: np.ndarray, idxs: List[int]) -> None:
        # A-layer: RX (amp-changing) + RZ (phase)
        for q, f in enumerate(idxs):
            k = self._kappa[f]
            qml.RX(phi=self.alpha_A * k * z[f], wires=q)
            qml.RZ(phi=self.beta_A * k * z[f], wires=q)

    def _apply_data_single_qubit_B(self, z: np.ndarray, idxs: List[int]) -> None:
        # B-layer: RY (amp-changing) + RZ (phase)
        for q, f in enumerate(idxs):
            k = self._kappa[f]
            qml.RY(phi=self.alpha_B * k * z[f], wires=q)
            qml.RZ(phi=self.beta_B * k * z[f], wires=q)

    def _apply_matching_ec3(self, z: np.ndarray, idxs: List[int], layer_id: int) -> None:
        # Disjoint matching over wires with optional offset and EC3 tri-colour
        Q = self.n_qubits
        if Q < 2:
            return
        offset = layer_id % 2
        colour = layer_id % 3  # 0: ZZ, 1: ZX, 2: XZ
        for p, i in enumerate(range(offset, Q - 1, 2)):
            j = i + 1
            fi = idxs[i]
            fj = idxs[j]
            s = z[fi] + ((-1.0) if (p % 2 == 1) else 1.0) * z[fj]
            kpair = 0.5 * (self._kappa[fi] + self._kappa[fj])
            ang = self._gamma * kpair * s

            if not self.tri_color or colour == 0:
                qml.IsingZZ(phi=ang, wires=[i, j])
            elif colour == 1:  # ZX via H on second
                qml.Hadamard(wires=j)
                qml.IsingZZ(phi=ang, wires=[i, j])
                qml.Hadamard(wires=j)
            else:  # XZ via H on first
                qml.Hadamard(wires=i)
                qml.IsingZZ(phi=ang, wires=[i, j])
                qml.Hadamard(wires=i)

    def _apply_expander_fixed_and_mixer_A(self) -> None:
        # Fixed ZZ phases + CZ mixer on expander edges
        for (i, j) in self._edges:
            qml.IsingZZ(phi=self.fixed_phase, wires=[i, j])
        for (i, j) in self._edges:
            qml.CZ(wires=[i, j])
        if self.use_global_H:
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

    def _apply_expander_fixed_and_mixer_B(self) -> None:
        # Fixed ZZ phases + XX mixer on expander edges
        for (i, j) in self._edges:
            qml.IsingZZ(phi=self.fixed_phase, wires=[i, j])
        for (i, j) in self._edges:
            qml.IsingXX(phi=self.mixer_xx_angle, wires=[i, j])
        if self.use_global_H:
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)

    # ------------------------------- Main API --------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Lazy calibration of per-feature scales and global coefficients
        x = np.asarray(x, dtype=float).ravel()
        self._calibrate_if_needed(x)

        # Center features to zero mean for linear encoding
        z = x - 0.5

        Q = self.n_qubits
        F = self._F
        NA = (F + Q - 1) // Q
        NB = (F + Q - 1) // Q

        # Precompute layer strides
        mA = self._mA
        mB = self._mB

        # Apply A/B layers alternately as described
        # A-layers
        for la in range(NA):
            idxs_A = [int((j + mA * la) % F) for j in range(Q)]
            self._apply_data_single_qubit_A(z=z, idxs=idxs_A)
            self._apply_matching_ec3(z=z, idxs=idxs_A, layer_id=la)
            self._apply_expander_fixed_and_mixer_A()

        # B-layers
        for lb in range(NB):
            idxs_B = [int((j + mB * lb) % F) for j in range(Q)]
            self._apply_data_single_qubit_B(z=z, idxs=idxs_B)
            self._apply_expander_fixed_and_mixer_B()
