import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, Tuple, List
import math
import pennylane as qml


class EC3RollWinXXAltFeatureMap(BaseFeatureMap):
    """EC3‑RollWin‑XXAlt feature map.

    Two-pass linear, non-trainable encoding with deterministic rolling windows,
    EC3 tri-colour entanglers on Pass A (ZZ/ZX/XZ) and alternating XX entanglers on Pass B.
    Includes deterministic micro-dither and optional fixed orthonormal projections.

    Args:
        n_qubits (int): number of qubits
        s (float, optional): global scale for all data-dependent angles. Defaults to 1.0.
        alpha_A (float, optional): RX coefficient in Pass A. Defaults to 1.0.
        beta_A (float, optional): RZ coefficient in Pass A. Defaults to 0.5.
        alpha_B (float, optional): RY coefficient in Pass B. Defaults to 0.9.
        beta_B (float, optional): RZ coefficient in Pass B. Defaults to 0.35.
        gamma_ZZ (float, optional): EC3 pairwise strength on Pass A. Defaults to 0.9.
        gamma_XX (float, optional): Pairwise XX strength on Pass B. Defaults to 0.9.
        use_projections (str, optional): fixed linear projection per pass in {'none','qr','hadamard'}. Defaults to 'qr'.
        roll_stride (int, optional): feature index stride for rolling windows; adjusted to be coprime with F. Defaults to 13.
        use_seeded_signs (bool, optional): enable deterministic ± sign patterns per layer. Defaults to True.
        sign_seed (int, optional): base seed controlling signs/dither/projections. Defaults to 2025.
        use_coprime_strides_B (bool, optional): cycle co-prime entangler strides on Pass B. Defaults to True.
        stride_set_B (Tuple[int, ...], optional): candidate strides for Pass B (interpreted mod Q). Defaults to (3, 7, 9).
        dither_mode (str, optional): micro-dither mode in {'linear','golomb'}. Defaults to 'linear'.
        delta_min (float, optional): minimum dither magnitude. Defaults to 1e-3.
        delta_max (float, optional): maximum dither magnitude. Defaults to 5e-3.
        theta_target (float, optional): target angle for kappa_f calibration. Defaults to 0.9.
        kappa_clip (Tuple[float, float], optional): clipping interval for kappa_f. Defaults to (0.2, 1.6).
    """

    def __init__(
        self,
        n_qubits: int,
        s: float = 1.0,
        alpha_A: float = 1.0,
        beta_A: float = 0.5,
        alpha_B: float = 0.9,
        beta_B: float = 0.35,
        gamma_ZZ: float = 0.9,
        gamma_XX: float = 0.9,
        use_projections: str = "qr",
        roll_stride: int = 13,
        use_seeded_signs: bool = True,
        sign_seed: int = 2025,
        use_coprime_strides_B: bool = True,
        stride_set_B: Tuple[int, ...] = (3, 7, 9),
        dither_mode: str = "linear",
        delta_min: float = 1e-3,
        delta_max: float = 5e-3,
        theta_target: float = 0.9,
        kappa_clip: Tuple[float, float] = (0.2, 1.6),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.s: float = float(s)
        self.alpha_A: float = float(alpha_A)
        self.beta_A: float = float(beta_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_B: float = float(beta_B)
        self.gamma_ZZ: float = float(gamma_ZZ)
        self.gamma_XX: float = float(gamma_XX)
        self.use_projections: str = use_projections.lower()
        self.roll_stride: int = int(roll_stride)
        self.use_seeded_signs: bool = bool(use_seeded_signs)
        self.sign_seed: int = int(sign_seed)
        self.use_coprime_strides_B: bool = bool(use_coprime_strides_B)
        self.stride_set_B: Tuple[int, ...] = tuple(stride_set_B) if len(stride_set_B) > 0 else (3, 7, 9)
        self.dither_mode: str = dither_mode.lower()
        self.delta_min: float = float(delta_min)
        self.delta_max: float = float(delta_max)
        self.theta_target: float = float(theta_target)
        self.kappa_clip: Tuple[float, float] = (float(kappa_clip[0]), float(kappa_clip[1]))

        # fixed constant for axis scaling in formulas (non-trainable)
        self._c_axis: float = 1.0

        # lazily initialized members
        self._F: Optional[int] = None
        self._order: Optional[np.ndarray] = None  # rolling order permutation of features
        self._proj_A: Optional[np.ndarray] = None
        self._proj_B: Optional[np.ndarray] = None
        self._kappa_f: Optional[np.ndarray] = None  # per-feature scaling

    # ---------------------------
    # Optional public utility
    # ---------------------------
    def calibrate_kappa(self, X_ref: np.ndarray) -> None:
        """Calibrate per-feature kappa via deterministic target-angle normalization.

        kappa_f = theta_target / (2 * std_f), clipped to kappa_clip.

        Args:
            X_ref (np.ndarray): reference data (N, F).
        """
        if X_ref.ndim != 2:
            raise ValueError("X_ref must be a 2D array (N,F)")
        F = X_ref.shape[1]
        std_f = np.std(X_ref, axis=0)
        std_f = np.maximum(std_f, 1e-8)
        kappa = self.theta_target / (2.0 * std_f)
        kappa = np.clip(kappa, self.kappa_clip[0], self.kappa_clip[1])
        self._kappa_f = kappa.astype(float)
        self._F = F
        # reset projections/order to rebuild with this F
        self._order = None
        self._proj_A = None
        self._proj_B = None

    # ---------------------------
    # Internal helpers
    # ---------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return abs(a)

    def _ensure_roll_stride(self, F: int) -> int:
        # pick a stride coprime to F
        candidates = [self.roll_stride, 13, 11, 9, 7, 5, 3, 1]
        for s in candidates:
            if s <= 0:
                continue
            if self._gcd(s, F) == 1:
                return s
        return 1

    def _build_roll_order(self, F: int) -> np.ndarray:
        s = self._ensure_roll_stride(F)
        return np.array([(i * s) % F for i in range(F)], dtype=int)

    def _init_feature_deps(self, F: int) -> None:
        # kappa default if not calibrated
        if self._kappa_f is None or (self._F is not None and self._F != F):
            # assume normalized to [0,1], use std≈0.25 fallback
            std_ref = 0.25
            base = self.theta_target / (2.0 * std_ref)
            base = float(np.clip(base, self.kappa_clip[0], self.kappa_clip[1]))
            self._kappa_f = np.full(F, base, dtype=float)
            self._F = F
            self._order = None
            self._proj_A = None
            self._proj_B = None

        # rolling order
        if self._order is None or len(self._order) != F:
            self._order = self._build_roll_order(F)

        # projections (fixed orthonormal)
        if self._proj_A is None or self._proj_B is None:
            self._proj_A = self._build_projection(F=F, tag=0)
            self._proj_B = self._build_projection(F=F, tag=1)

    def _build_projection(self, F: int, tag: int) -> np.ndarray:
        if self.use_projections == "none":
            return np.eye(F)
        rng = np.random.RandomState(self.sign_seed + 1879 * (tag + 1))
        if self.use_projections == "hadamard" and self._is_power_of_two(F):
            H = self._walsh_hadamard(F)
            D = rng.choice([-1.0, 1.0], size=F).astype(float)
            return D[:, None] * H
        # QR from deterministic Gaussian
        G = rng.normal(loc=0.0, scale=1.0, size=(F, F))
        Qm, _ = np.linalg.qr(G)
        # stabilize signs for determinism
        d = np.sign(np.diag(Qm))
        d[d == 0.0] = 1.0
        Qm = Qm * d
        return Qm

    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return n > 0 and (n & (n - 1)) == 0

    @staticmethod
    def _walsh_hadamard(n: int) -> np.ndarray:
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H / math.sqrt(n)

    def _layer_signs(self, pass_id: int, rep: int, Q: int) -> np.ndarray:
        if not self.use_seeded_signs:
            return np.ones(Q, dtype=float)
        rng = np.random.RandomState(self.sign_seed + 3571 * (pass_id + 1) + 97 * rep)
        return rng.choice([-1.0, 1.0], size=Q).astype(float)

    @staticmethod
    def _pairs_circulant(Q: int, stride: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        stride = max(1, stride % Q)
        seen = set()
        pairs: List[Tuple[int, int]] = []
        for u in range(Q):
            v = (u + stride) % Q
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b))
        return pairs

    def _stride_for_B(self, rep: int, Q: int) -> int:
        if not self.use_coprime_strides_B or len(self.stride_set_B) == 0:
            return 1 if Q <= 2 else 2
        return int(self.stride_set_B[rep % len(self.stride_set_B)])

    def _window_indices(self, F: int, Q: int, rep: int) -> np.ndarray:
        # Use permutation order; take chunk of size Q
        start = rep * Q
        end = min(start + Q, F)
        idx = -np.ones(Q, dtype=int)
        if start < F:
            chunk = self._order[start:end]
            idx[: len(chunk)] = chunk
        return idx

    def _generate_dither(self, E: int, pass_id: int, rep: int) -> np.ndarray:
        if E <= 0:
            return np.zeros(0, dtype=float)
        rng = np.random.RandomState(self.sign_seed + 1009 * (pass_id + 1) + 37 * rep)
        dm, dM = float(self.delta_min), float(self.delta_max)
        dm, dM = min(dm, dM), max(dm, dM)
        if self.dither_mode == "golomb":
            rulers = {
                1: [0],
                2: [0, 1],
                3: [0, 1, 4],
                4: [0, 1, 4, 6],
                5: [0, 1, 4, 9, 11],
                6: [0, 1, 4, 9, 15, 22],
                7: [0, 1, 4, 10, 18, 23, 25],
                8: [0, 1, 4, 9, 15, 22, 32, 34],
                9: [0, 1, 4, 10, 18, 23, 31, 35, 44],
                10: [0, 1, 4, 9, 15, 22, 32, 34, 45, 55],
            }
            if E in rulers:
                r = np.array(rulers[E], dtype=float)
                r = (r - r.min()) / max(1.0, (r.max() - r.min()))
                d = dm + (dM - dm) * r
            else:
                # fallback to linear if no table size available
                d = np.linspace(dm, dM, num=E, dtype=float)
        else:
            d = np.linspace(dm, dM, num=E, dtype=float)
        # randomize signs deterministically for symmetry breaking
        signs = rng.choice([-1.0, 1.0], size=E).astype(float)
        return signs * d

    # ---------------------------
    # Core circuit
    # ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        if x.ndim != 1:
            raise ValueError("x must be a 1D array (F,)")
        F = int(x.shape[0])
        Q = int(self.n_qubits)
        if Q <= 0:
            return

        # initialize dependencies
        self._init_feature_deps(F)
        kappa = self._kappa_f if self._kappa_f is not None else np.ones(F, dtype=float)

        # fixed projections per pass (deterministic, orthonormal)
        xA = (self._proj_A @ x) if self._proj_A is not None else x
        xB = (self._proj_B @ x) if self._proj_B is not None else x

        # number of repetitions to cover all features once
        R = int(np.ceil(F / Q))

        for rep in range(R):
            # window assignment (disjoint chunks from rolling permutation)
            f_idx = self._window_indices(F=F, Q=Q, rep=rep)

            # seeded ± signs per pass
            signsA = self._layer_signs(pass_id=0, rep=rep, Q=Q)
            signsB = self._layer_signs(pass_id=1, rep=rep, Q=Q)

            # Pass A: single-qubit linear uploads (RX, RZ)
            for q in range(Q):
                f = int(f_idx[q])
                if f >= 0:
                    aX = self.s * self.alpha_A * kappa[f] * xA[f]
                    aZ = self.s * self.beta_A * kappa[f] * xA[f]
                    if aX != 0.0:
                        qml.RX(phi=aX, wires=q)
                    if aZ != 0.0:
                        qml.RZ(phi=aZ, wires=q)

            # Pass A: EC3 tri-colour entanglers on circulant stride 1
            pairsA = self._pairs_circulant(Q=Q, stride=1)
            dA = self._generate_dither(E=len(pairsA), pass_id=0, rep=rep)
            for e, (u, v) in enumerate(pairsA):
                fu, fv = int(f_idx[u]), int(f_idx[v])
                xu = xA[fu] if fu >= 0 else 0.0
                xv = xA[fv] if fv >= 0 else 0.0
                ku = kappa[fu] if fu >= 0 else 0.0
                kv = kappa[fv] if fv >= 0 else 0.0
                coeff = 0.5 * (ku + kv)
                sgn_u = signsA[u]
                sgn_v = signsA[v]
                phi = self.s * self.gamma_ZZ * coeff * (sgn_u * xu + sgn_v * xv) + dA[e]
                if phi == 0.0:
                    continue
                colour = e % 3  # 0: ZZ, 1: ZX, 2: XZ
                if colour == 0:
                    qml.IsingZZ(phi=phi, wires=[u, v])
                elif colour == 1:
                    qml.Hadamard(wires=v)
                    qml.IsingZZ(phi=phi, wires=[u, v])
                    qml.Hadamard(wires=v)
                else:
                    qml.Hadamard(wires=u)
                    qml.IsingZZ(phi=phi, wires=[u, v])
                    qml.Hadamard(wires=u)

            # Pass B: single-qubit linear uploads (RY, RZ)
            for q in range(Q):
                f = int(f_idx[q])
                if f >= 0:
                    aY = self.s * self.alpha_B * kappa[f] * xB[f]
                    aZ = self.s * self.beta_B * kappa[f] * xB[f]
                    if aY != 0.0:
                        qml.RY(phi=aY, wires=q)
                    if aZ != 0.0:
                        qml.RZ(phi=aZ, wires=q)

            # Pass B: alternating XX entanglers with co-prime stride cycling
            strideB = self._stride_for_B(rep=rep, Q=Q)
            pairsB = self._pairs_circulant(Q=Q, stride=strideB)
            dB = self._generate_dither(E=len(pairsB), pass_id=1, rep=rep)
            alt_sign = -1.0 if (rep % 2 == 1) else 1.0
            for e, (u, v) in enumerate(pairsB):
                fu, fv = int(f_idx[u]), int(f_idx[v])
                xu = xB[fu] if fu >= 0 else 0.0
                xv = xB[fv] if fv >= 0 else 0.0
                ku = kappa[fu] if fu >= 0 else 0.0
                kv = kappa[fv] if fv >= 0 else 0.0
                coeff = 0.5 * (ku + kv)
                sgn_u = signsB[u]
                sgn_v = signsB[v]
                phi = alt_sign * self.s * self.gamma_XX * coeff * (sgn_u * xu + sgn_v * xv) + dB[e]
                if phi != 0.0:
                    qml.IsingXX(phi=phi, wires=[u, v])
