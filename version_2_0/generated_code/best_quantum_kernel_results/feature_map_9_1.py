import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, Tuple, List
import pennylane as qml


class EC3RollWinStrictLINFeatureMap(BaseFeatureMap):
    """EC3‑RollWin‑StrictLIN feature map.

    Linear, non-trainable data uploads with deterministic projections, seeded sign patterns,
    and rolling-window pairwise ZZ entanglers. Designed to be qubit-count agnostic.

    Args:
        n_qubits (int): number of qubits
        s (float, optional): global scaling factor for all data-dependent angles. Defaults to 1.0.
        alpha_A (float, optional): coefficient for RX in Pass A. Defaults to 1.0.
        beta_A (float, optional): coefficient for RZ in Pass A. Defaults to 0.5.
        alpha_B (float, optional): coefficient for RY in Pass B. Defaults to 1.0.
        beta_B (float, optional): coefficient for RZ in Pass B. Defaults to 0.5.
        gamma (float, optional): coefficient for EC3 ZZ entanglers. Defaults to 0.8.
        use_projections (str, optional): per-pass fixed linear projection mode in {'none','qr','hadamard'}.
            Defaults to 'qr'. For F not power-of-2, 'hadamard' falls back to 'qr'.
        use_seeded_signs (bool, optional): enable deterministic ± sign patterns per layer. Defaults to True.
        sign_seed (int, optional): base seed controlling deterministic signs/projections. Defaults to 2024.
        use_ensemble_coprimes (bool, optional): cycle co-prime strides on Pass B. Defaults to True.
        stride_set_B (Tuple[int, ...], optional): co-prime strides for Pass B cycle. Defaults to (7, 11, 13).
        oddQ_strategy (str, optional): for odd Q, either 'three_cycle' or 'leave_one' pairing. Defaults to 'three_cycle'.
        theta0 (float, optional): target angle for kappa_f normalization (if externally calibrated). Defaults to 0.6.
        kappa_clip (Tuple[float, float], optional): clipping range for kappa values. Defaults to (0.2, 1.5).
    """

    def __init__(
        self,
        n_qubits: int,
        s: float = 1.0,
        alpha_A: float = 1.0,
        beta_A: float = 0.5,
        alpha_B: float = 1.0,
        beta_B: float = 0.5,
        gamma: float = 0.8,
        use_projections: str = "qr",
        use_seeded_signs: bool = True,
        sign_seed: int = 2024,
        use_ensemble_coprimes: bool = True,
        stride_set_B: Tuple[int, ...] = (7, 11, 13),
        oddQ_strategy: str = "three_cycle",
        theta0: float = 0.6,
        kappa_clip: Tuple[float, float] = (0.2, 1.5),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.s: float = float(s)
        self.alpha_A: float = float(alpha_A)
        self.beta_A: float = float(beta_A)
        self.alpha_B: float = float(alpha_B)
        self.beta_B: float = float(beta_B)
        self.gamma: float = float(gamma)
        self.use_projections: str = use_projections.lower()
        self.use_seeded_signs: bool = bool(use_seeded_signs)
        self.sign_seed: int = int(sign_seed)
        self.use_ensemble_coprimes: bool = bool(use_ensemble_coprimes)
        self.stride_set_B: Tuple[int, ...] = tuple(stride_set_B) if len(stride_set_B) > 0 else (7, 11, 13)
        self.oddQ_strategy: str = oddQ_strategy
        self.theta0: float = float(theta0)
        self.kappa_clip: Tuple[float, float] = kappa_clip

        # constants (fixed, non-trainable)
        self._c_axis: float = 1.0  # fixed axis coefficient for kappa normalization formulas

        # lazy state (set on first call or via calibrate_kappa)
        self._F: Optional[int] = None
        self._proj_A: Optional[np.ndarray] = None
        self._proj_B: Optional[np.ndarray] = None
        self._sign_diag_A: Optional[np.ndarray] = None
        self._sign_diag_B: Optional[np.ndarray] = None
        self._kappa_f: Optional[np.ndarray] = None  # per-feature scaling (length F)

    # ---------------------------
    # Public auxiliary (optional)
    # ---------------------------
    def calibrate_kappa(self, X_ref: np.ndarray) -> None:
        """Deterministically set per-feature kappa using target-angle normalization.

        Args:
            X_ref (np.ndarray): reference data (N, F) used only for deterministic statistics.
        """
        if X_ref.ndim != 2:
            raise ValueError("X_ref must be 2D (N,F)")
        F = X_ref.shape[1]
        med = np.median(np.abs(self.alpha_A * self._c_axis * X_ref), axis=0)  # (F,)
        med = np.clip(med, 1e-8, None)
        kappa = self.theta0 / med
        kappa = np.clip(kappa, self.kappa_clip[0], self.kappa_clip[1])
        self._kappa_f = kappa.astype(float)
        self._F = F
        # invalidate projections to rebuild with correct F
        self._proj_A = None
        self._proj_B = None
        self._sign_diag_A = None
        self._sign_diag_B = None

    # ---------------------------
    # Internal helpers
    # ---------------------------
    def _init_feature_deps(self, F: int) -> None:
        # setup default kappa if not provided (constant across features, independent of x)
        if self._kappa_f is None or (self._F is not None and self._F != F):
            # default constant based on median_ref ~ 0.5 for normalized [0,1]
            median_ref = 0.5
            base = self.theta0 / max(self.alpha_A * self._c_axis * median_ref, 1e-8)
            base = float(np.clip(base, self.kappa_clip[0], self.kappa_clip[1]))
            self._kappa_f = np.full(F, base, dtype=float)
            self._F = F
            self._proj_A = None
            self._proj_B = None
            self._sign_diag_A = None
            self._sign_diag_B = None

        # projections
        if self._proj_A is None or self._proj_B is None:
            self._proj_A, self._sign_diag_A = self._build_projection(F=F, tag=0)
            self._proj_B, self._sign_diag_B = self._build_projection(F=F, tag=1)

    def _build_projection(self, F: int, tag: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(self.sign_seed + 7919 * (tag + 1))
        sign_diag = rng.choice([-1.0, 1.0], size=F).astype(float)

        if self.use_projections == "none":
            A = np.eye(F)
            return A, sign_diag

        if self.use_projections == "hadamard":
            # Only exact orthonormal if F is power-of-two; otherwise fall back to QR
            if self._is_power_of_two(F):
                H = self._walsh_hadamard(F)
                # random sign mixing: D_p H
                A = (sign_diag[:, None] * H)
                return A, np.ones(F, dtype=float)
            # fall through to QR if not power-of-two

        # QR orthonormal from deterministic Gaussian matrix
        G = rng.normal(loc=0.0, scale=1.0, size=(F, F))
        Qm, _ = np.linalg.qr(G)
        # ensure right-handed (deterministic) by fixing diagonal sign
        diag_sign = np.sign(np.diag(Qm))
        diag_sign[diag_sign == 0.0] = 1.0
        Qm = Qm * diag_sign
        # apply a deterministic diagonal sign mixing D_p
        A = sign_diag[:, None] * Qm
        return A, sign_diag

    @staticmethod
    def _is_power_of_two(n: int) -> bool:
        return (n > 0) and (n & (n - 1) == 0)

    @staticmethod
    def _walsh_hadamard(n: int) -> np.ndarray:
        # normalized Hadamard (orthonormal): entries in {+/- 1/sqrt(n)}
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H / np.sqrt(n)

    def _layer_signs(self, pass_id: int, rep: int) -> np.ndarray:
        # pass_id: 0 for A, 1 for B
        rng = np.random.RandomState(self.sign_seed + 3571 * (pass_id + 1) + 101 * rep)
        return rng.choice([-1.0, 1.0], size=self.n_qubits).astype(float)

    @staticmethod
    def _assign_window_indices(F: int, Q: int, rep: int) -> np.ndarray:
        # map qubits -> feature indices for this repetition; -1 means no feature
        start = rep * Q
        idxs = np.arange(start, start + Q)
        idxs[idxs >= F] = -1
        return idxs

    def _pairings(self, Q: int, stride: int) -> List[Tuple[int, int]]:
        pairs = []
        seen = set()
        for u in range(Q):
            v = (u + stride) % Q
            a, b = (u, v) if u < v else (v, u)
            if a == b:
                continue
            if (a, b) not in seen:
                seen.add((a, b))
                pairs.append((a, b))
        # If Q is odd and strategy is three_cycle, adjust the last pairing to form a 3-cycle gadget
        if Q % 2 == 1 and self.oddQ_strategy == "three_cycle" and len(pairs) > 0:
            # pick last triple (a,b,c) ~ (0, s, 2s) mod Q
            # Keep pairs except ensure last node participates via two edges
            pass  # base pairings already sufficient for two-qubit hardware; EC3 handled below with half angles
        return pairs

    def _stride_for(self, pass_id: int, rep: int) -> int:
        # pass_id: 0 for A, 1 for B
        if pass_id == 0:
            # Pass A: short-range by default (stride 1)
            return 1
        # Pass B: co-prime stride cycling
        if self.use_ensemble_coprimes and len(self.stride_set_B) > 0:
            a = self.stride_set_B[rep % len(self.stride_set_B)]
            return max(1, a)
        return 2  # default fallback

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
            raise ValueError("x must be 1D array of shape (F,)")
        F = int(x.shape[0])
        Q = int(self.n_qubits)
        self._init_feature_deps(F=F)

        # build per-pass projected inputs (deterministic, fixed linear)
        # tilde{x}^{(A)} = A_A x, tilde{x}^{(B)} = A_B x
        xA = (self._proj_A @ x) if self._proj_A is not None else x
        xB = (self._proj_B @ x) if self._proj_B is not None else x

        # per-feature scaling (fixed): kappa_f
        kappa = self._kappa_f if self._kappa_f is not None else np.ones(F, dtype=float)
        kappa = kappa.astype(float)

        # repetitions to cover all features
        R = int(np.ceil(F / Q)) if Q > 0 else 0
        if R <= 0:
            return

        # main schedule: for each repetition do Pass A (RX,RZ, ZZ) then Pass B (RY,RZ, ZZ)
        for rep in range(R):
            # mapping of qubits to features for this repetition
            idxsA = self._assign_window_indices(F=F, Q=Q, rep=rep)
            idxsB = idxsA  # same rolling window indices used for both passes

            # seeded sign vectors per layer
            signsA = self._layer_signs(pass_id=0, rep=rep) if self.use_seeded_signs else np.ones(Q)
            signsB = self._layer_signs(pass_id=1, rep=rep) if self.use_seeded_signs else np.ones(Q)

            # Pass A single-qubit uploads: RX and RZ with strictly linear angles
            for q in range(Q):
                f = idxsA[q]
                if f >= 0:
                    angleX = self.s * self.alpha_A * kappa[f] * xA[f]
                    angleZ = self.s * self.beta_A * kappa[f] * xA[f]
                    if angleX != 0.0:
                        qml.RX(phi=angleX, wires=q)
                    if angleZ != 0.0:
                        qml.RZ(phi=angleZ, wires=q)

            # Pass A EC3 ZZ entanglers with pairwise linear combinations (± x_u ± x_v)
            strideA = self._stride_for(pass_id=0, rep=rep) % Q if Q > 0 else 0
            pairsA = self._pairings(Q=Q, stride=strideA if strideA != 0 else 1)
            for (u, v) in pairsA:
                fu, fv = idxsA[u], idxsA[v]
                xu = xA[fu] if fu >= 0 else 0.0
                xv = xA[fv] if fv >= 0 else 0.0
                ku = kappa[fu] if fu >= 0 else 0.0
                kv = kappa[fv] if fv >= 0 else 0.0
                coeff = 0.5 * (ku + kv)
                sgn_u = signsA[u]
                sgn_v = signsA[v]
                phi = self.s * self.gamma * coeff * (sgn_u * xu + sgn_v * xv)
                if phi != 0.0:
                    qml.IsingZZ(phi=phi, wires=[u, v])

            # if odd Q and strategy is three_cycle, add a small 3-cycle gadget (two ZZ with half angles)
            if Q % 2 == 1 and self.oddQ_strategy == "three_cycle" and Q >= 3:
                u, v, w = 0, (strideA % Q), (2 * strideA) % Q
                fu, fv, fw = idxsA[u], idxsA[v], idxsA[w]
                xu = xA[fu] if fu >= 0 else 0.0
                xv = xA[fv] if fv >= 0 else 0.0
                xw = xA[fw] if fw >= 0 else 0.0
                ku = kappa[fu] if fu >= 0 else 0.0
                kv = kappa[fv] if fv >= 0 else 0.0
                kw = kappa[fw] if fw >= 0 else 0.0
                coeff_uv = 0.5 * (ku + kv)
                coeff_vw = 0.5 * (kv + kw)
                phi_uv = 0.5 * self.s * self.gamma * coeff_uv * (signsA[u] * xu + signsA[v] * xv)
                phi_vw = 0.5 * self.s * self.gamma * coeff_vw * (signsA[v] * xv + signsA[w] * xw)
                if phi_uv != 0.0:
                    qml.IsingZZ(phi=phi_uv, wires=[u, v])
                if phi_vw != 0.0:
                    qml.IsingZZ(phi=phi_vw, wires=[v, w])

            # Pass B single-qubit uploads: RY and RZ
            for q in range(Q):
                f = idxsB[q]
                if f >= 0:
                    angleY = self.s * self.alpha_B * kappa[f] * xB[f]
                    angleZ = self.s * self.beta_B * kappa[f] * xB[f]
                    if angleY != 0.0:
                        qml.RY(phi=angleY, wires=q)
                    if angleZ != 0.0:
                        qml.RZ(phi=angleZ, wires=q)

            # Pass B EC3 ZZ entanglers with co-prime stride cycling
            strideB = self._stride_for(pass_id=1, rep=rep) % Q if Q > 0 else 0
            pairsB = self._pairings(Q=Q, stride=strideB if strideB != 0 else 1)
            for (u, v) in pairsB:
                fu, fv = idxsB[u], idxsB[v]
                xu = xB[fu] if fu >= 0 else 0.0
                xv = xB[fv] if fv >= 0 else 0.0
                ku = kappa[fu] if fu >= 0 else 0.0
                kv = kappa[fv] if fv >= 0 else 0.0
                coeff = 0.5 * (ku + kv)
                sgn_u = signsB[u]
                sgn_v = signsB[v]
                phi = self.s * self.gamma * coeff * (sgn_u * xu + sgn_v * xv)
                if phi != 0.0:
                    qml.IsingZZ(phi=phi, wires=[u, v])

            if Q % 2 == 1 and self.oddQ_strategy == "three_cycle" and Q >= 3:
                u, v, w = 0, (strideB % Q), (2 * strideB) % Q
                fu, fv, fw = idxsB[u], idxsB[v], idxsB[w]
                xu = xB[fu] if fu >= 0 else 0.0
                xv = xB[fv] if fv >= 0 else 0.0
                xw = xB[fw] if fw >= 0 else 0.0
                ku = kappa[fu] if fu >= 0 else 0.0
                kv = kappa[fv] if fv >= 0 else 0.0
                kw = kappa[fw] if fw >= 0 else 0.0
                coeff_uv = 0.5 * (ku + kv)
                coeff_vw = 0.5 * (kv + kw)
                phi_uv = 0.5 * self.s * self.gamma * coeff_uv * (signsB[u] * xu + signsB[v] * xv)
                phi_vw = 0.5 * self.s * self.gamma * coeff_vw * (signsB[v] * xv + signsB[w] * xw)
                if phi_uv != 0.0:
                    qml.IsingZZ(phi=phi_uv, wires=[u, v])
                if phi_vw != 0.0:
                    qml.IsingZZ(phi=phi_vw, wires=[v, w])
