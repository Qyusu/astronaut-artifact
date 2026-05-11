import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Tuple, List


class XORTriadHDCTEC3MinimalFeatureMap(BaseFeatureMap):
    """XOR‑Triad H/DCT + EC3 Minimal Dyadics (Canonical SVD Triads, Hybrid Dyads with Quantified Targets, Balanced Coverage)

    - Canonical c_r via SVD of a deterministic 80x80 submatrix from H128.
    - Mixers Q_ell alternate: even -> C (SVD basis), odd -> orthonormal DCT(80).
    - Strictly linear angles with triad indices (r, r+26, r+52) mod 80.
    - Minimal hybrid dyadics: sparse ZZ pairs on ring with framed variants.
    - Deterministic affine-permutation scheduling; works for any n_qubits.
    """

    def __init__(
        self,
        n_qubits: int,
        rho: float = 1.2,  # logical depth multiplier; L = ceil(rho * 80/3)
        theta0: float = float(np.pi / 54.0),  # base dyadic strength (hybrid set)
        strong_multiplier: int = 2,  # m_ell for strong layers
        theta_max: float = float(np.pi / 3.0),  # target upper bound for 1q angles
        eps_axis: float = 0.12,  # axis coefficient floor
        use_hybrid_dyads: bool = True,  # enable hybrid dyadic schedule
        use_fallback_entangler: bool = False,  # force fallback entangler instead of hybrid
        seed: int = 20251021,  # global deterministic seed
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.rho: float = float(rho)
        self.theta0: float = float(theta0)
        self.strong_multiplier: int = int(strong_multiplier)
        self.theta_max: float = float(theta_max)
        self.eps_axis: float = float(eps_axis)
        self.use_hybrid_dyads: bool = bool(use_hybrid_dyads)
        self.use_fallback_entangler: bool = bool(use_fallback_entangler)
        self.seed: int = int(seed)

        # fixed logical dimension and triad stride
        self._d_dim: int = 80
        self._triad_stride: int = 26  # floor(80/3) = 26

        # canonical projection basis C (80x80), columns c_r
        self._C: np.ndarray = self._build_canonical_C()

        # orthonormal DCT-II matrix (80x80)
        self._DCT80: np.ndarray = self._build_dct_ortho(m=self._d_dim)

        # axis coefficient frequencies (layer-only, non-trainable)
        self._alpha_Z: float = math.sqrt(2.0)
        self._alpha_X: float = (1.0 + math.sqrt(5.0)) / 2.0  # golden ratio
        self._alpha_Y: float = math.sqrt(3.0)

        # scale for axis coefficients; per-sample norm bound ensures |f| <= 1 approximately
        self._lambda_scale: float = 0.9 * self.theta_max

        # logical depth
        self._L_logic: int = int(math.ceil(self.rho * (self._d_dim / 3.0)))

        # dyadic schedule parameters
        self._delta_cycle: Tuple[int, ...] = (1, 2, 4)  # primary distances
        self._long_every: int = max(1, int(math.ceil(self._L_logic / 6.0)))  # include Δ=8 every ~L/6

        # fallback entangler parameters
        self._theta_fb: float = float(np.pi / 16.0)

    # ===================== canonical linear algebra =====================
    def _hadamard_pow2(self, n: int) -> np.ndarray:
        """Normalized Walsh-Hadamard matrix of size n (n power of two)."""
        assert n > 0 and (n & (n - 1) == 0), "n must be power of two"
        H = np.array([[1.0]], dtype=float)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        H = H / math.sqrt(n)
        return H

    def _build_canonical_C(self) -> np.ndarray:
        """Canonical 80x80 orthonormal basis via SVD of spaced H128 submatrix with sign-fix."""
        # deterministic equally spaced indices in 0..127
        S_rows = np.array([int(math.floor(j * 128.0 / 80.0)) for j in range(80)], dtype=int)
        R_cols = np.array([int(math.floor(j * 128.0 / 80.0)) for j in range(80)], dtype=int)
        H128 = self._hadamard_pow2(128)  # normalized
        C_raw = H128[np.ix_(S_rows, R_cols)] / math.sqrt(80.0)  # scaling does not change U
        U, _, _ = np.linalg.svd(C_raw, full_matrices=False)
        C = np.array(U, dtype=float)  # 80x80
        # deterministic sign convention per column
        for r in range(C.shape[1]):
            idx = int(np.argmax(np.abs(C[:, r])))
            if C[idx, r] < 0.0:
                C[:, r] *= -1.0
        return C

    def _build_dct_ortho(self, m: int) -> np.ndarray:
        """Orthonormal DCT-II matrix of size m x m."""
        C = np.zeros((m, m), dtype=float)
        C[0, :] = 1.0 / math.sqrt(m)
        factor = math.pi / float(m)
        xs = (np.arange(m) + 0.5)
        for k in range(1, m):
            C[k, :] = math.sqrt(2.0 / m) * np.cos(factor * k * xs)
        return C

    # ===================== mixers and scheduling =====================
    def _perm_and_signs(self, layer: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic permutations and sign flips from affine RNG."""
        rng = np.random.default_rng(self.seed + 7919 * (layer + 1))
        pL = rng.permutation(self._d_dim)
        pR = rng.permutation(self._d_dim)
        dL = rng.choice([-1.0, 1.0], size=self._d_dim)
        dR = rng.choice([-1.0, 1.0], size=self._d_dim)
        return pL, pR, dL, dR

    def _build_Q_layer(self, layer: int) -> np.ndarray:
        """Construct orthonormal mixer Q_ell (80x80) for this layer."""
        base = self._C if (layer % 2 == 0) else self._DCT80
        pL, pR, dL, dR = self._perm_and_signs(layer)
        Qtmp = base[:, pR] * dR[np.newaxis, :]
        Q = Qtmp[pL, :] * dL[:, np.newaxis]
        return Q

    def _schedule_index(self, layer: int, q: int) -> int:
        """Balanced deterministic affine permutation on 128, reduced mod 80."""
        # affine parameters (odd multipliers)
        odd_list = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
        a_l = odd_list[layer % len(odd_list)]
        b_l = (17 * layer + 7) % 128
        p = 31  # offset step, odd
        idx128 = (a_l * ((q + (layer * p) % 128) % 128) + b_l) % 128
        return int(idx128 % self._d_dim)

    # ===================== axis coefficients and entanglers =====================
    def _frac(self, t: float) -> float:
        return t - math.floor(t)

    def _axis_coeffs(self, layer: int) -> Tuple[float, float, float]:
        eps = self.eps_axis
        cZ = self._lambda_scale * (eps + (1.0 - 2.0 * eps) * self._frac(self._alpha_Z * (layer + 1)))
        cX = self._lambda_scale * (eps + (1.0 - 2.0 * eps) * self._frac(self._alpha_X * (layer + 1)))
        cY = self._lambda_scale * (eps + (1.0 - 2.0 * eps) * self._frac(self._alpha_Y * (layer + 1)))
        return cZ, cX, cY

    def _pairs_ring(self, distance: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2:
            return []
        pairs: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + distance) % n
            if i < j:
                pairs.append((i, j))
        return pairs

    def _apply_zz(self, theta: float, i: int, j: int) -> None:
        # exp(-i theta Z_i Z_j)
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=2.0 * theta, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_entanglers_hybrid(self, layer: int) -> None:
        if (not self.use_hybrid_dyads) or self.n_qubits < 2:
            return
        # choose distance Δ_ell
        if self._long_every > 0 and ((layer + 1) % self._long_every == 0):
            delta = 8
        else:
            delta = self._delta_cycle[layer % len(self._delta_cycle)]
        # strong layers indices (0-based)
        L = self._L_logic
        strong_set = {max(0, int(math.ceil(L / 4.0)) - 1), max(0, int(math.ceil(L / 2.0)) - 1), max(0, int(math.ceil(3 * L / 4.0)) - 1)}
        m_l = self.strong_multiplier if layer in strong_set else 1
        theta_l = float(m_l * self.theta0 / math.sqrt(1.0 + float(delta)))
        pairs = self._pairs_ring(distance=min(delta, max(1, self.n_qubits - 1)))
        if not pairs:
            return
        # Minimal hybrid: three framed variants per pair with same theta_l
        for (i, j) in pairs:
            # ZZ
            self._apply_zz(theta=theta_l, i=i, j=j)
            # H on control (i)
            qml.H(wires=i)
            self._apply_zz(theta=theta_l, i=i, j=j)
            qml.H(wires=i)
            # H on target (j)
            qml.H(wires=j)
            self._apply_zz(theta=theta_l, i=i, j=j)
            qml.H(wires=j)

    def _apply_entangler_fallback(self) -> None:
        if self.n_qubits < 2:
            return
        s = max(1, self.n_qubits // 2)
        for i in range(self.n_qubits):
            j = (i + s) % self.n_qubits
            if i < j:
                self._apply_zz(theta=self._theta_fb, i=i, j=j)

    # ===================== main feature map =====================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self._d_dim, f"Input must be length {self._d_dim}"

        # center and per-sample norm bound
        xbar = x - 0.5
        s = 1.0 / max(1.0, float(np.linalg.norm(xbar)))
        xhat = s * xbar  # ||xhat||_2 <= 1

        for layer in range(self._L_logic):
            # orthonormal mixer
            Ql = self._build_Q_layer(layer)
            y = Ql @ xhat  # (80,)

            # axis coefficients for this layer
            cZ_l, cX_l, cY_l = self._axis_coeffs(layer)

            # strictly linear single-qubit angles via canonical triads
            for q in range(self.n_qubits):
                r = self._schedule_index(layer=layer, q=q)
                rX = r
                rY = (r + self._triad_stride) % self._d_dim
                rZ = (r + 2 * self._triad_stride) % self._d_dim

                cX_vec = self._C[:, rX]
                cY_vec = self._C[:, rY]
                cZ_vec = self._C[:, rZ]

                fX = float(np.dot(cX_vec, y))
                fY = float(np.dot(cY_vec, y))
                fZ = float(np.dot(cZ_vec, y))

                thetaX = float(cX_l * fX)
                thetaY = float(cY_l * fY)
                thetaZ = float(cZ_l * fZ)

                qml.RY(phi=thetaY, wires=q)
                qml.RX(phi=thetaX, wires=q)
                qml.RZ(phi=thetaZ, wires=q)

            # two-qubit blocks
            if self.use_fallback_entangler and (layer == max(0, self._L_logic // 2)):
                self._apply_entangler_fallback()
            else:
                self._apply_entanglers_hybrid(layer)
