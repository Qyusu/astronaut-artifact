import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Tuple, List
import math


class XORTriadHDCTEC3TiltFeatureMap(BaseFeatureMap):
    """XOR‑Triad H/DCT + EC3‑Tilt (Orthogonalized, 80‑Index) Hybrid Dyadics — Coverage‑First, Linear‑Strict, Stable‑Cadence GHZ Bus.

    Deterministic, orthonormal classical mixers (even layers: H80' basis, odd layers: DCT80),
    triad index scheduling across 80 logical coordinates, strictly linear angle encoding,
    lightweight EC3 dyadic entanglers with tilt and a sparse GHZ micro-bus.

    Notes:
    - Works with any number of qubits (n_qubits >= 1). Defaults tuned for n_qubits ~ 10.
    - Input x must be length-80 with values in [0,1].
    - No measurements are performed here.
    """

    def __init__(
        self,
        n_qubits: int,
        rho: float = 1.2,  # logical depth multiplier: L_logic = ceil(rho * 80/3)
        theta0: float = np.pi / 52.0,  # base ZZ strength for EC3 entanglers
        beta: float = 0.15 * np.pi,  # GHZ bus phase coefficient
        B_bus: int = 4,  # bus cadence (every B_bus layers)
        use_bus: bool = True,  # enable/disable GHZ bus
        seed: int = 20251021,  # global deterministic seed
        theta_max: float = np.pi / 3,  # target upper bound for single-qubit rotation magnitude
        eps_axis: float = 0.12,  # axis coefficient floor for linear angles
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.rho: float = float(rho)
        self.theta0: float = float(theta0)
        self.beta: float = float(beta)
        self.B_bus: int = int(B_bus)
        self.use_bus: bool = bool(use_bus)
        self.seed: int = int(seed)
        self.theta_max: float = float(theta_max)
        self.eps_axis: float = float(eps_axis)

        # constants for 80-D logic
        self._d_dim: int = 80
        self._triad_stride: int = 26  # floor(80/3)

        # precompute orthonormal bases (80x80): H80' and DCT80
        self._H80p: np.ndarray = self._build_H80_prime(seed=self.seed)
        self._DCT80: np.ndarray = self._build_dct_ortho(m=self._d_dim)

        # deterministic axis coefficient frequencies
        self._alpha_X: float = math.sqrt(2.0)
        self._alpha_Y: float = math.sqrt(3.0)
        self._alpha_Z: float = (1.0 + math.sqrt(5.0)) / 2.0  # golden ratio

        # safe lambda scaling using per-sample norm bound (||x̂||_2 <= 1)
        self._lambda_scale: float = 0.9 * self.theta_max

        # logical depth
        self._L_logic: int = int(math.ceil(self.rho * (self._d_dim / 3.0)))

        # tilt amplitudes and frequencies (small, stable)
        self._tilt_bases: Tuple[float, float, float] = (
            0.12 * np.pi,
            0.08 * np.pi,
            0.05 * np.pi,
        )
        self._tilt_omegas: Tuple[float, float, float] = (
            0.7,
            1.1,
            1.7,
        )

    # ================ classical helpers (deterministic) ================
    def _build_dct_ortho(self, m: int) -> np.ndarray:
        """Construct an orthonormal DCT-II matrix of size m x m."""
        C = np.zeros((m, m), dtype=float)
        factor = np.pi / float(m)
        C[0, :] = 1.0 / math.sqrt(m)
        for k in range(1, m):
            C[k, :] = math.sqrt(2.0 / m) * np.cos(factor * (np.arange(m) + 0.5) * k)
        return C

    def _hadamard_pow2(self, n: int) -> np.ndarray:
        """Construct normalized Walsh-Hadamard matrix of order n (n must be power of two)."""
        assert n > 0 and (n & (n - 1) == 0), "n must be power of two"
        H = np.array([[1.0]], dtype=float)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        H = H / math.sqrt(n)
        return H

    def _build_H80_prime(self, seed: int) -> np.ndarray:
        """Build an 80x80 orthonormal matrix via subset+QR from H128 (deterministic)."""
        H128 = self._hadamard_pow2(128)
        rng = np.random.default_rng(seed)
        rows = rng.choice(128, size=self._d_dim, replace=False)
        cols = rng.choice(128, size=self._d_dim, replace=False)
        H_cand = H128[np.ix_(rows, cols)]  # 80x80
        # thin-QR -> orthonormal columns; convert to full orthonormal basis (columns)
        Q, _ = np.linalg.qr(H_cand)
        # Ensure right-handedness and determinism: flip sign of cols with negative leading element
        for j in range(Q.shape[1]):
            if Q[0, j] < 0:
                Q[:, j] *= -1.0
        return Q  # 80x80, orthonormal columns; rows form an orthonormal set too

    def _perm_and_signs(self, layer: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Generate signed permutations for both sides (deterministic)."""
        rng = np.random.default_rng(seed + 10000 * layer + 1337)
        pL = rng.permutation(self._d_dim)
        pR = rng.permutation(self._d_dim)
        dL = rng.choice([-1.0, 1.0], size=self._d_dim)
        dR = rng.choice([-1.0, 1.0], size=self._d_dim)
        return pL, pR, dL, dR

    def _build_Q_layer(self, layer: int) -> np.ndarray:
        """Construct orthonormal mixer Q_ell for this layer."""
        base = self._H80p if (layer % 2 == 0) else self._DCT80  # 80x80
        pL, pR, dL, dR = self._perm_and_signs(layer=layer, seed=self.seed)
        Qtmp = base[:, pR] * dR[np.newaxis, :]  # right multiply by P' and D'
        Q = Qtmp[pL, :] * dL[:, np.newaxis]  # left multiply by P and D
        # numerical stability: optional orthonormal re-orthogonalization (cheap, small correction)
        # Commented to save cost; Q is orthonormal by construction since base is and ops are orthogonal
        return Q

    def _schedule_index(self, layer: int, q: int) -> int:
        """Balanced deterministic row assignment r_{layer,q} in 0..79."""
        # co-prime strides w.r.t. 80 for good coverage
        return (7 * layer + 13 * q) % self._d_dim

    def _frac(self, t: float) -> float:
        return t - math.floor(t)

    def _axis_coeffs(self, layer: int) -> Tuple[float, float, float]:
        """Layer-only, non-trainable coefficients for Z, X, Y axes."""
        eps = self.eps_axis
        cZ = self._lambda_scale * (eps + (1.0 - 2.0 * eps) * self._frac(self._alpha_Z * (layer + 1)))
        cX = self._lambda_scale * (eps + (1.0 - 2.0 * eps) * self._frac(self._alpha_X * (layer + 1)))
        cY = self._lambda_scale * (eps + (1.0 - 2.0 * eps) * self._frac(self._alpha_Y * (layer + 1)))
        return cZ, cX, cY

    def _pairs_ring(self, distance: int) -> List[Tuple[int, int]]:
        """Unique undirected pairs on a ring with given distance."""
        n = self.n_qubits
        if n < 2:
            return []
        pairs = []
        for i in range(n):
            j = (i + distance) % n
            if i < j:
                pairs.append((i, j))
        return pairs

    def _apply_frame(self, k: int, i: int, j: int, inverse: bool = False) -> None:
        """Apply basis framing F_k (or its inverse) on two wires."""
        if k == 1:
            # identity frame
            return
        if k == 2:
            # X-basis via Hadamard
            if not inverse:
                qml.H(wires=i)
                qml.H(wires=j)
            else:
                qml.H(wires=i)
                qml.H(wires=j)
            return
        if k == 3:
            # Y-basis via RX(pi/2)
            if not inverse:
                qml.RX(phi=np.pi / 2.0, wires=i)
                qml.RX(phi=np.pi / 2.0, wires=j)
            else:
                qml.RX(phi=-np.pi / 2.0, wires=i)
                qml.RX(phi=-np.pi / 2.0, wires=j)
            return

    def _apply_tilt(self, phi: float, i: int, j: int, inverse: bool = False) -> None:
        """Apply tilt T_k(phi) = RY(phi) on both qubits (or inverse)."""
        angle = -phi if inverse else phi
        qml.RY(phi=angle, wires=i)
        qml.RY(phi=angle, wires=j)

    def _apply_zz(self, theta: float, i: int, j: int) -> None:
        """Apply exp(-i theta Z_i Z_j) using two CNOTs and an RZ on target."""
        # Implements IsingZZ(2*theta): CNOT-RZ(2θ)-CNOT
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=2.0 * theta, wires=j)
        qml.CNOT(wires=[i, j])

    def _entangler_ec3(self, layer: int) -> None:
        """Apply EC3-tilt dyadic blocks for this layer over distances {1, Δ1}."""
        if self.n_qubits < 2:
            return
        # distance schedule
        maxpow = int(math.floor(math.log2(max(1, self.n_qubits // 2)))) if self.n_qubits >= 4 else 0
        t = layer % (maxpow + 1) if maxpow >= 0 else 0
        delta_list = [1]
        delta_list.append(1 if t <= 0 else (2 ** t))

        for delta in delta_list:
            theta_delta = 0.5 * self.theta0 / math.sqrt(1.0 + float(delta))
            pairs = self._pairs_ring(distance=delta)
            if not pairs:
                continue
            for k in (1, 2, 3):
                # tilt schedule
                phi_k = self._tilt_bases[k - 1] * (0.5 + 0.5 * math.sin(self._tilt_omegas[k - 1] * (layer + 1)))
                for (i, j) in pairs:
                    # T_k(phi) F_k ZZ F_k^† T_k(-phi)
                    self._apply_tilt(phi=phi_k, i=i, j=j, inverse=False)
                    self._apply_frame(k=k, i=i, j=j, inverse=False)
                    self._apply_zz(theta=theta_delta, i=i, j=j)
                    self._apply_frame(k=k, i=i, j=j, inverse=True)
                    self._apply_tilt(phi=phi_k, i=i, j=j, inverse=True)

    def _ghz_bus(self, layer: int, xhat: np.ndarray) -> None:
        """Apply sparse GHZ micro-bus with H RZ(β <v_bus, xhat>) H on the root and uncompute."""
        if (not self.use_bus) or self.n_qubits < 3:
            return
        if ((layer + 1) % self.B_bus) != 0:
            return
        # rotating triplet
        start = ((layer // self.B_bus) * 3) % self.n_qubits
        w0 = start
        w1 = (start + 1) % self.n_qubits
        w2 = (start + 2) % self.n_qubits
        trip = (w0, w1, w2)
        # deterministic bus vector
        r_bus = (11 * layer + 7) % self._d_dim
        v_bus = self._H80p[:, r_bus]  # column r_bus (orthonormal)
        phi = float(self.beta * float(np.dot(v_bus, xhat)))
        # GHZ prepare
        qml.H(wires=w0)
        qml.CNOT(wires=[w0, w1])
        qml.CNOT(wires=[w0, w2])
        # bus kick on root
        qml.H(wires=w0)
        qml.RZ(phi=phi, wires=w0)
        qml.H(wires=w0)
        # uncompute GHZ
        qml.CNOT(wires=[w0, w2])
        qml.CNOT(wires=[w0, w1])
        qml.H(wires=w0)

    # ================ main feature map ================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Preprocess and scale: x in [0,1], center and per-sample norm bound
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self._d_dim, f"Input must be length {self._d_dim}"
        xbar = x - 0.5
        s = 1.0 / max(1.0, float(np.linalg.norm(xbar)))
        xhat = s * xbar  # ||xhat||_2 <= 1

        # Logical layers
        for layer in range(self._L_logic):
            # Orthonormal mixer
            Ql = self._build_Q_layer(layer=layer)  # 80x80
            y = Ql @ xhat  # transformed features (80,)

            # Axis coefficients (layer-only)
            cZ_l, cX_l, cY_l = self._axis_coeffs(layer=layer)

            # Single-qubit linear angles (triad scheduling)
            for q in range(self.n_qubits):
                r = self._schedule_index(layer=layer, q=q)
                rX = r
                rY = (r + self._triad_stride) % self._d_dim
                rZ = (r + 2 * self._triad_stride) % self._d_dim

                # basis rows from H80' (use rows for logical coordinates)
                cX_vec = self._H80p[rX, :]
                cY_vec = self._H80p[rY, :]
                cZ_vec = self._H80p[rZ, :]

                fX = float(np.dot(cX_vec, y))
                fY = float(np.dot(cY_vec, y))
                fZ = float(np.dot(cZ_vec, y))

                thetaX = float(cX_l * fX)
                thetaY = float(cY_l * fY)
                thetaZ = float(cZ_l * fZ)

                # Apply strict linear single-qubit rotations
                qml.RY(phi=thetaY, wires=q)
                qml.RX(phi=thetaX, wires=q)
                qml.RZ(phi=thetaZ, wires=q)

            # Sparse GHZ bus (uncomputed)
            self._ghz_bus(layer=layer, xhat=xhat)

            # EC3-tilt dyadic entanglers
            self._entangler_ec3(layer=layer)
