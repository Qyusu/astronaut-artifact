import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List


class DADSRS128FeatureMap(BaseFeatureMap):
    """DA-DS-RS128 feature map.

    Dual-Axis Difference-Set Masks with 128-Row Orthonormal Tiling and
    Rudin–Shapiro Ring Micro-Modulation.

    Args:
        n_qubits (int): number of qubits (Q).
        depth (int, optional): number of layers L. Defaults to 12.
        epsilon (float, optional): RS micro-modulation strength. Defaults to 0.06.
        h (int, optional): balanced scheduling multiplier (gcd(h,80)=1). Defaults to 3.
        v (int, optional): difference-set sequence length (>=80). Defaults to 127.
        sigma (int, optional): DS shift increment (gcd(sigma,v)=1). Defaults to 5.
        zeta0 (float, optional): base ZZ entangler strength. Defaults to np.pi/4.
        use_permutation (bool, optional): enable per-layer P(ℓ) permutation. Defaults to True.

    Note:
        - Input x must be shape (80,), values in [0,1].
        - No measurements are applied in this feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 12,
        epsilon: float = 0.06,
        h: int = 3,
        v: int = 127,
        sigma: int = 5,
        zeta0: float = np.pi / 4,
        use_permutation: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.epsilon: float = float(epsilon)
        self.h: int = int(h)
        self.v: int = int(v)
        self.sigma: int = int(sigma)
        self.zeta0: float = float(zeta0)
        self.use_perm: bool = bool(use_permutation)

        # fixed normalization constants (conservative)
        self.gamma_z: float = 0.08
        self.gamma_y: float = 0.18
        # golden-angle dithers (amplitudes chosen so s_z in [0.7,1.3], s_y in [0.8,1.2])
        self.sz_amp: float = 0.30
        self.sy_amp: float = 0.20
        self.tau_golden: float = (np.sqrt(5.0) - 1.0) / 2.0

        # scheduling constants
        self.num_features: int = 80
        self.C_cover: int = int(np.ceil(self.num_features / max(1, self.n_qubits)))

        # ensure coprimality conditions used by construction
        if np.gcd(self.h, self.num_features) != 1:
            # pick the smallest h' in {1..79} coprime to 80 if default is invalid
            for cand in range(1, self.num_features):
                if np.gcd(cand, self.num_features) == 1:
                    self.h = cand
                    break
        if np.gcd(self.sigma, self.v) != 1:
            # pick the smallest sigma' < v and coprime to v
            for cand in range(1, self.v):
                if np.gcd(cand, self.v) == 1:
                    self.sigma = cand
                    break
        if self.v < self.num_features:
            # minimal valid length
            self.v = self.num_features

        # precompute orthonormal codebooks W (Walsh polar factor) and V (orthonormal DCT-II)
        self.W: np.ndarray = self._build_W_polar()
        self.V: np.ndarray = self._build_dct2(self.num_features)

        # deterministic difference-set sequence m in {+1,-1}^v (Legendre over prime-like v if possible)
        self.m: np.ndarray = self._build_legendre_sequence(self.v)

        # precompute RS sequence signs r_ell in {+1,-1} for layers (rudin-shapiro)
        self.rs_seq: List[int] = [self._rudin_shapiro_sign(ell) for ell in range(self.depth)]

        # bit width for permutations
        self.bit_width: int = max(1, int(np.ceil(np.log2(max(1, self.n_qubits)))))

    # ---------------------- helpers: linear algebra codebooks ----------------------
    def _bit_reverse(self, x: int, width: int) -> int:
        y = 0
        for _ in range(width):
            y = (y << 1) | (x & 1)
            x >>= 1
        return y

    def _hadamard(self, n: int) -> np.ndarray:
        # Sylvester-type Hadamard (n must be power of two)
        H = np.array([[1.0]])
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_W_polar(self) -> np.ndarray:
        # 128x128 Hadamard, select 80x80 submatrix using bit-reversal indices
        H128 = self._hadamard(128)
        indices = [self._bit_reverse(i, 7) for i in range(self.num_features)]
        R = H128[np.ix_(indices, indices)]  # 80x80 in {+1,-1}
        # SVD and polar factor Qp = U V^T (nearest orthogonal to R)
        U, _, Vt = np.linalg.svd(R, full_matrices=False)
        Qp = U @ Vt
        # deterministic column sign convention for reproducibility
        for j in range(Qp.shape[1]):
            col = Qp[:, j]
            idx = int(np.argmax(np.abs(col)))
            sgn = 1.0 if col[idx] >= 0.0 else -1.0
            if sgn < 0.0:
                Qp[:, j] = -Qp[:, j]
        return Qp

    def _build_dct2(self, n: int) -> np.ndarray:
        # Orthonormal DCT-II basis matrix V (n x n)
        V = np.zeros((n, n), dtype=float)
        factor0 = np.sqrt(1.0 / n)
        factor = np.sqrt(2.0 / n)
        for k in range(n):
            alpha = factor0 if k == 0 else factor
            for j in range(n):
                V[k, j] = alpha * np.cos(np.pi * (j + 0.5) * k / n)
        # rows are orthonormal; we will use row k as v_k
        return V

    # ------------------------- helpers: sequences and masks ------------------------
    def _build_legendre_sequence(self, v: int) -> np.ndarray:
        # Deterministic DS-like ±1 sequence via Legendre symbol mod prime p
        # If v is not prime, this still yields a periodic pattern; ensure gcd(sigma, v)=1.
        # m[0] = +1 by convention.
        m = np.empty(v, dtype=float)
        m[0] = 1.0
        # try treating v as prime; for composite v, pow(j, (v-1)//2, v) may not be valid.
        # We fallback to a simple multiplicative generator on composite v.
        def legendre(j: int, p: int) -> int:
            # returns +1 or -1 for j in [1..p-1]
            r = pow(j % p, (p - 1) // 2, p)
            return +1 if r == 1 else -1

        is_prime = True
        if v <= 3:
            is_prime = True
        else:
            for d in range(2, int(np.sqrt(v)) + 1):
                if v % d == 0:
                    is_prime = False
                    break
        if is_prime:
            p = v
            for j in range(1, v):
                m[j] = float(legendre(j, p))
        else:
            # composite: use a safe multiplicative generator modulo v if possible
            # pick a base g coprime to v and set m[j] = sign(sin(2*pi*g*j/v)) as deterministic ±1
            # ensures balanced ±1 coverage
            g = 1
            for cand in range(2, v):
                if np.gcd(cand, v) == 1:
                    g = cand
                    break
            for j in range(1, v):
                val = np.sin(2.0 * np.pi * g * j / v)
                m[j] = 1.0 if val >= 0.0 else -1.0
        return m

    def _rudin_shapiro_sign(self, n: int) -> int:
        # r_n = (-1)^{popcount(n & (n>>1))}
        x = n & (n >> 1)
        # count bits
        cnt = 0
        while x:
            x &= x - 1
            cnt += 1
        return +1 if (cnt % 2 == 0) else -1

    def _layer_perm(self, layer: int) -> List[int]:
        # P(ℓ): permutation by sorting keys = bitrev(i) XOR s, with s=ℓ mod 2^bit_width
        if not self.use_perm or self.n_qubits <= 1:
            return list(range(self.n_qubits))
        s = layer % (1 << self.bit_width)
        keys = [self._bit_reverse(i, self.bit_width) ^ s for i in range(self.n_qubits)]
        # stable argsort to get a permutation
        return list(np.argsort(keys, kind="stable"))

    def _sz(self, layer: int) -> float:
        # s_z(layer) in [1-sz_amp, 1+sz_amp]
        frac = self.tau_golden * layer - np.floor(self.tau_golden * layer)
        return 1.0 + self.sz_amp * (2.0 * frac - 1.0)

    def _sy(self, layer: int) -> float:
        # s_y(layer) in [1-sy_amp, 1+sy_amp]
        frac = self.tau_golden * (layer + 0.5) - np.floor(self.tau_golden * (layer + 0.5))
        return 1.0 + self.sy_amp * (2.0 * frac - 1.0)

    # -------------------------------- feature map ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DA-DS-RS128 feature map.
        The input data is a single sample x in R^{80} within [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return
        # center data to x_c in [-0.5, 0.5]
        x_c = np.asarray(x, dtype=float).reshape(-1)[: self.num_features] - 0.5

        for ell in range(self.depth):
            # build per-layer mask D^(ell) using difference-set sequence m
            tau = (ell * self.sigma) % self.v
            c_vec = np.array([self.m[(j + tau) % self.v] for j in range(self.num_features)], dtype=float)
            x_mask = x_c * c_vec  # element-wise masking

            # choose axis and angle scaling
            if ell % 2 == 0:
                # Z-axis layer
                base = self.W
                s_axis = self._sz(ell)
                angle_scale = 2.0 * np.pi * s_axis * self.gamma_z
                gate_rot = "RZ"
            else:
                # Y-axis layer
                base = self.V
                s_axis = self._sy(ell)
                angle_scale = np.pi * s_axis * self.gamma_y
                gate_rot = "RY"

            # permutation for assigning rows to physical qubits
            perm = self._layer_perm(ell)
            t = ell // 2  # time group index for balanced scheduling

            # rightmost of layer: apply H^⊗Q
            for w in range(Q):
                qml.Hadamard(wires=w)

            # local data-dependent rotations G_q
            for q in range(Q):
                k = t * Q + q
                i = (k * self.h) % self.num_features  # row index in 0..79
                dot_val = float(base[i, :] @ x_mask)
                theta = angle_scale * dot_val
                wire = int(perm[q])
                if gate_rot == "RZ":
                    qml.RZ(phi=theta, wires=wire)
                else:
                    qml.RY(phi=theta, wires=wire)

            # ring ZZ entanglers with Rudin–Shapiro modulation
            zeta = self.zeta0 * (1.0 + self.epsilon * float(self.rs_seq[ell]))
            if Q >= 2:
                for q in range(Q):
                    q_next = (q + 1) % Q
                    # IsingZZ implements exp(-i * theta/2 * Z⊗Z)
                    qml.IsingZZ(phi=-2.0 * zeta, wires=[q, q_next])

            # final single-qubit Rx(pi/2)
            for w in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=w)
