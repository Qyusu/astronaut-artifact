import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import hashlib
import pennylane as qml
from typing import Optional, Tuple


class IDAX2AxisPermLatinAnalyticPPFeatureMap(BaseFeatureMap):
    """IDAX-2Axis-PermLatin-Analytic++ feature map.

    Two-axis (Z/Y) linear embeddings with ring IsingZZ entanglers, using a deterministic
    permutation/Latin schedule to pack 80 PCA features onto an arbitrary number of qubits.
    Rows for linear encoders are constructed from a truncated Walsh-Hadamard block and
    optionally orthonormalized via a Procrustes step for numerical stability.

    Args:
        n_qubits (int): number of qubits.
        alpha_z (float, optional): scaling for Z-axis rotation angles. Default: pi/2.
        alpha_y (float, optional): scaling for Y-axis rotation angles. Default: pi/3.
        entangler_angle (float, optional): IsingZZ ring entangler strength. Default: pi/4.
        schedule (str, optional): index scheduling in {"perm_canonical", "latin_coprime"}.
            - perm_canonical: i(ell,q) = perm[(ell*Q + q) % 80]
            - latin_coprime:  i(ell,q) = (ell + q*latin_stride) % 80
            Default: "perm_canonical".
        latin_stride (int, optional): stride for latin_coprime schedule; adjusted to be coprime
            with 80 if needed. Default: 33.
        use_permutation (bool, optional): enable deterministic permutation for perm_canonical.
            Default: True.
        use_procrustes (bool, optional): orthonormalize encoder bases via Procrustes. Default: True.
        scale_s (float or None, optional): preprocessing scale s in x_c=(x-0.5)/s.
            If None, set to sqrt(80)/2 to guarantee ||x_c||_2 <= 1 for x in [0,1]^80. Default: None.
        sign_mask (str, optional): optional sign mask over 80 dims in {"none","legendre","prng"}.
            Default: "none".

    Notes:
        - This method builds the circuit only; no measurements are performed.
        - Q-agnostic design: works for any n_qubits; L = ceil(80 / Q).
        - Default parameters chosen for high accuracy on noiseless simulators (e.g., Q=10).
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_z: float = float(np.pi / 2),
        alpha_y: float = float(np.pi / 3),
        entangler_angle: float = float(np.pi / 4),
        schedule: str = "perm_canonical",
        latin_stride: int = 33,
        use_permutation: bool = True,
        use_procrustes: bool = True,
        scale_s: Optional[float] = None,
        sign_mask: str = "none",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.entangler_angle: float = float(entangler_angle)
        self.schedule: str = str(schedule).lower()
        self.latin_stride: int = int(latin_stride)
        self.use_permutation: bool = bool(use_permutation)
        self.use_procrustes: bool = bool(use_procrustes)
        self.scale_s: float = (
            float(scale_s) if scale_s is not None else math.sqrt(80.0) / 2.0
        )
        self.sign_mask: str = str(sign_mask).lower()

        # deterministic bases for Z and Y axes (80x80)
        self.W, self.V = self._prepare_bases(use_procrustes=self.use_procrustes)
        # optional sign mask over features
        self.mask_vec: np.ndarray = self._prepare_mask(self.sign_mask)
        # schedule helpers
        self.perm: np.ndarray = self._make_perm() if self.use_permutation else np.arange(80)
        self.latin_stride = self._coprime_with_80(self.latin_stride)

    # --------------------------- helpers (classical) ---------------------------
    def _walsh_hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H / math.sqrt(n)

    def _prepare_bases(self, use_procrustes: bool) -> Tuple[np.ndarray, np.ndarray]:
        """Construct W, V in R^{80x80} deterministically from a truncated H_128 block.
        If use_procrustes: W = U V^T (polar of W0), V = right singular vectors of W0.
        Else: W = V = W0.
        """
        H128 = self._walsh_hadamard(128)
        W0 = H128[:80, :80].copy()
        if use_procrustes:
            U, _, Vh = np.linalg.svd(W0, full_matrices=True)
            W = U @ Vh
            V = Vh.T
        else:
            W = W0
            V = W0
        return W.astype(float), V.astype(float)

    def _prepare_mask(self, kind: str) -> np.ndarray:
        if kind == "legendre":
            # prime >= 80; use p=83
            p = 83
            m = np.empty(80, dtype=float)
            for j in range(80):
                a = (j + 1) % p
                val = pow(a, (p - 1) // 2, p)
                m[j] = 1.0 if val == 1 else -1.0
            return m
        if kind == "prng":
            salt = "IDAX_MASK_V2"
            m = np.empty(80, dtype=float)
            for j in range(80):
                h = hashlib.sha256((salt + str(j)).encode("utf-8")).digest()
                m[j] = 1.0 if (h[-1] & 1) == 0 else -1.0
            return m
        # none / fallback
        return np.ones(80, dtype=float)

    def _make_perm(self, salt: str = "IDAX_PERM_V1") -> np.ndarray:
        """Deterministic permutation of 0..79 via SHA256 sorting."""
        keys = []
        for j in range(80):
            keys.append((j, hashlib.sha256((salt + str(j)).encode("utf-8")).digest()))
        # sort by bytes lexicographically
        keys.sort(key=lambda t: t[1])
        return np.array([k[0] for k in keys], dtype=int)

    def _coprime_with_80(self, s: int) -> int:
        s = int(s) % 80
        if s == 0:
            s = 1
        # adjust upward to nearest coprime with 80
        def gcd(a: int, b: int) -> int:
            while b:
                a, b = b, a % b
            return a
        while gcd(s, 80) != 1:
            s = (s + 1) % 80 or 1
        return s

    def _index_for(self, ell: int, q: int, Q: int) -> int:
        if self.schedule == "latin_coprime":
            return int((ell + q * self.latin_stride) % 80)
        # default: permuted canonical packing
        base = (ell * Q + q) % 80
        return int(self.perm[base])

    # --------------------------- quantum feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        if Q <= 0:
            return
        L = int(math.ceil(80.0 / float(Q)))

        # preprocess: x_c = (x - 0.5) / s
        xc = np.asarray(x, dtype=float).reshape(-1)
        if xc.shape[0] != 80:
            raise ValueError(f"Expected input of length 80, got {xc.shape[0]}")
        xc = (xc - 0.5) / self.scale_s

        # precompute masked encoders
        d = self.mask_vec  # shape (80,)
        # layer loop
        for ell in range(L):
            # per-qubit angles from deterministic schedule
            theta_z = np.empty(Q, dtype=float)
            theta_y = np.empty(Q, dtype=float)
            for q in range(Q):
                idx = self._index_for(ell=ell, q=q, Q=Q)
                vz = self.W[idx, :] * d
                vy = self.V[idx, :] * d
                theta_z[q] = self.alpha_z * float(np.dot(vz, xc))
                theta_y[q] = self.alpha_y * float(np.dot(vy, xc))

            # Z-axis unitary block
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=self.entangler_angle, wires=[q, (q + 1) % Q])
            for q in range(Q):
                qml.RZ(phi=float(theta_z[q]), wires=q)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Y-axis unitary block
            for q in range(Q):
                qml.RY(phi=float(np.pi / 2.0), wires=q)
            if Q > 1:
                for q in range(Q):
                    qml.IsingZZ(phi=self.entangler_angle, wires=[q, (q + 1) % Q])
            for q in range(Q):
                qml.RY(phi=float(theta_y[q]), wires=q)
            for q in range(Q):
                qml.Hadamard(wires=q)
