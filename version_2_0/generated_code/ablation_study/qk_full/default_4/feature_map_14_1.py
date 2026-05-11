import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import hashlib
import pennylane as qml
from typing import Optional


class IDAX2AxisProPolarMinimaxLatinPPFeatureMap(BaseFeatureMap):
    """IDAX-2Axis-ProPolar-MinimaxLatin++ feature map.

    Deterministic, non-trainable, two-axis (Z/Y) linear embedding with ring entanglers,
    canonical packing of 80 PCA features onto arbitrary number of qubits, and an
    orthogonal codebook obtained via a Procrustes step from a truncated Walsh-Hadamard block.

    Args:
        n_qubits (int): number of qubits
        alpha_z (float, optional): scaling for Z-axis rotation angles. Default: pi/2
        alpha_y (float, optional): scaling for Y-axis rotation angles. Default: pi/3
        entangler_angle (float, optional): IsingZZ ring entangler angle. Default: pi/4
        mask_type (str, optional): mask type in {"legendre", "prng"}. Default: "legendre"
        layer_flip (bool, optional): alternate mask sign per layer to diversify rows. Default: True
        use_procrustes (bool, optional): if True, orthonormalize via Procrustes. Default: True
        scale_s (float or None, optional): preprocessing scale s in x_c=(x-0.5)/s.
            If None, set to sqrt(80)/2 to guarantee ||x_c||_2 <= 1 for x in [0,1]^80. Default: None

    Notes:
        - Canonical packing: index i(ell, q) = (ell * Q + q) % 80 with L = ceil(80 / Q).
        - Z-layer: RX(pi/2) -> ring IsingZZ(pi/4) -> RZ(theta_z) -> H on all qubits.
        - Y-layer: RY(pi/2) -> ring IsingZZ(pi/4) -> RY(theta_y) -> H on all qubits.
        - No measurements are performed here; this circuit is intended for kernel methods.
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_z: float = float(np.pi / 2),
        alpha_y: float = float(np.pi / 3),
        entangler_angle: float = float(np.pi / 4),
        mask_type: str = "legendre",
        layer_flip: bool = True,
        use_procrustes: bool = True,
        scale_s: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.entangler_angle: float = float(entangler_angle)
        self.mask_type: str = str(mask_type).lower()
        self.layer_flip: bool = bool(layer_flip)
        self.use_procrustes: bool = bool(use_procrustes)
        self.scale_s: float = (
            float(scale_s) if scale_s is not None else math.sqrt(80.0) / 2.0
        )

        # prepare deterministic orthogonal bases W (Z-axis) and V (Y-axis)
        self.W, self.V = self._prepare_bases(use_procrustes=self.use_procrustes)
        # prepare deterministic mask of length 80 with entries in {+1, -1}
        self.mask: np.ndarray = self._prepare_mask(mask_type=self.mask_type)

    # --------------------------- helpers (classical) ---------------------------
    def _walsh_hadamard(self, n: int) -> np.ndarray:
        """Generate normalized Walsh-Hadamard matrix of order n (n must be a power of 2)."""
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H / math.sqrt(n)

    def _prepare_bases(self, use_procrustes: bool) -> tuple:
        """Construct W, V in R^{80x80} deterministically from a truncated H_128 block.

        Returns:
            (W, V): both 80x80. If use_procrustes, W=U V^T and V = V (right singular vectors)
            from SVD(W0); else W0 is used for both.
        """
        H128 = self._walsh_hadamard(128)  # 128x128
        # canonical 80x80 top-left block (deterministic)
        W0 = H128[:80, :80].copy()
        if use_procrustes:
            U, _, Vh = np.linalg.svd(W0, full_matrices=True)
            W = U @ Vh  # nearest orthonormal (Procrustes)
            V = Vh.T    # right singular vectors
        else:
            W = W0
            V = W0
        return W.astype(float), V.astype(float)

    def _legendre_mask(self, length: int = 80, prime: int = 83) -> np.ndarray:
        """Deterministic Legendre-symbol mask using a prime >= length (default p=83).
        m_j = +1 if j+1 is a quadratic residue mod p else -1. j runs 0..length-1.
        """
        m = np.empty(length, dtype=float)
        p = int(prime)
        for j in range(length):
            a = (j + 1) % p
            # Euler's criterion: a^{(p-1)/2} mod p in {1, p-1}
            val = pow(a, (p - 1) // 2, p)
            m[j] = 1.0 if val == 1 else -1.0
        return m

    def _prng_mask(self, length: int = 80, salt: str = "IDAX_MASK_V1") -> np.ndarray:
        """Deterministic PRNG mask via SHA256(salt||j), LSB bit to +/-1."""
        m = np.empty(length, dtype=float)
        for j in range(length):
            h = hashlib.sha256((salt + str(j)).encode("utf-8")).digest()
            lsb = h[-1] & 1
            m[j] = 1.0 if lsb == 0 else -1.0
        return m

    def _prepare_mask(self, mask_type: str) -> np.ndarray:
        mt = mask_type.lower()
        if mt == "legendre":
            m = self._legendre_mask(length=80, prime=83)
        elif mt == "prng":
            m = self._prng_mask(length=80, salt="IDAX_MASK_V1")
        else:
            # fallback to deterministic Legendre
            m = self._legendre_mask(length=80, prime=83)
        return m.astype(float)

    # --------------------------- quantum feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = int(self.n_qubits)
        L = int(math.ceil(80.0 / max(1, Q)))

        # preprocess x deterministically: x_c = (x - 0.5) / s, s chosen so ||x_c||_2 <= 1
        xc = np.asarray(x, dtype=float).reshape(-1)
        if xc.shape[0] != 80:
            raise ValueError(f"Expected input of length 80, got {xc.shape[0]}")
        xc = (xc - 0.5) / self.scale_s

        # per-layer processing
        for ell in range(L):
            # shared layer mask D^(ell)
            if self.layer_flip and (ell % 2 == 1):
                d = -self.mask
            else:
                d = self.mask

            # compute per-qubit angles for this layer (canonical packing)
            theta_z = np.empty(Q, dtype=float)
            theta_y = np.empty(Q, dtype=float)
            for q in range(Q):
                idx = (ell * Q + q) % 80
                vz = self.W[idx, :] * d  # row vector for Z-axis
                vy = self.V[idx, :] * d  # row vector for Y-axis
                theta_z[q] = self.alpha_z * float(np.dot(vz, xc))
                theta_y[q] = self.alpha_y * float(np.dot(vy, xc))

            # Z-axis unitary block
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)
            for q in range(Q):
                qml.IsingZZ(phi=self.entangler_angle, wires=[q, (q + 1) % Q])
            for q in range(Q):
                qml.RZ(phi=float(theta_z[q]), wires=q)
            for q in range(Q):
                qml.Hadamard(wires=q)

            # Y-axis unitary block
            for q in range(Q):
                qml.RY(phi=float(np.pi / 2.0), wires=q)
            for q in range(Q):
                qml.IsingZZ(phi=self.entangler_angle, wires=[q, (q + 1) % Q])
            for q in range(Q):
                qml.RY(phi=float(theta_y[q]), wires=q)
            for q in range(Q):
                qml.Hadamard(wires=q)
