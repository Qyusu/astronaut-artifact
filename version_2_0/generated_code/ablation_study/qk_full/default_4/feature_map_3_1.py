import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, Dict


class EIDAXEchoChirpFeatureMap(BaseFeatureMap):
    """EIDAX–EchoChirp feature map (Q-agnostic, perturbatively validated).

    Implements the U(x) = ∏_m (U_E,m(x) U_F,m(x)) structure described in the idea, with:
      - Per-pair forward fragment: H^{⊗Q} → ⊗ RZ(θ^z) → ⊗ RY(θ^y) → ZZ-ring(ζ) → ⊗ RX(π/2)
      - Echo fragment:        H^{⊗Q} → ⊗ RZ(-θ^z) → ⊗ RY(-θ^y) → ZZ-ring(ζ') → ⊗ RX(π/2)

    Angles are linear in centered input x_c, with deterministic Walsh codebooks and chirps.

    Default hyperparameters correspond to the conservative (perturbative) set.

    Args:
        n_qubits (int): number of qubits
        s_z (float, optional): Z-encoding strength (EIDAX convention). Default 0.07.
        s_y (float, optional): Y-encoding strength. Default 0.14.
        zeta (float, optional): ZZ ring coupling for forward fragment. Default π/4.
        zeta_echo (Optional[float], optional): ZZ ring coupling for echo; if None, equals zeta.
        chirp_family (str, optional): 'pm1' for ±1 chirp, 'cos' for smooth cosine chirp. Default 'pm1'.
        chirp_asym (float, optional): echo chirp asymmetry ε_c in [0,1]; 0 means symmetric. Default 0.0.
    """

    def __init__(
        self,
        n_qubits: int,
        s_z: float = 0.07,
        s_y: float = 0.14,
        zeta: float = np.pi / 4,
        zeta_echo: Optional[float] = None,
        chirp_family: str = "pm1",
        chirp_asym: float = 0.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.s_z: float = float(s_z)
        self.s_y: float = float(s_y)
        self.zeta: float = float(zeta)
        self.zeta_echo: float = float(zeta if zeta_echo is None else zeta_echo)
        self.chirp_family: str = str(chirp_family)
        # clip asymmetry into [0,1] to remain well-defined
        self.chirp_asym: float = float(np.clip(chirp_asym, 0.0, 1.0))

        # internal cache for deterministic codebooks per input length M
        self._codebook_cache: Dict[int, np.ndarray] = {}

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the EIDAX–EchoChirp feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare centered data
        x = np.asarray(x, dtype=float).ravel()
        M: int = int(x.shape[0])
        if M <= 0:
            return
        x_c: np.ndarray = x - 0.5

        # get deterministic Walsh codebook rows for current M and number of qubits
        W = self._get_walsh_codebook(M)  # shape (Q, M)
        V = W  # as per idea, use same codebook for Z and Y encodings

        # precompute linear maps (W @ input) efficiently per pair after chirp
        for m in range(M):
            # chirp for forward and echo (deterministic sequences)
            c_fwd = self._chirp_sequence(M=M, m=m, family=self.chirp_family)
            if self.chirp_asym == 0.0:
                c_echo = c_fwd
            else:
                # controlled asymmetry: echo chirp blends towards a smooth constant taper
                c_echo = (1.0 - self.chirp_asym) * c_fwd + self.chirp_asym * np.ones_like(c_fwd)

            # apply chirp by right multiplication (equivalent to elementwise scaling of columns)
            x_fwd = x_c * c_fwd
            x_ech = x_c * c_echo

            # per-qubit angles (EIDAX convention)
            # θ^z_q = 2π s_z <w_q, x_c*chirp>, θ^y_q = π s_y <v_q, x_c*chirp>
            theta_z = (2.0 * np.pi * self.s_z) * (W @ x_fwd)  # shape (Q,)
            theta_y = (np.pi * self.s_y) * (V @ x_fwd)
            theta_z_e = (2.0 * np.pi * self.s_z) * (W @ x_ech)
            theta_y_e = (np.pi * self.s_y) * (V @ x_ech)

            # Forward fragment U_F
            for q in range(self.n_qubits):
                qml.H(wires=q)
            for q in range(self.n_qubits):
                qml.RZ(phi=float(theta_z[q]), wires=q)
            for q in range(self.n_qubits):
                qml.RY(phi=float(theta_y[q]), wires=q)
            self._ring_zz(phi=2.0 * self.zeta)
            for q in range(self.n_qubits):
                qml.RX(phi=np.pi / 2.0, wires=q)

            # Echo fragment U_E (sign-flipped angles; possible chirp asymmetry)
            for q in range(self.n_qubits):
                qml.H(wires=q)
            for q in range(self.n_qubits):
                qml.RZ(phi=float(-theta_z_e[q]), wires=q)
            for q in range(self.n_qubits):
                qml.RY(phi=float(-theta_y_e[q]), wires=q)
            self._ring_zz(phi=2.0 * self.zeta_echo)
            for q in range(self.n_qubits):
                qml.RX(phi=np.pi / 2.0, wires=q)

    # -------------------- helpers --------------------
    def _ring_zz(self, phi: float) -> None:
        """Apply ZZ ring entangling layer with IsingZZ(phi) on a ring."""
        Q = self.n_qubits
        if Q <= 1:
            return
        for i in range(Q):
            j = (i + 1) % Q
            qml.IsingZZ(phi=phi, wires=[i, j])

    def _get_walsh_codebook(self, M: int) -> np.ndarray:
        """Return a (Q,M) deterministic Walsh-like codebook with unit-norm rows.
        Construction:
          - Build Sylvester-Hadamard H_L with L = next power of two ≥ M
          - Select Q non-DC rows evenly spaced (skip row 0) to avoid all-ones
          - Truncate to first M columns
          - Row-normalize to L2 norm 1
        """
        if M in self._codebook_cache:
            return self._codebook_cache[M]

        L = 1
        while L < M:
            L <<= 1
        H = self._hadamard_sylvester(L)  # (L,L) entries in {+1, -1}

        # select Q rows (skip DC row 0)
        Q = self.n_qubits
        if Q >= L:
            # if Q too large, wrap but avoid selecting row 0 repeatedly
            base_indices = ((np.arange(Q) + 1) % L)
            base_indices[base_indices == 0] = 1
        else:
            base_indices = np.linspace(1, L - 1, num=Q, endpoint=True).astype(int)
        W = H[base_indices, :M].astype(float)

        # L2 row-normalization to 1
        row_norms = np.linalg.norm(W, axis=1, keepdims=True)
        row_norms[row_norms == 0.0] = 1.0
        W /= row_norms

        self._codebook_cache[M] = W
        return W

    @staticmethod
    def _hadamard_sylvester(L: int) -> np.ndarray:
        """Construct a Sylvester-Hadamard matrix of size L (power of two).
        Entries are ±1; H_1 = [1], H_{2n} = [[H_n, H_n],[H_n, -H_n]].
        """
        if L < 1 or (L & (L - 1)) != 0:
            # default to 1x1 if not power of two
            return np.array([[1]], dtype=int)
        H = np.array([[1]], dtype=int)
        k = 1
        while k < L:
            H = np.block([[H, H], [H, -H]])
            k <<= 1
        return H

    @staticmethod
    def _alphabeta(m: int, M: int) -> Tuple[float, float]:
        """Deterministic (α_m, β_m) in [0, 0.25) based on incommensurate rotations."""
        phi1 = 0.6180339887498949  # golden ratio fraction
        phi2 = 0.7548776662466927  # another irrational-related fraction
        alpha = ((m + 1) * phi1) % 1.0
        beta = ((m + 1) * phi2) % 1.0
        scale = 0.25
        return alpha * scale, beta * scale

    def _chirp_sequence(self, M: int, m: int, family: str = "pm1") -> np.ndarray:
        """Generate chirp c^{(m)} of length M.
        c_j = sign(cos(2π(α_m j + β_m j^2 / M))) for 'pm1'; or cos(...) for 'cos'.
        """
        alpha, beta = self._alphabeta(m, M)
        j = np.arange(M, dtype=float)
        phase = 2.0 * np.pi * (alpha * j + beta * (j * j) / float(M))
        if family == "cos":
            c = np.cos(phase)
        else:  # default 'pm1'
            c = np.sign(np.cos(phase))
            # replace zeros (rare) with +1 to keep ±1
            c[c == 0.0] = 1.0
        return c.astype(float)
