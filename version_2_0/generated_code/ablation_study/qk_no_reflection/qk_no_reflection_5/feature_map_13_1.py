import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class WQRZMBLEGDIDALLCFeatureMap(BaseFeatureMap):
    """Walsh-QR RZ with Zero-Mean, Legendre Masks, Dual Irrational Drives, and Chord Every Layer (WQR-ZMB-LEG-DID-ALLC).

    Implements a deterministic, non-trainable feature map with:
    - Walsh-QR orthonormal row bank (80x80) time-multiplexed across layers
    - Explicit centering x -> x - 0.5 to stabilize phase statistics
    - Single-axis RZ encoding with dual incommensurate dithers (tau_s, tau_m)
    - Affine row-index scrambling to reduce cross-qubit alignment
    - Translational ZZ ring and one ZZ chord per layer, with constrained co-prime distances
    - Layerwise diagonal ±1 Legendre masks and zero-mean balancing across qubits

    Args:
        n_qubits (int): Number of qubits (device wires). The implementation is dynamic for any Q.
        delta (float, optional): Global layer dithering strength. Defaults to 0.35.
        epsilon (float, optional): Per-qubit stagger dithering strength. Defaults to 0.08.
        s0 (float, optional): Base amplitude scale. Defaults to 1.0.
        phi_ring (float, optional): ZZ ring coupling (IsingZZ phi). Defaults to -np.pi/2.
        phi_chord (float, optional): ZZ chord coupling (IsingZZ phi). Defaults to -np.pi/3.
        zero_mean (bool, optional): Apply zero-mean balancing across qubits each layer. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        delta: float = 0.35,
        epsilon: float = 0.08,
        s0: float = 1.0,
        phi_ring: float = -np.pi / 2,
        phi_chord: float = -np.pi / 3,
        zero_mean: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.delta: float = float(delta)
        self.epsilon: float = float(epsilon)
        self.s0: float = float(s0)
        self.phi_ring: float = float(phi_ring)
        self.phi_chord: float = float(phi_chord)
        self.zero_mean: bool = bool(zero_mean)

        # constants
        self.input_dim: int = 80
        self.pi2: float = 2.0 * np.pi
        # dual irrational drives
        self.tau_s: float = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.618...
        self.tau_m: float = math.sqrt(2.0) - 1.0          # ~0.4142...

        # number of layers: ceil(80 / Q)
        self.n_layers: int = int(math.ceil(self.input_dim / max(1, self.n_qubits)))

        # Precompute Walsh-QR orthonormal row bank P (80x80)
        self.P_bank: np.ndarray = self._build_walsh_qr_bank(self.input_dim)

        # Units modulo 80 (co-primes)
        self.units_mod80: np.ndarray = np.array(
            [a for a in range(1, self.input_dim) if math.gcd(a, self.input_dim) == 1], dtype=int
        )

        # Legendre mask table for prime 83
        self.prime_P: int = 83
        self.legendre_mask_table: np.ndarray = self._build_legendre_table(self.prime_P)

        # Chord-distance candidate set C depending on Q
        self.chord_distances: np.ndarray = self._build_chord_set(self.n_qubits)

    # ------------------------------- helpers -------------------------------
    @staticmethod
    def _frac(x: float) -> float:
        return x - math.floor(x)

    @staticmethod
    def _gray_code(v: int) -> int:
        return v ^ (v >> 1)

    @staticmethod
    def _bit_reverse(v: int, bits: int) -> int:
        r = 0
        for i in range(bits):
            r = (r << 1) | ((v >> i) & 1)
        return r

    def _sequency_index(self, k: int, bits: int) -> int:
        # sequency order via bit-reversed Gray code
        return self._bit_reverse(self._gray_code(k), bits)

    def _build_walsh_qr_bank(self, N: int) -> np.ndarray:
        # Build base 80x80 using sequency-ordered Walsh samples truncated from 128-grid, then QR for orthonormal rows
        bits = 7  # since 2^7 = 128 > 80
        B = np.empty((N, N), dtype=float)
        for k in range(N):
            s = self._sequency_index(k, bits)
            row = np.empty(N, dtype=float)
            for n in range(N):
                parity = bin(s & n).count("1") & 1
                row[n] = -1.0 if parity else 1.0
            B[k, :] = row
        # QR on transpose to orthonormalize rows
        Qc, _ = np.linalg.qr(B.T)
        P = Qc.T  # P has orthonormal rows
        return P.astype(float)

    @staticmethod
    def _build_legendre_table(p: int) -> np.ndarray:
        # m[0] = +1; for 1..p-1 use Legendre symbol (k|p) in {+1,-1}
        m = np.empty(p, dtype=int)
        m[0] = 1
        for k in range(1, p):
            r = pow(k, (p - 1) // 2, p)
            m[k] = 1 if r == 1 else -1  # r == p-1 -> -1
        return m

    @staticmethod
    def _unique_anchor_pairs(Q: int, d: int):
        # unique anchors U(d): include edge (q, j) once where q < j modulo Q
        for q in range(Q):
            j = (q + d) % Q
            if q < j:
                yield q, j

    @staticmethod
    def _coprime_set(Q: int) -> np.ndarray:
        return np.array([d for d in range(2, max(2, Q)) if math.gcd(d, Q) == 1], dtype=int)

    def _build_chord_set(self, Q: int) -> np.ndarray:
        if Q <= 2:
            return np.array([], dtype=int)
        C = self._coprime_set(Q)
        if Q % 2 == 0:
            C = C[C % 2 == 1]  # restrict to odd co-primes for even Q
        return C

    # ---------------------------- feature map -----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.
        The input data is a sample compressed to 80 features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        if Q <= 0:
            return

        # Input preprocessing: explicit centering
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.input_dim:
            # If input shape mismatches, truncate or pad zeros deterministically
            if x.size > self.input_dim:
                x = x[: self.input_dim]
            else:
                x = np.pad(x, (0, self.input_dim - x.size))
        xt = x - 0.5  # zero-center

        # Per-layer constants
        L = self.n_layers
        P = self.P_bank  # (80,80)
        U80 = self.units_mod80
        leg = self.legendre_mask_table  # length 83
        Cset = self.chord_distances  # chord candidates (could be empty)

        # Precompute fractional drives sequences (deterministic)
        # Using floats ensures deterministic behavior inside tapes
        for ell in range(L):
            # Hadamards at start of each layer
            for q in range(Q):
                qml.H(wires=q)

            # Affine index parameters driven by tau_m
            f_m = self._frac(self.tau_m * ell)
            a_idx = int(math.floor(len(U80) * f_m)) if len(U80) > 0 else 0
            a_ell = int(U80[a_idx]) if len(U80) > 0 else 1
            b_ell = int(math.floor(self.input_dim * f_m))

            # Legendre mask shift
            s_shift = int(math.floor(self.prime_P * f_m))
            chi = np.empty(self.input_dim, dtype=float)
            for n in range(self.input_dim):
                chi[n] = float(leg[(n + s_shift) % self.prime_P])

            # Per-qubit scales with dual irrational drive tau_s
            f_s_layer = self._frac(self.tau_s * ell)
            # angles per qubit
            thetas = np.empty(Q, dtype=float)
            for q in range(Q):
                idx = (ell * Q + a_ell * q + b_ell) % self.input_dim
                # masked orthonormal row
                v = chi * P[idx, :]
                # per-qubit stagger
                f_s_qubit = self._frac(self.tau_s * (ell + q / max(1.0, float(Q))))
                s_lq = self.s0 * (
                    1.0 + self.delta * (2.0 * f_s_layer - 1.0) + self.epsilon * (2.0 * f_s_qubit - 1.0)
                )
                thetas[q] = self.pi2 * s_lq * float(np.dot(v, xt))

            if self.zero_mean and Q > 0:
                mean_theta = float(np.mean(thetas))
                thetas = thetas - mean_theta

            # Linear single-axis encoding
            for q in range(Q):
                qml.RZ(phi=float(thetas[q]), wires=q)

            # Translational ZZ ring
            if Q > 1:
                for q in range(Q):
                    j = (q + 1) % Q
                    qml.IsingZZ(phi=float(self.phi_ring), wires=[q, j])

            # One ZZ chord per layer (if available)
            if Q > 2 and Cset.size > 0:
                f_s = self._frac(self.tau_s * ell)
                d_idx = int(math.floor(len(Cset) * f_s))
                d_ell = int(Cset[d_idx])
                for q, j in self._unique_anchor_pairs(Q, d_ell):
                    qml.IsingZZ(phi=float(self.phi_chord), wires=[q, j])

            # Mixer RX(pi/2)
            for q in range(Q):
                qml.RX(phi=float(np.pi / 2.0), wires=q)
