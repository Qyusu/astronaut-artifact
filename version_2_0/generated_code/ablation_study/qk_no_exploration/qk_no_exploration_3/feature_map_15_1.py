import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class RRQCalPEXYZTriadMUBCanonicalV2(BaseFeatureMap):
    """Round-Robin QCal with Penta-Echo, XYZ triads, MUB-like banks (canonical v2).

    Design highlights implemented:
      - Deterministic linear pre-projection z = L x with hybrid DCT+circulant rows
      - Three closed-form bank families A/B/C with canonical Householder-QR orthonormalization
      - 3-axis single-qubit encoders using bank A
      - Pairwise penta-echo with round-robin matchings using bank B
      - True XYZ triads via local frame maps and canonical parity ladder using bank C

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of feature layers (depth). Defaults to 4.
        D_prime (int, optional): projection dimension for L in z=Lx. Defaults to 1024.
        singles_scale (float, optional): base scale for single-qubit encoders. Defaults to 0.9.
        pair_scale (float, optional): base scale for pair couplings. Defaults to 0.6.
        triad_scale (float, optional): base scale for triad couplings. Defaults to 0.4.
        theta_wrap (float, optional): clamp bound for angles. Defaults to np.pi/2.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 4,
        D_prime: int = 1024,
        singles_scale: float = 0.9,
        pair_scale: float = 0.6,
        triad_scale: float = 0.4,
        theta_wrap: float = np.pi / 2.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.Dp: int = int(D_prime)
        self.singles_scale: float = float(singles_scale)
        self.pair_scale: float = float(pair_scale)
        self.triad_scale: float = float(triad_scale)
        self.theta_wrap: float = float(theta_wrap)

        # constants (non-essential tunables fixed by design)
        self._in_dim: int = 80  # PCA compressed dimension
        self._penta_segments: int = 5
        # Pauli words for penta-echo conjugation frames
        self._penta_words: List[str] = ["ZZ", "XX", "YY", "XZ", "ZX"]
        # XYZ triad axis patterns to cycle across layers/triads
        self._triad_axes_patterns: List[Tuple[str, str, str]] = [
            ("Z", "Z", "Z"),
            ("X", "X", "Z"),
            ("Y", "Y", "Z"),
            ("X", "Z", "X"),
            ("Y", "Z", "Y"),
            ("Z", "X", "X"),
            ("Z", "Y", "Y"),
        ]

        # deterministic hybrid projection matrix L (Dp x 80)
        self._L_proj: np.ndarray = self._build_projection_matrix(self.Dp, self._in_dim)

        # precompute bank families A/B/C per layer with canonical QR orthonormalization
        self._bankA, self._bankB, self._bankC = self._build_banks()

    # ------------------------ helpers: classical precompute ------------------------
    def _build_projection_matrix(self, Dp: int, d_in: int) -> np.ndarray:
        """Deterministic hybrid DCT + circulant cosine rows; each row normalized.
        Returns: array of shape (Dp, d_in).
        """
        L = np.zeros((Dp, d_in), dtype=float)
        for r in range(Dp):
            # DCT-II like component on 80 dims
            k = (r % d_in) + 1
            m = np.arange(d_in)
            v1 = np.cos(np.pi * (m + 0.5) * k / float(d_in))
            # Circulant cosine component tied to Dp
            v2 = np.cos(2.0 * np.pi * (r * m) / float(max(Dp, 1)))
            v = v1 + v2
            nrm = np.linalg.norm(v) + 1e-12
            L[r, :] = v / nrm
        return L

    def _dct_row(self, Dp: int, k: int) -> np.ndarray:
        n = np.arange(Dp)
        v = np.cos(np.pi * (n + 0.5) * (k % Dp + 1) / float(Dp))
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _chirp_row(self, Dp: int, k: int) -> np.ndarray:
        n = np.arange(Dp)
        # real quadratic chirp with fixed coefficients
        alpha = np.pi / float(Dp)
        beta = 2.0 * np.pi * (k % Dp) / float(max(Dp, 1))
        v = np.cos(alpha * (n ** 2) + beta * n)
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _href_dct_row(self, Dp: int, k: int) -> np.ndarray:
        n = np.arange(Dp)
        # half-reflected DCT (fixed fractional shift)
        shift = 0.25
        v = np.cos(np.pi * (n + 0.5 + shift) * (k % Dp + 1) / float(Dp))
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _canonical_qr(self, M: np.ndarray) -> np.ndarray:
        """Householder-QR with fixed sign convention on columns.
        Input M: (Dp, n), return Q: (Dp, n) with orthonormal columns.
        """
        Q, _ = np.linalg.qr(M, mode="reduced")
        # fix signs: leading nonzero positive per column
        for j in range(Q.shape[1]):
            col = Q[:, j]
            idx = np.argmax(np.abs(col) > 1e-12)
            if col[idx] < 0:
                Q[:, j] = -Q[:, j]
        return Q

    def _build_banks(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build bank families A/B/C per layer with canonical QR.
        Returns three arrays of shape (L, n_qubits, Dp): bank vectors per qubit.
        """
        L, n, Dp = self.L, self.n_qubits, self.Dp
        bankA = np.zeros((L, n, Dp), dtype=float)
        bankB = np.zeros((L, n, Dp), dtype=float)
        bankC = np.zeros((L, n, Dp), dtype=float)
        # distinct small primes to reduce coherence deterministically
        pA1, pA2 = 3, 5
        pB1, pB2 = 7, 11
        pC1, pC2 = 13, 17
        for l in range(L):
            # assemble raw columns (Dp x n) for each family
            MA = np.zeros((Dp, n), dtype=float)
            MB = np.zeros((Dp, n), dtype=float)
            MC = np.zeros((Dp, n), dtype=float)
            for q in range(n):
                idxA = (l * pA1 + q * pA2) % Dp
                idxB = (l * pB1 + q * pB2) % Dp
                idxC = (l * pC1 + q * pC2) % Dp
                MA[:, q] = self._dct_row(Dp, idxA)
                MB[:, q] = self._chirp_row(Dp, idxB)
                MC[:, q] = self._href_dct_row(Dp, idxC)
            QA = self._canonical_qr(MA)
            QB = self._canonical_qr(MB)
            QC = self._canonical_qr(MC)
            # store as (n, Dp) for fast dot with z
            bankA[l, :, :] = QA.T
            bankB[l, :, :] = QB.T
            bankC[l, :, :] = QC.T
        return bankA, bankB, bankC

    def _clamp(self, val: float) -> float:
        return float(np.clip(val, -self.theta_wrap, self.theta_wrap))

    def _permute_wires(self, l: int) -> List[int]:
        """Coprime step permutation to vary adjacency deterministically."""
        n = self.n_qubits
        if n <= 1:
            return list(range(n))
        step = (2 * l + 1) % n
        if np.gcd(step, n) != 1:
            # ensure coprime; fall back to 1
            step = 1
        return [(k * step) % n for k in range(n)]

    def _pairs_for_layer(self, l: int) -> List[Tuple[int, int]]:
        """Round-robin style perfect matching built on the permuted wire order."""
        order = self._permute_wires(l)
        # build a symmetric pairing using mirrored endpoints
        tmp = order.copy()
        if len(tmp) % 2 == 1:
            tmp.append(None)  # dummy
        half = len(tmp) // 2
        pairs: List[Tuple[int, int]] = []
        for i in range(half):
            a = tmp[i]
            b = tmp[-(i + 1)]
            if a is None or b is None:
                continue
            if a != b:
                pairs.append((a, b))
        return pairs

    def _triads_for_layer(self, l: int) -> List[Tuple[int, int, int]]:
        order = self._permute_wires(l)
        triads: List[Tuple[int, int, int]] = []
        for i in range(0, len(order) - 2, 3):
            triads.append((order[i], order[i + 1], order[i + 2]))
        return triads

    # ------------------------ helpers: triad axis frames ------------------------
    def _to_Z_axis(self, axis: str, w: int) -> None:
        if axis == "X":
            qml.H(wires=w)
        elif axis == "Y":
            qml.adjoint(qml.S)(wires=w)
            qml.H(wires=w)
        # Z -> identity

    def _from_Z_axis(self, axis: str, w: int) -> None:
        if axis == "X":
            qml.H(wires=w)
        elif axis == "Y":
            qml.H(wires=w)
            qml.S(wires=w)
        # Z -> identity

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # initial Hadamards
        for w in range(self.n_qubits):
            qml.H(wires=w)

        # precompute z = L x (Dp,)
        z = self._L_proj @ x.reshape(-1)

        for l in range(self.L):
            # 1) Single-qubit 3-axis encoders using bank A
            for q in range(self.n_qubits):
                a_vec = self._bankA[l, q, :]
                dot = float(np.dot(a_vec, z))
                # axis-specific scaling (x<y<z) to encourage non-commutation
                phix = self._clamp(0.8 * self.singles_scale * dot)
                phiy = self._clamp(1.0 * self.singles_scale * dot)
                phiz = self._clamp(1.2 * self.singles_scale * dot)
                qml.RX(phi=phix, wires=q)
                qml.RY(phi=phiy, wires=q)
                qml.RZ(phi=phiz, wires=q)

            # 2) Pairwise penta-echo blocks using bank B
            pairs = self._pairs_for_layer(l)
            # parity reference for sign pattern
            index_of = {w: i for i, w in enumerate(range(self.n_qubits))}
            for (i, j) in pairs:
                bi = float(np.dot(self._bankB[l, i, :], z))
                bj = float(np.dot(self._bankB[l, j, :], z))
                parity = (index_of[i] + index_of[j] + l) & 1
                gamma = self.pair_scale * (bi + ((-1) ** parity) * bj) / np.sqrt(2.0)
                # penta-echo microsegments with diversified Pauli words
                for m in range(self._penta_segments):
                    theta = self._clamp(2.0 * (gamma / float(self._penta_segments)))
                    pw = self._penta_words[m % len(self._penta_words)]
                    qml.PauliRot(theta=theta, pauli_word=pw, wires=[i, j])

            # 3) Triads with canonical parity ladder and XYZ frames using bank C
            triads = self._triads_for_layer(l)
            for t_idx, (i, j, k) in enumerate(triads):
                ci = float(np.dot(self._bankC[l, i, :], z))
                cj = float(np.dot(self._bankC[l, j, :], z))
                ck = float(np.dot(self._bankC[l, k, :], z))
                eta = self.triad_scale * (ci + cj + ck) / np.sqrt(3.0)
                axes = self._triad_axes_patterns[(l + t_idx) % len(self._triad_axes_patterns)]
                # map chosen axes -> Z, apply ladder, map back
                self._to_Z_axis(axes[0], i)
                self._to_Z_axis(axes[1], j)
                self._to_Z_axis(axes[2], k)
                qml.CNOT(wires=[i, k])
                qml.CNOT(wires=[j, k])
                qml.RZ(phi=self._clamp(2.0 * eta), wires=k)
                qml.CNOT(wires=[j, k])
                qml.CNOT(wires=[i, k])
                self._from_Z_axis(axes[2], k)
                self._from_Z_axis(axes[1], j)
                self._from_Z_axis(axes[0], i)

        # no measurements here (feature map only)
        return None
