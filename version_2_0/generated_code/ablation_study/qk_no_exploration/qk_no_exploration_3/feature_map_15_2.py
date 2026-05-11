import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class RR6QCalPEXYZTriadMUBpp(BaseFeatureMap):
    """RR6-QCal-PE-XYZTriad-MUB++ (final: corrected-su2, statistical cancellation, deterministic ops)

    Deterministic, depth-scalable feature map implementing:
      - Demeaned inputs x' = x - mu (statistical 1st-order cancellation)
      - Banked linear encoders with per-layer canonical QR orthonormalization (MUB-like)
      - 3-axis single-qubit encoders (bank A)
      - Round-robin pairwise penta-echo using an su(2)-consistent palette (bank B)
      - True Z-parity ladder for 3-body triads (bank C)

    Args:
        n_qubits (int): number of qubits
        L (int, optional): number of layers (RR6 recommends ≥6). Defaults to 6.
        singles_scale (float, optional): scale for single-qubit encoders. Defaults to 0.9.
        pair_scale (float, optional): scale for pair couplings. Defaults to 0.55.
        triad_scale (float, optional): scale for triad couplings. Defaults to 0.35.
        theta_wrap (float, optional): absolute angle clamp to avoid over-rotation. Defaults to np.pi/2.
        x_mean (np.ndarray | None, optional): training mean for demeaning (shape (80,)). Defaults to None→zeros.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 6,
        singles_scale: float = 0.9,
        pair_scale: float = 0.55,
        triad_scale: float = 0.35,
        theta_wrap: float = np.pi / 2.0,
        x_mean: np.ndarray | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(L)
        self.singles_scale: float = float(singles_scale)
        self.pair_scale: float = float(pair_scale)
        self.triad_scale: float = float(triad_scale)
        self.theta_wrap: float = float(theta_wrap)

        # constants
        self._in_dim: int = 80
        self._penta_segments: int = 5
        # palindrome palette ensuring local su(2) closure around {XX, YX, ZI} via ZZ frame
        # Implemented directly as target Pauli words (equivalent to Clifford-conjugated ZZ).
        self._penta_palette: List[str] = ["XX", "YX", "ZZ", "YX", "XX"]

        # deterministic demeaning mean
        if x_mean is None:
            self._x_mean: np.ndarray = np.zeros((self._in_dim,), dtype=float)
        else:
            xm = np.asarray(x_mean, dtype=float).reshape(-1)
            if xm.shape[0] != self._in_dim:
                raise ValueError(f"x_mean must have shape ({self._in_dim},), got {xm.shape}")
            self._x_mean = xm

        # build deterministic bank families (per layer, per qubit) in R^{80}
        self._bankA, self._bankB, self._bankC = self._build_banks(self.L, self.n_qubits, self._in_dim)

    # ------------------------ deterministic bank construction ------------------------
    def _canonical_qr(self, M: np.ndarray) -> np.ndarray:
        """Householder QR with fixed column sign. M: (d, n) -> Q: (d, n)."""
        Q, _ = np.linalg.qr(M, mode="reduced")
        for j in range(Q.shape[1]):
            col = Q[:, j]
            idx = np.argmax(np.abs(col) > 1e-12)
            if idx is not None and col[idx] < 0:
                Q[:, j] = -Q[:, j]
        return Q

    def _row_dct(self, d: int, k: int) -> np.ndarray:
        n = np.arange(d)
        v = np.cos(np.pi * (n + 0.5) * ((k % d) + 1) / float(d))
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _row_chirp(self, d: int, k: int) -> np.ndarray:
        n = np.arange(d)
        alpha = np.pi / max(d, 1)
        beta = 2.0 * np.pi * (k % d) / max(d, 1)
        v = np.cos(alpha * (n ** 2) + beta * n)
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _row_href_dct(self, d: int, k: int) -> np.ndarray:
        n = np.arange(d)
        shift = 0.25
        v = np.cos(np.pi * (n + 0.5 + shift) * ((k % d) + 1) / float(d))
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _build_banks(self, L: int, n: int, d: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build banks A/B/C with canonical QR per layer.
        Returns arrays of shape (L, n, d).
        """
        bankA = np.zeros((L, n, d), dtype=float)
        bankB = np.zeros((L, n, d), dtype=float)
        bankC = np.zeros((L, n, d), dtype=float)
        # distinct strides to reduce coherence deterministically
        pA1, pA2 = 3, 5
        pB1, pB2 = 7, 11
        pC1, pC2 = 13, 17
        for l in range(L):
            MA = np.zeros((d, n), dtype=float)
            MB = np.zeros((d, n), dtype=float)
            MC = np.zeros((d, n), dtype=float)
            for q in range(n):
                MA[:, q] = self._row_dct(d, (l * pA1 + q * pA2))
                MB[:, q] = self._row_chirp(d, (l * pB1 + q * pB2))
                MC[:, q] = self._row_href_dct(d, (l * pC1 + q * pC2))
            QA = self._canonical_qr(MA)
            QB = self._canonical_qr(MB)
            QC = self._canonical_qr(MC)
            bankA[l, :, :] = QA.T  # (n,d)
            bankB[l, :, :] = QB.T
            bankC[l, :, :] = QC.T
        return bankA, bankB, bankC

    # ------------------------ scheduling (pairs and triads) ------------------------
    def _round_robin_matching(self, n: int, r: int) -> List[Tuple[int, int]]:
        """Circle method perfect matching for round r (0-indexed)."""
        if n < 2:
            return []
        nodes = list(range(n))
        if n % 2 == 1:
            nodes.append(None)  # ghost
            n_eff = n + 1
        else:
            n_eff = n
        # rotate nodes[1:] by r
        fixed = nodes[0]
        rot = nodes[1:]
        k = r % (n_eff - 1)
        rot = rot[k:] + rot[:k]
        arr = [fixed] + rot
        pairs: List[Tuple[int, int]] = []
        half = n_eff // 2
        for i in range(half):
            a = arr[i]
            b = arr[-(i + 1)]
            if a is None or b is None or a == b:
                continue
            pairs.append((a, b))
        return pairs

    def _triads_partition(self, n: int, l: int) -> List[Tuple[int, int, int]]:
        """Deterministic triad partition by cyclic offset l."""
        if n < 3:
            return []
        order = [(i + l) % n for i in range(n)]
        triads: List[Tuple[int, int, int]] = []
        for i in range(0, n - 2, 3):
            triads.append((order[i], order[i + 1], order[i + 2]))
        return triads

    # ------------------------ utility ------------------------
    def _clamp(self, v: float) -> float:
        return float(np.clip(v, -self.theta_wrap, self.theta_wrap))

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

        # deterministic demeaning
        x_vec = np.asarray(x, dtype=float).reshape(-1)
        if x_vec.shape[0] != self._in_dim:
            raise ValueError(f"Input x must have shape ({self._in_dim},), got {x_vec.shape}")
        xp = x_vec - self._x_mean

        for l in range(self.L):
            # 1) Single-qubit 3-axis encoders using bank A
            for q in range(self.n_qubits):
                a = self._bankA[l, q, :]
                dot = float(np.dot(a, xp))
                qml.RX(phi=self._clamp(0.8 * self.singles_scale * dot), wires=q)
                qml.RY(phi=self._clamp(1.0 * self.singles_scale * dot), wires=q)
                qml.RZ(phi=self._clamp(1.2 * self.singles_scale * dot), wires=q)

            # 2) Pairwise penta-echo (palindromic) with su(2) palette using bank B
            pairs = self._round_robin_matching(self.n_qubits, l)
            for (i, j) in pairs:
                bi = float(np.dot(self._bankB[l, i, :], xp))
                bj = float(np.dot(self._bankB[l, j, :], xp))
                # deterministic sign pattern for balancing
                parity = (i + j + l) & 1
                gamma = self.pair_scale * (bi + ((-1) ** parity) * bj) / np.sqrt(2.0)
                seg_theta = self._clamp(2.0 * (gamma / float(self._penta_segments)))
                for pw in self._penta_palette:
                    qml.PauliRot(theta=seg_theta, pauli_word=pw, wires=[i, j])

            # 3) Triads via canonical Z-parity ladder using bank C
            triads = self._triads_partition(self.n_qubits, l)
            for (i, j, k) in triads:
                ci = float(np.dot(self._bankC[l, i, :], xp))
                cj = float(np.dot(self._bankC[l, j, :], xp))
                ck = float(np.dot(self._bankC[l, k, :], xp))
                eta = self._clamp(self.triad_scale * (ci + cj + ck) / np.sqrt(3.0))
                # implement exp(-i eta Z_i Z_j Z_k) via parity ladder on k
                qml.CNOT(wires=[i, k])
                qml.CNOT(wires=[j, k])
                qml.RZ(phi=2.0 * eta, wires=k)
                qml.CNOT(wires=[j, k])
                qml.CNOT(wires=[i, k])

        # feature map only: no measurements
        return None
