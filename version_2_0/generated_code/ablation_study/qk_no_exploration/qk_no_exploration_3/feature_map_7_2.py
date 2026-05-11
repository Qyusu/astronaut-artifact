import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Dict


class TriEchoSPAXYX3(BaseFeatureMap):
    """TriEcho-SP-AXY-X3 feature map (final).

    Palindromic triple-frame echoed pairs with optional ZZZ triads and CZ-ring mixers.
    Linear, deterministic angles derived from an orthonormal feature bank; scalable to any n_qubits.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): circuit depth (number of layers). Defaults to 4.
        triad_period (int, optional): apply ZZZ triads every 'triad_period' layers. Defaults to 2.
        sparse_cz (bool, optional): use sparse CZ ring (every other edge). Defaults to True.
        seed (int, optional): seed for deterministic orthonormal basis. Defaults to 777.
        stride_family (Optional[Tuple[int, ...]], optional): stride set for index mapping. Defaults to (7, 11, 13).
        scale_singles (Optional[float], optional): per-layer singles scale s_phi. If None, set by rule-of-thumb. Defaults to None.
        scale_pairs (Optional[float], optional): per-layer pair-palindrome scale s_pair for each exponential. If None, set by rule-of-thumb. Defaults to None.
        scale_triads (Optional[float], optional): per-layer triad scale s_tri. If None, set by rule-of-thumb. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        triad_period: int = 2,
        sparse_cz: bool = True,
        seed: int = 777,
        stride_family: Optional[Tuple[int, ...]] = None,
        scale_singles: Optional[float] = None,
        scale_pairs: Optional[float] = None,
        scale_triads: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = int(layers)
        self.triad_period: int = max(1, int(triad_period))
        self.sparse_cz: bool = bool(sparse_cz)
        self.seed: int = int(seed)
        self.stride_family: Tuple[int, ...] = tuple(stride_family) if stride_family is not None else (7, 11, 13)

        # Default scales via θ95_sub ≈ 0.25/M_segment and q95 ≈ 0.474 for U[0,1] projections; share across layers by 1/sqrt(L)
        # Singles: M_segment = 1; Palindrome pairs: 5 exponentials; Triads: M_segment = 1
        layer_share = float(np.sqrt(max(self.layers, 1)))
        d_sing = (0.25 / 1.0) / 0.474 / layer_share          # ≈ 0.527 / sqrt(L)
        d_pair = (0.25 / 5.0) / 0.474 / layer_share           # ≈ 0.105 / sqrt(L)
        d_tri = (0.25 / 1.0) / 0.474 / layer_share            # ≈ 0.527 / sqrt(L)
        self.scale_singles: float = float(d_sing if scale_singles is None else scale_singles)
        self.scale_pairs: float = float(d_pair if scale_pairs is None else scale_pairs)
        self.scale_triads: float = float(d_tri if scale_triads is None else scale_triads)

        # caches for deterministic basis and bank partition
        self._Q_cache: Dict[int, np.ndarray] = {}
        self._banks_cache: Dict[int, Dict[str, List[int]]] = {}

        # fixed sign patterns
        self._bank_signs: Dict[str, Tuple[int, int, int]] = {
            'A': (1, 1, -1),  # singles
            'B': (1, -1, 1),  # pairs
            'C': (1, -1, -1), # triads
        }

    # -------------------- deterministic linear bank construction --------------------
    def _build_Q(self, R: int) -> np.ndarray:
        if R in self._Q_cache:
            return self._Q_cache[R]
        rng = np.random.default_rng(self.seed + 37 * R)
        M = rng.standard_normal(size=(R, R))
        Q, Rm = np.linalg.qr(M)
        # fix column signs deterministically (positive diag of R)
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        Q = Q * d
        self._Q_cache[R] = Q
        return Q

    def _banks(self, R: int) -> Dict[str, List[int]]:
        if R in self._banks_cache:
            return self._banks_cache[R]
        A_idx = [i for i in range(R) if i % 3 == 0]
        B_idx = [i for i in range(R) if i % 3 == 1]
        C_idx = [i for i in range(R) if i % 3 == 2]
        banks = {'A': A_idx, 'B': B_idx, 'C': C_idx}
        self._banks_cache[R] = banks
        return banks

    def _stride(self, bank: str, layer: int, frame: int = 0) -> int:
        base = {'A': 0, 'B': 1, 'C': 2}[bank]
        return self.stride_family[(base + layer + frame) % len(self.stride_family)]

    def _offset(self, layer: int, frame: int = 0) -> int:
        return (3 * layer + 5 * frame + 1) % 101

    def _combine3(self, Q: np.ndarray, cols: List[int], signs: Tuple[int, int, int]) -> np.ndarray:
        v = signs[0] * Q[:, cols[0]] + signs[1] * Q[:, cols[1]] + signs[2] * Q[:, cols[2]]
        v = v / np.sqrt(3.0)
        nrm = np.linalg.norm(v)
        if nrm > 0:
            v = v / nrm
        return v

    def _bank_vec(self, Q: np.ndarray, banks: Dict[str, List[int]], bank: str, wire: int, layer: int, frame: int = 0) -> np.ndarray:
        idx = banks[bank]
        m = len(idx)
        if m == 0:
            return np.zeros(Q.shape[0], dtype=float)
        s = self._stride(bank=bank, layer=layer, frame=frame)
        base = (wire * s + self._offset(layer=layer, frame=frame)) % m
        cols = [idx[base % m], idx[(base + s) % m], idx[(base + 2 * s) % m]]
        return self._combine3(Q=Q, cols=cols, signs=self._bank_signs[bank])

    # -------------------- connectivity patterns --------------------
    def _pairs(self, layer: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        off = layer % 2
        for i in range(off, self.n_qubits - 1, 2):
            pairs.append((i, i + 1))
        if self.n_qubits % 2 == 1 and off == 1:
            pairs.append((self.n_qubits - 1, 0))
        return pairs

    def _triads(self, layer: int) -> List[Tuple[int, int, int]]:
        tri: List[Tuple[int, int, int]] = []
        off = layer % 3
        i = off
        while i + 2 < self.n_qubits:
            tri.append((i, i + 1, i + 2))
            i += 3
        return tri

    def _cz_ring(self, shift: int, sparse: bool) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        if sparse:
            for i in range(n):
                if ((i + shift) % 2) == 0:
                    j = (i + 1) % n
                    qml.CZ(wires=[i, j])
        else:
            for i in range(n):
                j = (i + 1) % n
                qml.CZ(wires=[i, j])

    # -------------------- palindromic pair block --------------------
    def _palindrome_pairs(self, x: np.ndarray, Q: np.ndarray, banks: Dict[str, List[int]], layer: int) -> None:
        # Precompute three frame projections from bank B for each wire
        b0 = np.zeros(self.n_qubits, dtype=float)
        b1 = np.zeros(self.n_qubits, dtype=float)
        b2 = np.zeros(self.n_qubits, dtype=float)
        for q in range(self.n_qubits):
            v0 = self._bank_vec(Q=Q, banks=banks, bank='B', wire=q, layer=layer, frame=0)
            v1 = self._bank_vec(Q=Q, banks=banks, bank='B', wire=q, layer=layer, frame=1)
            v2 = self._bank_vec(Q=Q, banks=banks, bank='B', wire=q, layer=layer, frame=2)
            b0[q] = float(np.dot(v0, x))
            b1[q] = float(np.dot(v1, x))
            b2[q] = float(np.dot(v2, x))

        # Disjoint pairs with deterministic signs per frame to reduce aliasing
        pairs = self._pairs(layer=layer)
        for (i, j) in pairs:
            sgn0 = 1.0 if ((i + j + layer) % 2 == 0) else -1.0
            sgn1 = 1.0 if ((i + 2 * j + layer) % 3 == 0) else -1.0
            sgn2 = 1.0 if ((2 * i + j + layer) % 3 == 1) else -1.0
            a1 = self.scale_pairs * (b0[i] + sgn0 * b0[j]) / np.sqrt(2.0)  # ZZ frame
            a2 = self.scale_pairs * (b1[i] + sgn1 * b1[j]) / np.sqrt(2.0)  # XX frame
            a3 = self.scale_pairs * (b2[i] + sgn2 * b2[j]) / np.sqrt(2.0)  # YY frame
            # e^{A1} e^{A2} e^{A3} e^{A2} e^{A1} with P in {ZZ, XX, YY}; Ising gates use exp(-i phi/2 P)
            qml.IsingZZ(phi=2.0 * a1, wires=[i, j])
            qml.IsingXX(phi=2.0 * a2, wires=[i, j])
            qml.IsingYY(phi=2.0 * a3, wires=[i, j])
            qml.IsingXX(phi=2.0 * a2, wires=[i, j])
            qml.IsingZZ(phi=2.0 * a1, wires=[i, j])

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the TriEcho-SP-AXY-X3 feature map.

        Args:
            x (np.ndarray): input vector of shape (R,), values in [0,1].
        """
        R = int(x.shape[0])
        Q = self._build_Q(R)
        banks = self._banks(R)

        # Initial Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        for l in range(self.layers):
            # Per-wire projections for singles (bank A) and triads (bank C)
            a_proj = np.zeros(self.n_qubits, dtype=float)
            c_proj = np.zeros(self.n_qubits, dtype=float)
            for q in range(self.n_qubits):
                va = self._bank_vec(Q=Q, banks=banks, bank='A', wire=q, layer=l, frame=0)
                vc = self._bank_vec(Q=Q, banks=banks, bank='C', wire=q, layer=l, frame=0)
                a_proj[q] = float(np.dot(va, x))
                c_proj[q] = float(np.dot(vc, x))

            # U_Z(x): single-qubit Z rotations
            for q in range(self.n_qubits):
                phi = self.scale_singles * a_proj[q]
                qml.RZ(phi=phi, wires=q)

            # Pre-mixer: CZ ring
            self._cz_ring(shift=l % self.n_qubits if self.n_qubits > 0 else 0, sparse=self.sparse_cz)

            # Palindromic echoed pairs in AXY frames
            self._palindrome_pairs(x=x, Q=Q, banks=banks, layer=l)

            # Optional triads every triad_period layers (ZZZ via parity ladder)
            if (l % self.triad_period) == 0:
                for (i, j, k) in self._triads(layer=l):
                    eta = self.scale_triads * (c_proj[i] + c_proj[j] + c_proj[k]) / np.sqrt(3.0)
                    qml.CNOT(wires=[j, k])
                    qml.CNOT(wires=[i, k])
                    qml.RZ(phi=eta, wires=k)
                    qml.CNOT(wires=[i, k])
                    qml.CNOT(wires=[j, k])

            # Post-mixer: shifted CZ ring
            self._cz_ring(shift=(l + 1) % self.n_qubits if self.n_qubits > 0 else 0, sparse=self.sparse_cz)
