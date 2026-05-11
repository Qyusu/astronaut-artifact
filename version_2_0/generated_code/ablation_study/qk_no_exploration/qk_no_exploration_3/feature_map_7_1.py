import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional, Dict


class QCalEchoAXYX3v3(BaseFeatureMap):
    """QCal-Echo-AXY-X3-v3 feature map.

    Deterministic, non-trainable, multi-layer feature map with echoed ZZ pairs and
    optional ZZ-Z triads. Linear angles are formed from sums of orthonormal bank columns
    and are independent of the number of qubits. Default parameters are chosen to
    produce robust angles for inputs compressed to [0,1]^R (R≈80) and n_qubits≈10.

    Args:
        n_qubits (int): number of qubits (dynamic; works for any n)
        layers (int, optional): circuit depth (number of layers). Defaults to 4.
        triad_period (int, optional): apply triads every 'triad_period' layers. Defaults to 2.
        sparse_cz (bool, optional): use a sparse CZ ring (skip every other edge). Defaults to True.
        add_global_T (bool, optional): add a fixed non-Clifford RZ(pi/4) layer at the end. Defaults to True.
        seed (int, optional): seed controlling deterministic orthonormal basis construction. Defaults to 222.
        stride_family (Optional[Tuple[int, ...]], optional): stride set for coprime-like index mapping. Defaults to (7, 11, 13).
        scale_singles (Optional[float], optional): per-layer singles scale s_phi. If None, computed from rule-of-thumb. Defaults to None.
        scale_pairs (Optional[float], optional): per-layer echoed-pair scale s_gamma. If None, computed from rule-of-thumb. Defaults to None.
        scale_triads (Optional[float], optional): per-layer triad scale s_3. If None, computed from rule-of-thumb. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        triad_period: int = 2,
        sparse_cz: bool = True,
        add_global_T: bool = True,
        seed: int = 222,
        stride_family: Optional[Tuple[int, ...]] = None,
        scale_singles: Optional[float] = None,
        scale_pairs: Optional[float] = None,
        scale_triads: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.triad_period: int = max(1, int(triad_period))
        self.sparse_cz: bool = bool(sparse_cz)
        self.add_global_T: bool = bool(add_global_T)
        self.seed: int = int(seed)
        self.stride_family: Tuple[int, ...] = tuple(stride_family) if stride_family is not None else (7, 11, 13)

        # Derived default scales from Gaussian q95 ≈ 1.645 * sqrt(1/12) ≈ 0.474, with theta95_sub ≈ 0.25 / M_segment
        # Singles M_segment=1; Echoed pair has two ZZ exponentials → M_segment=2; Triad M_segment=1.
        # s ≈ theta95_sub / q95; then mild layer sharing via 1/sqrt(L).
        layer_share = float(np.sqrt(max(self.layers, 1)))
        default_scale_singles = (0.25 / 1.0) / 0.474 / layer_share  # ≈ 0.527 / sqrt(L)
        default_scale_pairs = (0.25 / 2.0) / 0.474 / layer_share   # ≈ 0.264 / sqrt(L)
        default_scale_triads = (0.25 / 1.0) / 0.474 / layer_share  # ≈ 0.527 / sqrt(L)

        self.scale_singles: float = float(default_scale_singles if scale_singles is None else scale_singles)
        self.scale_pairs: float = float(default_scale_pairs if scale_pairs is None else scale_pairs)
        self.scale_triads: float = float(default_scale_triads if scale_triads is None else scale_triads)

        # runtime-constructed structures (lazy built when seeing first x)
        self._Q_cache: Dict[int, np.ndarray] = {}
        self._banks_cache: Dict[int, Dict[str, List[int]]] = {}

        # deterministic sign patterns per bank
        self._bank_signs: Dict[str, Tuple[int, int, int]] = {
            'A': (1, 1, -1),
            'B': (1, -1, 1),
            'C': (1, -1, -1),
        }

    # -------------------- helpers: deterministic orthonormal basis and banks --------------------
    def _build_Q(self, R: int) -> np.ndarray:
        """Deterministic orthonormal basis Q in R^R using seeded QR with sign-fix."""
        if R in self._Q_cache:
            return self._Q_cache[R]
        rng = np.random.default_rng(self.seed + R * 31)
        M = rng.standard_normal(size=(R, R))
        Q, Rm = np.linalg.qr(M)
        # Fix column signs to make Q deterministic (positive diagonal of R)
        d = np.sign(np.diag(Rm))
        d[d == 0.0] = 1.0
        Q = Q * d
        self._Q_cache[R] = Q
        return Q

    def _bank_indices(self, R: int) -> Dict[str, List[int]]:
        """Partition Q columns deterministically into three disjoint banks A,B,C."""
        if R in self._banks_cache:
            return self._banks_cache[R]
        A_idx = [i for i in range(R) if i % 3 == 0]
        B_idx = [i for i in range(R) if i % 3 == 1]
        C_idx = [i for i in range(R) if i % 3 == 2]
        banks = {'A': A_idx, 'B': B_idx, 'C': C_idx}
        self._banks_cache[R] = banks
        return banks

    def _stride_for(self, bank: str, layer: int) -> int:
        """Choose a stride from the family depending on bank and layer (coprime-like)."""
        base = {'A': 0, 'B': 1, 'C': 2}[bank]
        return self.stride_family[(base + layer) % len(self.stride_family)]

    def _triad_offset(self, layer: int) -> int:
        # small deterministic offset to decorrelate columns with layer
        return (layer * 3 + 1) % 97

    def _combine_three(self, Q: np.ndarray, cols: List[int], signs: Tuple[int, int, int]) -> np.ndarray:
        v = signs[0] * Q[:, cols[0]] + signs[1] * Q[:, cols[1]] + signs[2] * Q[:, cols[2]]
        v = v / np.sqrt(3.0)
        # Already unit-length if columns are orthonormal and signs ∈ {±1}; normalize defensively
        nrm = np.linalg.norm(v)
        if nrm > 0:
            v = v / nrm
        return v

    def _bank_vector(self, Q: np.ndarray, banks: Dict[str, List[int]], bank: str, wire: int, layer: int) -> np.ndarray:
        """Return the deterministic 3-column signed combination for a given bank, wire, layer."""
        idx_list = banks[bank]
        m = len(idx_list)
        if m == 0:
            # fallback to a zero vector if degenerate
            return np.zeros(Q.shape[0], dtype=float)
        s = self._stride_for(bank=bank, layer=layer)
        base = (wire * s + self._triad_offset(layer)) % m
        cols = [idx_list[base % m], idx_list[(base + s) % m], idx_list[(base + 2 * s) % m]]
        signs = self._bank_signs[bank]
        return self._combine_three(Q=Q, cols=cols, signs=signs)

    # -------------------- helpers: connectivity patterns --------------------
    def _pair_matching(self, layer: int) -> List[Tuple[int, int]]:
        """Disjoint near-neighbor pair matching with layer-dependent offset."""
        pairs: List[Tuple[int, int]] = []
        offset = layer % 2
        for i in range(offset, self.n_qubits - 1, 2):
            pairs.append((i, i + 1))
        # if n is odd, optionally pair last with 0 when offset==1 to keep density similar
        if self.n_qubits % 2 == 1 and offset == 1:
            pairs.append((self.n_qubits - 1, 0))
        return pairs

    def _triad_groups(self, layer: int) -> List[Tuple[int, int, int]]:
        """Disjoint near-neighbor triads with cyclic offset."""
        triads: List[Tuple[int, int, int]] = []
        off = layer % 3
        i = off
        while i + 2 < self.n_qubits:
            triads.append((i, i + 1, i + 2))
            i += 3
        return triads

    def _cz_ring(self, shift: int, sparse: bool) -> None:
        """Apply CZ ring with optional sparsity and deterministic shift."""
        n = self.n_qubits
        if n <= 1:
            return
        if sparse:
            # apply CZ on alternating edges, phase-shifted by 'shift'
            for i in range(n):
                if ((i + shift) % 2) == 0:
                    j = (i + 1) % n
                    qml.CZ(wires=[i, j])
        else:
            for i in range(n):
                j = (i + 1) % n
                qml.CZ(wires=[i, j])

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the QCal-Echo-AXY-X3-v3 quantum feature map circuit.

        The input x is assumed to be a vector in [0,1]^R (R typically 80).
        The construction is deterministic and adapts to any number of qubits.

        Args:
            x (np.ndarray): input data, shape (R,).
        """
        R = int(x.shape[0])
        Q = self._build_Q(R)
        banks = self._bank_indices(R)

        # Initial Hadamards
        for q in range(self.n_qubits):
            qml.Hadamard(wires=q)

        for l in range(self.layers):
            # Precompute per-wire projections for this layer
            a_proj = np.zeros(self.n_qubits, dtype=float)
            b_proj = np.zeros(self.n_qubits, dtype=float)
            c_proj = np.zeros(self.n_qubits, dtype=float)
            for q in range(self.n_qubits):
                va = self._bank_vector(Q=Q, banks=banks, bank='A', wire=q, layer=l)
                vb = self._bank_vector(Q=Q, banks=banks, bank='B', wire=q, layer=l)
                vc = self._bank_vector(Q=Q, banks=banks, bank='C', wire=q, layer=l)
                a_proj[q] = float(np.dot(va, x))
                b_proj[q] = float(np.dot(vb, x))
                c_proj[q] = float(np.dot(vc, x))

            # Singles Z rotations: U_Z(x)
            for q in range(self.n_qubits):
                phi = self.scale_singles * a_proj[q]
                qml.RZ(phi=phi, wires=q)

            # Pre-mixer CZ ring
            self._cz_ring(shift=l % self.n_qubits if self.n_qubits > 0 else 0, sparse=self.sparse_cz)

            # Echoed ZZ pairs with per-pair linear angles
            pairs = self._pair_matching(layer=l)
            for (i, j) in pairs:
                sign = -1.0 if ((i + j + l) % 2 == 1) else 1.0
                gamma = self.scale_pairs * (b_proj[i] + sign * b_proj[j]) / np.sqrt(2.0)
                # echoed pair: ZZ - H_i - ZZ - H_i
                qml.IsingZZ(phi=gamma, wires=[i, j])
                qml.Hadamard(wires=i)
                qml.IsingZZ(phi=gamma, wires=[i, j])
                qml.Hadamard(wires=i)

            # Triads (parity-ladder implementation), applied every triad_period layers
            if (l % self.triad_period) == 0:
                triads = self._triad_groups(layer=l)
                for (i, j, k) in triads:
                    eta = self.scale_triads * (c_proj[i] + c_proj[j] + c_proj[k]) / np.sqrt(3.0)
                    qml.CNOT(wires=[j, k])
                    qml.CNOT(wires=[i, k])
                    qml.RZ(phi=eta, wires=k)
                    qml.CNOT(wires=[i, k])
                    qml.CNOT(wires=[j, k])

            # Post-mixer CZ ring with a shifted pattern
            self._cz_ring(shift=(l + 1) % self.n_qubits if self.n_qubits > 0 else 0, sparse=self.sparse_cz)

        # Optional fixed non-Clifford layer to avoid excessive classical simulability
        if self.add_global_T:
            for q in range(self.n_qubits):
                qml.RZ(phi=np.pi / 4.0, wires=q)
