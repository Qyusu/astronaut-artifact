import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Optional, Tuple
import pennylane as qml


class SZZHISLISFeatureMap(BaseFeatureMap):
    """SZZ-HIS-LIS: Mild Sparse-ZZ Ancilla Mixer with Head-Indexed Encoders
    and Layerwise Incommensurate Scales.

    Deterministic, linear-in-data feature map using:
    - Centered inputs x' = 2x - 1
    - Sparse ±1, ℓ1-normalized projection banks
    - Mild ancilla ZZ mixer with degree-2 expander
    - Head-indexed cyclic shifts of encoder rows

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        layers (int, optional): number of encoder layers. Defaults to 3.
        ancilla_qubits (Optional[int], optional): number of ancillas. If None,
            picked deterministically from n_qubits. Defaults to None.
        bank_size (Optional[int], optional): number of rows per axis bank B. If None,
            set to max(16, 2*Q) where Q is number of work qubits. Defaults to None.
        sparsity (Optional[int], optional): target nonzeros per projection row s. If None,
            set to 8; internally increased if needed to ensure coverage. Defaults to None.
        t_min (int, optional): minimum coverage multiplicity per axis bank. Defaults to 1.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        ancilla_qubits: Optional[int] = None,
        bank_size: Optional[int] = None,
        sparsity: Optional[int] = None,
        t_min: int = 1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = max(1, int(layers))
        # choose ancilla count deterministically if not provided
        if ancilla_qubits is None:
            if self.n_qubits >= 10:
                m = 2
            elif self.n_qubits >= 6:
                m = 2
            else:
                m = 1
        else:
            m = max(1, int(ancilla_qubits))
        if m >= self.n_qubits - 1:
            m = max(1, self.n_qubits - 2)
        self.m: int = m
        self.Q: int = self.n_qubits - self.m  # work qubits

        # bank size B and sparsity s (may be adjusted at build time based on D)
        if bank_size is None:
            self.bank_size: int = max(16, 2 * self.Q)
        else:
            self.bank_size = max(4, int(bank_size))
        if sparsity is None:
            self.sparsity: int = 8
        else:
            self.sparsity = max(2, int(sparsity))
        self.t_min: int = max(1, int(t_min))

        # ancilla mixer strengths (mild)
        self.delta1: float = np.pi / 4.0  # single-qubit Z phases
        self.delta2: float = np.pi / 12.0  # pairwise ZZ couplings

        # layerwise incommensurate cycle (c0..c3 <= 1)
        self._C_cycle: Tuple[float, ...] = (
            1.0,
            np.sqrt(2.0) / 2.0,
            np.sqrt(3.0) / 2.0,
            np.sqrt(5.0) / 3.0,
        )

        # head-index cyclic stride Δ co-prime with B (set after B known; updated on build)
        self._Delta: Optional[int] = None

        # work-qubit expander stride (odd, co-prime with Q)
        self._p_stride: int = self._smallest_odd_coprime(self.Q)

        # storage for prepared structures
        self._prepared: bool = False
        self._D: Optional[int] = None
        self._bank_t: Optional[np.ndarray] = None  # (B, D)
        self._bank_s: Optional[np.ndarray] = None  # (B, D)
        self._bank_u: Optional[np.ndarray] = None  # (B, D)
        self._anc_phi_bank: Optional[np.ndarray] = None  # (m, D)
        # ancilla pair banks built on-the-fly from deterministic generator

    # ------------------------------ helpers ------------------------------
    @staticmethod
    def _smallest_odd_coprime(Q: int) -> int:
        if Q <= 1:
            return 1
        for p in range(3, Q + 5, 2):
            if np.gcd(p, Q) == 1:
                return p
        return 1

    @staticmethod
    def _smallest_coprime(B: int) -> int:
        if B <= 1:
            return 1
        for d in range(1, B):
            if np.gcd(d, B) == 1:
                return d
        return 1

    @staticmethod
    def _l1_normalize(v: np.ndarray) -> np.ndarray:
        s = float(np.sum(np.abs(v)))
        if s == 0.0:
            return v
        return v / s

    @staticmethod
    def _nonzero_indices(vec: np.ndarray) -> List[int]:
        return list(np.nonzero(vec)[0].tolist())

    def _make_sparse_bank(self, B: int, D: int, s_target: int, start_shift: int) -> np.ndarray:
        # Ensure B*s >= D for coverage with contiguous windows
        s_eff = max(s_target, int(np.ceil(D / max(1, B))))
        stride = int(np.ceil(D / max(1, B)))
        bank = np.zeros((B, D), dtype=float)
        for r in range(B):
            start = (r * stride + start_shift) % D
            inds = [((start + t) % D) for t in range(s_eff)]
            signs = [1.0 if (r + t) % 2 == 0 else -1.0 for t in range(s_eff)]
            row = np.zeros(D, dtype=float)
            for idx, sgn in zip(inds, signs):
                row[idx] = sgn
            bank[r] = self._l1_normalize(row)
        # coverage augmentation if needed
        covered = set()
        for r in range(B):
            covered.update(self._nonzero_indices(bank[r]))
        missing = [i for i in range(D) if i not in covered]
        if missing:
            for k, feat in enumerate(missing):
                r = (B - 1 - (k % B))
                row = bank[r].copy()
                nz = self._nonzero_indices(row)
                if nz:
                    row[nz[-1]] = 0.0
                row[feat] = 1.0
                bank[r] = self._l1_normalize(row)
        return bank

    def _build_structures(self, D: int) -> None:
        B = int(self.bank_size)
        # define head stride Δ co-prime with B
        self._Delta = self._smallest_coprime(B)
        # main axis banks with different shifts
        s = int(self.sparsity)
        self._bank_t = self._make_sparse_bank(B=B, D=D, s_target=s, start_shift=0)
        self._bank_s = self._make_sparse_bank(B=B, D=D, s_target=s, start_shift=D // 3)
        self._bank_u = self._make_sparse_bank(B=B, D=D, s_target=s, start_shift=(2 * D) // 3)
        # per-axis coverage multiplicity safeguard (t_min)
        for bank in (self._bank_t, self._bank_s, self._bank_u):
            assert bank is not None
            counts = np.zeros(D, dtype=int)
            for r in range(B):
                counts += (bank[r] != 0.0).astype(int)
            deficit = np.where(counts < self.t_min)[0].tolist()
            if deficit:
                for idx, feat in enumerate(deficit):
                    r = (B - 1 - (idx % B))
                    row = bank[r].copy()
                    if row[feat] == 0.0:
                        nz = self._nonzero_indices(row)
                        if nz:
                            row[nz[-1]] = 0.0
                        row[feat] = 1.0
                        bank[r] = self._l1_normalize(row)
        # ancilla single-qubit phase bank
        s_phi = max(6, s + 2)
        self._anc_phi_bank = self._make_sparse_bank(B=self.m, D=D, s_target=s_phi, start_shift=D // 5)
        self._prepared = True
        self._D = D

    # deterministic ancilla expander edges of degree 2
    def _ancilla_edges(self) -> List[Tuple[int, int]]:
        m = self.m
        edges_set = set()
        if m >= 2:
            for a in range(m):
                b1 = (a + 1) % m
                edges_set.add(tuple(sorted((a, b1))))
        if m >= 3:
            for a in range(m):
                b2 = (a + 2) % m
                edges_set.add(tuple(sorted((a, b2))))
        edges = sorted(list(edges_set))
        return edges

    def _pair_bank_vector(self, edge_idx: int, D: int, s_pair: int) -> np.ndarray:
        # derive a deterministic sparse row for a given edge index
        start_shift = (D // 7 + 3 * edge_idx) % D
        row = self._make_sparse_bank(B=1, D=D, s_target=s_pair, start_shift=start_shift)[0]
        return row

    # apply one full encoder stack (entanglers + head-indexed controlled single-qubit rotations)
    def _apply_encoders(self, xprime: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        Q = len(work_wires)
        B = int(self.bank_size)
        assert self._bank_t is not None and self._bank_s is not None and self._bank_u is not None
        # entanglers and controlled encoders per layer
        for l in range(self.layers):
            # entanglers: CZ ring, distance-2, and expander stride
            pairs = set()
            # ring distance 1
            if Q >= 2:
                for j in range(Q):
                    a = work_wires[j]
                    b = work_wires[(j + 1) % Q]
                    if a != b:
                        pairs.add(tuple(sorted((a, b))))
            # distance 2
            if Q >= 4:
                for j in range(Q):
                    a = work_wires[j]
                    b = work_wires[(j + 2) % Q]
                    pairs.add(tuple(sorted((a, b))))
            # expander stride
            if Q >= 3:
                stride = self._p_stride % Q
                if stride != 0:
                    for j in range(Q):
                        a = work_wires[j]
                        b = work_wires[(j + stride) % Q]
                        if a != b:
                            pairs.add(tuple(sorted((a, b))))
            # apply CZs
            for a, b in sorted(pairs):
                qml.CZ(wires=[a, b])

            # layer scalars
            c_l = self._C_cycle[l % 4]
            c_lp1 = self._C_cycle[(l + 1) % 4]
            c_lp2 = self._C_cycle[(l + 2) % 4]
            # apply controlled single-qubit rotations per ancilla head
            for j, wq in enumerate(work_wires):
                base_idx = (l * Q + j) % B
                for k_idx, a_wire in enumerate(anc_wires):
                    sigma = ((k_idx * (self._Delta if self._Delta is not None else 1)) % B)
                    row_idx = (base_idx + sigma) % B
                    thx = float((np.pi / 2.0) * c_l * np.dot(self._bank_t[row_idx], xprime))
                    thz = float((np.pi) * c_lp1 * np.dot(self._bank_s[row_idx], xprime))
                    thy = float((np.pi / np.sqrt(2.0)) * c_lp2 * np.dot(self._bank_u[row_idx], xprime))
                    # controlled on ancilla a_wire
                    qml.ctrl(qml.RY, control=a_wire)(phi=thy, wires=wq)
                    qml.ctrl(qml.RZ, control=a_wire)(phi=thz, wires=wq)
                    qml.ctrl(qml.RX, control=a_wire)(phi=thx, wires=wq)

    # ------------------------------ circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        D = int(x.shape[0])
        if (not self._prepared) or (self._D is not None and self._D != D):
            self._build_structures(D)
        assert self._bank_t is not None and self._bank_s is not None and self._bank_u is not None
        assert self._anc_phi_bank is not None

        # centered input in [-1, 1]^D
        xprime = 2.0 * x.astype(float) - 1.0

        # wire partitions
        anc_wires = list(range(self.m))
        work_wires = list(range(self.m, self.n_qubits))

        # First encoder stack
        self._apply_encoders(xprime=xprime, anc_wires=anc_wires, work_wires=work_wires)

        # Ancilla mild ZZ mixer: H^m -> IsingZZ(expander) -> RZ single phases -> H^m
        for a in anc_wires:
            qml.Hadamard(wires=a)
        # pairwise couplings
        edges = self._ancilla_edges()
        s_pair = max(6, self.sparsity)
        for e_idx, (a, b) in enumerate(edges):
            v_ab = self._pair_bank_vector(edge_idx=e_idx, D=D, s_pair=s_pair)
            c_e = self._C_cycle[e_idx % 4]
            phi = float(self.delta2 * c_e * np.dot(v_ab, xprime))
            qml.IsingZZ(phi=phi, wires=[a, b])
        # single-qubit Z phases
        for a in anc_wires:
            c_a = self._C_cycle[a % 4]
            phi_a = float(self.delta1 * c_a * np.dot(self._anc_phi_bank[a], xprime))
            qml.RZ(phi=phi_a, wires=a)
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # Second encoder stack
        self._apply_encoders(xprime=xprime, anc_wires=anc_wires, work_wires=work_wires)
