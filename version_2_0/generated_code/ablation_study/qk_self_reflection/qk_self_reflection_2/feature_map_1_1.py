import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple, List, Optional


class AMXCMRPQFMFeatureMap(BaseFeatureMap):
    """AMX-CMRP-QFM: Ancilla‑Mixed Coherent Multi‑Head Random‑Projection Feature Map (Refined).

    A data-linear, non-trainable feature map using ancilla-driven coherent mixing across heads.
    Works for any number of qubits; for n_qubits total, uses m ancillas and Q = n_qubits - m work qubits.
    Default settings target strong performance on a 10-qubit noiseless simulator.
    """

    def __init__(
        self,
        n_qubits: int,
        m_ancillas: Optional[int] = None,
        depth_L: Optional[int] = None,
        gamma: float = np.pi,
        eta: float = np.pi / 2,
        delta: float = np.pi / 3,
        fan_in_head: int = 4,
        fan_in_anc: int = 8,
        seed: int = 23,
    ) -> None:
        """Initialize the AMX-CMRP-QFM feature map.

        Args:
            n_qubits (int): total number of qubits (ancillas + work qubits)
            m_ancillas (Optional[int], optional): number of ancilla qubits for mixing; default is auto.
            depth_L (Optional[int], optional): number of encoding layers; default is ceil(80/(2*Q)).
            gamma (float, optional): global scale for RZ encodings. Defaults to pi.
            eta (float, optional): global scale for RX encodings. Defaults to pi/2.
            delta (float, optional): global scale for ancilla mixer. Defaults to pi/3.
            fan_in_head (int, optional): sparsity (fan-in) for head projections. Defaults to 4.
            fan_in_anc (int, optional): sparsity (fan-in) for ancilla projections. Defaults to 8.
            seed (int, optional): deterministic seed for pattern selection. Defaults to 23.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)

        # fixed design constants
        self.n_features: int = 80
        self.n_qubits: int = n_qubits
        self.seed: int = int(seed)

        # choose ancilla count (default aims for 10-qubit setting => m=3, Q=7)
        if m_ancillas is None:
            m_guess = min(3, max(1, n_qubits // 3))
        else:
            m_guess = int(m_ancillas)
        # ensure at least 2 work qubits remain
        m_guess = min(m_guess, max(1, n_qubits - 2))
        self.m: int = max(1, m_guess)
        self.Q: int = n_qubits - self.m
        if self.Q < 2:
            # fallback: ensure at least 2 work qubits
            self.m = max(1, n_qubits - 2)
            self.Q = n_qubits - self.m

        # depth per rule L = ceil(80/(2Q)) unless provided
        if depth_L is None:
            self.L: int = int(np.ceil(self.n_features / (2 * max(1, self.Q))))
        else:
            self.L: int = int(depth_L)
        self.L = max(1, self.L)

        # scales
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.delta: float = float(delta)

        # fan-ins
        self.f_head: int = max(1, int(fan_in_head))
        self.f_anc: int = max(1, int(fan_in_anc))

        # wire layout: ancillas first, then work wires
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.m + self.Q))

        # heads
        self.M: int = 1 << self.m  # 2^m

        # build deterministic Hadamard bank (truncated to 80 features)
        self._H = self._build_truncated_hadamard(self.n_features)
        self._H_rows = self._H.shape[0]

        # precompute sparse projection specs for ancillas and heads
        rng = np.random.RandomState(self.seed)  # deterministic
        self._anc_specs: List[Tuple[np.ndarray, np.ndarray]] = self._build_ancilla_specs(rng)
        self._head_specs_z: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._head_specs_x: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
        self._build_head_specs(rng)

    # ------------------------- helpers: structure and weights -------------------------
    def _next_pow2(self, n: int) -> int:
        k = 1
        while k < n:
            k <<= 1
        return k

    def _sylvester_hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _build_truncated_hadamard(self, n_features: int) -> np.ndarray:
        size = self._next_pow2(n_features)
        H = self._sylvester_hadamard(size)
        return H[:, :n_features].astype(int)

    def _select_indices(self, base: int, step: int, count: int, N: int) -> List[int]:
        seen = set()
        idxs: List[int] = []
        i = base % N
        s = step % N if step % N != 0 else 1
        while len(idxs) < count:
            if i not in seen:
                idxs.append(i)
                seen.add(i)
            i = (i + s) % N
        return idxs

    def _row_signs(self, row_idx: int, cols: List[int]) -> np.ndarray:
        row = self._H[row_idx]
        signs = np.array([1 if row[c] > 0 else -1 for c in cols], dtype=int)
        return signs

    def _build_ancilla_specs(self, rng: np.random.RandomState) -> List[Tuple[np.ndarray, np.ndarray]]:
        specs: List[Tuple[np.ndarray, np.ndarray]] = []
        # deterministic diversified selection using co-prime stride
        stride = 37  # co-prime with 80
        for a in range(self.m):
            base = (13 * (a + 1)) % self.n_features
            row_idx = (7 * (a + 1)) % self._H_rows
            cols = self._select_indices(base=base, step=stride, count=self.f_anc, N=self.n_features)
            signs = self._row_signs(row_idx=row_idx, cols=cols)
            specs.append((np.array(cols, dtype=int), signs))
        return specs

    def _build_head_specs(self, rng: np.random.RandomState) -> None:
        # Ensure coverage of all features across layers and axes within a head.
        stride_a = 37  # co-prime stride for Z
        stride_b = 41  # co-prime stride for X
        total_slots = self.M * self.L * self.Q
        for k in range(self.M):
            for l in range(self.L):
                for qi in range(self.Q):
                    slot = (k * self.L + l) * self.Q + qi
                    # Z-axis sparse pattern
                    base_z = (l * self.Q + qi) * self.f_head
                    row_z = (5 * slot + 3) % self._H_rows
                    cols_z = self._select_indices(base=base_z, step=stride_a, count=self.f_head, N=self.n_features)
                    signs_z = self._row_signs(row_idx=row_z, cols=cols_z)
                    self._head_specs_z[(k, l, qi)] = (np.array(cols_z, dtype=int), signs_z)
                    # X-axis sparse pattern (shifted base to balance coverage)
                    base_x = (base_z + self.n_features // 2 + k)  # depend on head k to diversify
                    row_x = (7 * slot + 11) % self._H_rows
                    cols_x = self._select_indices(base=base_x, step=stride_b, count=self.f_head, N=self.n_features)
                    signs_x = self._row_signs(row_idx=row_x, cols=cols_x)
                    self._head_specs_x[(k, l, qi)] = (np.array(cols_x, dtype=int), signs_x)

    def _angle_from_spec(self, x: np.ndarray, cols: np.ndarray, signs: np.ndarray, scale: float, norm: int) -> float:
        # all encodings are linear in x with l1 normalization by fan-in
        s = float(np.dot(signs, x[cols]))
        return scale * (s / float(norm))

    def _bitstring(self, k: int, m: int) -> List[int]:
        return [((k >> i) & 1) for i in range(m)]

    # ------------------------- helpers: entanglers and permutation -------------------------
    def _entangler_edges(self, pattern: int, Q: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if Q <= 1:
            return edges
        if pattern == 0:
            # ring nearest-neighbor
            for i in range(Q):
                j = (i + 1) % Q
                if i < j:
                    edges.append((i, j))
        elif pattern == 1:
            # distance-2
            d = 2 % Q
            if d == 0:
                d = 1
            for i in range(Q):
                j = (i + d) % Q
                if i < j:
                    edges.append((i, j))
        else:
            # simple low-degree expander-like (jump by 3 or floor(Q/2))
            jump = 3 if Q >= 4 else 1
            for i in range(Q):
                j = (i + jump) % Q
                if i < j:
                    edges.append((i, j))
        return edges

    def _apply_entangler(self, pattern: int) -> None:
        edges = self._entangler_edges(pattern=pattern, Q=self.Q)
        for i, j in edges:
            qml.CZ(wires=[self.work_wires[i], self.work_wires[j]])

    def _apply_permutation(self) -> None:
        # rotate-left by 1 via SWAP chain (data-independent)
        for i in range(len(self.work_wires) - 1):
            qml.SWAP(wires=[self.work_wires[i], self.work_wires[i + 1]])

    # ------------------------- controlled single-qubit encoder (per head, per layer) -------------------------
    def _apply_controlled_layer(self, x: np.ndarray, k: int, layer: int) -> None:
        bits = self._bitstring(k, self.m)

        def layer_ops():
            # per-wire local RX/RZ encodings for given head and layer
            for qi, w in enumerate(self.work_wires):
                cols_z, signs_z = self._head_specs_z[(k, layer, qi)]
                cols_x, signs_x = self._head_specs_x[(k, layer, qi)]
                phiz = self._angle_from_spec(x=x, cols=cols_z, signs=signs_z, scale=self.gamma, norm=self.f_head)
                phix = self._angle_from_spec(x=x, cols=cols_x, signs=signs_x, scale=self.eta, norm=self.f_head)
                qml.RZ(phi=phiz, wires=w)
                qml.RX(phi=phix, wires=w)

        ctrl_layer = qml.ctrl(layer_ops, control=self.ancilla_wires, control_values=bits)
        ctrl_layer()

    # ------------------------- feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # initialize: H on ancillas and work
        for a in self.ancilla_wires:
            qml.H(wires=a)
        for w in self.work_wires:
            qml.H(wires=w)

        # first controlled encoder: L layers
        for l in range(self.L):
            for k in range(self.M):
                self._apply_controlled_layer(x=x, k=k, layer=l)
            # entangler and fixed permutation (data-independent, same for all heads)
            self._apply_entangler(pattern=l % 3)
            self._apply_permutation()

        # ancilla mixer: H • RZ(phi_a(x)) • H on ancillas
        for a in self.ancilla_wires:
            qml.H(wires=a)
        for a_idx, a in enumerate(self.ancilla_wires):
            cols, signs = self._anc_specs[a_idx]
            phi_a = self._angle_from_spec(x=x, cols=cols, signs=signs, scale=self.delta, norm=self.f_anc)
            qml.RZ(phi=phi_a, wires=a)
        for a in self.ancilla_wires:
            qml.H(wires=a)

        # second controlled encoder: L layers
        for l in range(self.L):
            for k in range(self.M):
                self._apply_controlled_layer(x=x, k=k, layer=l)
            self._apply_entangler(pattern=l % 3)
            self._apply_permutation()
