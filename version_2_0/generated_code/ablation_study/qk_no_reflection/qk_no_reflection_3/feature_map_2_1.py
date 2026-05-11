import numpy as np
import pennylane as qml
from typing import List, Tuple
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class BCPGPaleyFeatureMap(BaseFeatureMap):
    """BCPG-Paley: Basis-Cycled Phase-Gadget Paley Feature Map.

    Qubit-count agnostic, linear data upload with sparse Paley-signed projections,
    multi-frequency dithering, layer-wise permutations, and basis-cycled phase gadgets.

    Args:
        n_qubits (int): total number of qubits (data qubits + optional ancilla qubits).
        fan_in (int, optional): number of nonzero features per sparse projection (m). Defaults to 6.
        zeta (float, optional): phase-gadget strength for two-qubit interactions. Defaults to np.pi/8.
        ancilla_qubits (int, optional): number of ancilla qubits reserved for heads (default 0 -> disabled).
    """

    # fixed design constants
    FEATURE_DIM: int = 80
    GAMMA_CYCLE: Tuple[float, ...] = (np.pi / 3, 2 * np.pi / 3, np.pi)
    ETA_CYCLE: Tuple[float, ...] = (np.pi / 5, 2 * np.pi / 5, 3 * np.pi / 5)

    # all integers 1..79 coprime with 80 (phi(80)=32). Precomputed for determinism.
    COPRIMES_80: Tuple[int, ...] = (
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
        41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
    )

    def __init__(self, n_qubits: int, fan_in: int = 6, zeta: float = np.pi / 8, ancilla_qubits: int = 0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.fan_in: int = int(max(1, fan_in))
        self.zeta: float = float(zeta)
        # optional ancillas for future head superposition (default disabled)
        self.ancilla_qubits: int = int(max(0, ancilla_qubits))
        if self.ancilla_qubits > self.n_qubits:
            self.ancilla_qubits = 0  # safeguard

    # ------------------------ helper utilities ------------------------
    def _data_and_ancilla_wires(self) -> Tuple[List[int], List[int]]:
        Q = max(0, self.n_qubits - self.ancilla_qubits)
        data_wires = list(range(Q))
        anc_wires = list(range(Q, Q + self.ancilla_qubits))
        return data_wires, anc_wires

    @staticmethod
    def _next_pow2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    @staticmethod
    def _walsh_row(m: int, row_id: int) -> List[int]:
        """Generate ±1 signs from a Sylvester–Hadamard row (length power-of-two),
        then truncate to length m. Deterministic for given row_id.
        """
        M = BCPGPaleyFeatureMap._next_pow2(m)
        k = int(row_id % M)
        # Sylvester order: H_{r,c} = (-1)^{<r,c>} using bitwise dot-parity
        signs = []
        for c in range(M):
            rc = k & c
            # parity of rc
            parity = 0
            while rc:
                parity ^= (rc & 1)
                rc >>= 1
            signs.append(-1 if parity else 1)
        return signs[:m]

    def _sparse_index_set(self, head: int, layer: int, qubit_pos: int, axis_val: int, m: int) -> Tuple[List[int], List[int]]:
        """Latin-style sparse indices and Paley signs for a slot s=(head,layer,qubit,axis)."""
        stride_idx = (head * 23 + axis_val * 19 + layer * 13 + qubit_pos * 7 + 5) % len(self.COPRIMES_80)
        stride = self.COPRIMES_80[stride_idx]
        base = (head * 11 + axis_val * 17 + layer * 29 + qubit_pos * 31) % self.FEATURE_DIM
        idxs = [int((base + r * stride) % self.FEATURE_DIM) for r in range(m)]
        # Paley-modulated signs from Sylvester row, truncated
        row_id = (head * 3 + axis_val + layer + qubit_pos) & 0xFFFF
        signs = self._walsh_row(m=m, row_id=row_id)
        return idxs, signs

    def _proj_angle(self, x: np.ndarray, idxs: List[int], signs: List[int], scale: float) -> float:
        # L1-normalized linear projection, balanced by signs
        s = 0.0
        for i, sg in zip(idxs, signs):
            s += float(sg) * float(x[i])
        m = max(1, len(idxs))
        return scale * (s / m)

    def _edges(self, data_wires: List[int], graph_type: int) -> List[Tuple[int, int]]:
        Q = len(data_wires)
        if Q < 2:
            return []
        edges: List[Tuple[int, int]] = []
        if graph_type == 0:  # ring
            for i in range(Q):
                edges.append((data_wires[i], data_wires[(i + 1) % Q]))
        elif graph_type == 1:  # distance-2 ring
            jump = 2 % Q
            for i in range(Q):
                edges.append((data_wires[i], data_wires[(i + jump) % Q]))
        else:  # expander-like: two incommensurate jumps coprime with Q
            def coprime(a: int, b: int) -> bool:
                from math import gcd
                return gcd(a, b) == 1

            # choose two small coprime jumps distinct from 1 and 2 (if possible)
            k1 = None
            for k in range(max(3, Q // 3), Q):
                if coprime(k, Q):
                    k1 = k
                    break
            if k1 is None:
                k1 = 3 if Q > 3 else 1
            k2 = None
            for k in range(max(5, Q // 2), Q):
                if k != k1 and coprime(k, Q):
                    k2 = k
                    break
            if k2 is None:
                k2 = (k1 + 2) % Q or 3

            seen = set()
            for jump in (k1 % Q, k2 % Q):
                for i in range(Q):
                    a, b = data_wires[i], data_wires[(i + jump) % Q]
                    e = (a, b) if a < b else (b, a)
                    if e not in seen:
                        seen.add(e)
                        edges.append((a, b))
        return edges

    def _permute(self, data_wires: List[int], layer: int) -> None:
        Q = len(data_wires)
        if Q < 2:
            return
        mode = layer % 3
        if mode == 0:  # cyclic shift by (layer+1)
            s = (layer + 1) % Q
            new_order = data_wires[s:] + data_wires[:s]
        elif mode == 1:  # bit-reversal
            new_order = list(reversed(data_wires))
        else:  # perfect shuffle (riffle)
            half = Q // 2
            first, second = data_wires[:half], data_wires[half:]
            new_order = []
            for i in range(max(len(first), len(second))):
                if i < len(first):
                    new_order.append(first[i])
                if i < len(second):
                    new_order.append(second[i])
        qml.Permute(permutation=new_order, wires=data_wires)

    # ------------------------ core circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the BCPG-Paley feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        # validate input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.FEATURE_DIM:
            raise ValueError(f"Expected input of shape ({self.FEATURE_DIM},), got {x.shape}.")

        data_wires, anc_wires = self._data_and_ancilla_wires()
        Q = len(data_wires)
        if Q == 0:
            return  # nothing to encode

        # optional ancilla head superposition (disabled by default). Keeping it x-independent here.
        for w in anc_wires:
            qml.Hadamard(wires=w)

        # number of layers to cover all features across Z and X axes per qubit
        L = int(np.ceil(self.FEATURE_DIM / max(1.0, 2.0 * Q)))
        m = min(self.fan_in, self.FEATURE_DIM)

        # per-head loop: default H=1 when ancilla_qubits=0 (no controlled heads for robustness)
        H = 1
        for h in range(H):
            for l in range(L):
                gamma = self.GAMMA_CYCLE[l % len(self.GAMMA_CYCLE)]
                eta = self.ETA_CYCLE[l % len(self.ETA_CYCLE)]

                # data upload: RZ then RX per qubit with sparse projections
                for qi, w in enumerate(data_wires):
                    # Z-axis projection
                    idxs_z, signs_z = self._sparse_index_set(head=h, layer=l, qubit_pos=qi, axis_val=0, m=m)
                    theta = self._proj_angle(x=x, idxs=idxs_z, signs=signs_z, scale=gamma)
                    qml.RZ(phi=theta, wires=w)
                    # X-axis projection
                    idxs_x, signs_x = self._sparse_index_set(head=h, layer=l, qubit_pos=qi, axis_val=1, m=m)
                    phi = self._proj_angle(x=x, idxs=idxs_x, signs=signs_x, scale=eta)
                    qml.RX(phi=phi, wires=w)

                # basis-cycled phase gadgets on layer-cycled graphs
                basis_sel = l % 3  # 0->ZZ, 1->XX, 2->YY
                graph_sel = l % 3  # 0->ring, 1->dist-2, 2->expander
                edges = self._edges(data_wires=data_wires, graph_type=graph_sel)
                phi_ising = 2.0 * self.zeta  # IsingXX/YY/ZZ convention uses exp(-i phi/2 * P⊗P)
                for (i, j) in edges:
                    if basis_sel == 0:
                        qml.IsingZZ(phi=phi_ising, wires=(i, j))
                    elif basis_sel == 1:
                        qml.IsingXX(phi=phi_ising, wires=(i, j))
                    else:
                        qml.IsingYY(phi=phi_ising, wires=(i, j))

                # fixed permutation after each layer
                self._permute(data_wires=data_wires, layer=l)
