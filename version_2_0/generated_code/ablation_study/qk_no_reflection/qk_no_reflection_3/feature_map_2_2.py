import numpy as np
import pennylane as qml
from typing import List, Tuple
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CLSDMHFeatureMap(BaseFeatureMap):
    """CLSD-MH: Coprime-Latin Spectrally-Dithered Multi-Head Feature Map.

    Qubit-count agnostic feature map with:
      - Latin-rectangle sparse projections using coprime strides
      - Two-axis linear data upload with spectral dithering
      - Basis-cycled phase gadgets on layer-cycled graphs with low-discrepancy angles
      - Deterministic Gray/perfect-shuffle permutations per layer

    Defaults target high accuracy on Q=10 noiseless simulators while remaining parameter-free w.r.t. training.

    Args:
        n_qubits (int): number of qubits.
        zeta_floor (float, optional): lower bound of entangler strength range. Defaults to np.pi/12.
        zeta_ceil (float, optional): upper bound of entangler strength range. Defaults to np.pi/8.
        ancilla_qubits (int, optional): number of ancilla wires reserved for multi-head superposition. Defaults to 0.
            Note: with ancilla_qubits=0 (default), a single head is used to maximize data qubits.
    """

    FEATURE_DIM: int = 80

    # cycles for single-qubit spectral dithering (deterministic, non-trainable)
    GAMMA_CYCLE: Tuple[float, ...] = (
        np.pi * 1.0,
        np.pi * (np.sqrt(2) / 2.0),
        np.pi * (np.sqrt(3) / 3.0),
    )
    ETA_CYCLE: Tuple[float, ...] = (
        np.pi * 0.5,
        np.pi * (np.sqrt(2) / 5.0),
        np.pi * (np.sqrt(5) / 8.0),
    )

    # fan-in per layer (m_ell cycle)
    FANIN_CYCLE: Tuple[int, ...] = (5, 6, 7)

    # Units modulo 80 (coprime strides)
    COPRIMES_80: Tuple[int, ...] = (
        1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
        41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
    )

    def __init__(self, n_qubits: int, zeta_floor: float = np.pi / 12, zeta_ceil: float = np.pi / 8, ancilla_qubits: int = 0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.zeta_floor: float = float(zeta_floor)
        self.zeta_ceil: float = float(zeta_ceil)
        self.ancilla_qubits: int = max(0, int(ancilla_qubits))
        if self.ancilla_qubits > self.n_qubits:
            self.ancilla_qubits = 0

    # ------------------------ helpers ------------------------
    def _split_wires(self) -> Tuple[List[int], List[int]]:
        Q = max(0, self.n_qubits - self.ancilla_qubits)
        return list(range(Q)), list(range(Q, Q + self.ancilla_qubits))

    @staticmethod
    def _van_der_corput(n: int, base: int = 2) -> float:
        """Van der Corput radical inverse sequence in given base (n>=1)."""
        vdc = 0.0
        denom = 1.0
        x = n
        while x > 0:
            x, rem = divmod(x, base)
            denom *= base
            vdc += rem / denom
        return vdc

    @staticmethod
    def _next_pow2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    @staticmethod
    def _walsh_row(length: int, row_id: int) -> List[int]:
        """Paley/Sylvester-Hadamard row signs of given length (truncate power-of-two row)."""
        M = CLSDMHFeatureMap._next_pow2(length)
        k = int(row_id % M)
        signs = []
        for c in range(M):
            t = k & c
            parity = 0
            while t:
                parity ^= (t & 1)
                t >>= 1
            signs.append(-1 if parity else 1)
        return signs[:length]

    def _latin_slot_indices(self, H: int, L: int, Q: int, h: int, l: int, qpos: int, axis: int, m: int) -> Tuple[List[int], List[int]]:
        """Latin-rectangle style index set and Paley signs for one slot s=(h,l,q,axis)."""
        # Global slot index to evenly stagger bases and strides across all slots
        slot_index = ((h * L + l) * Q + qpos) * 2 + axis  # packed
        # distinct coprime stride per slot
        stride_idx = (slot_index * 13 + 7 * axis + 3 * h) % len(self.COPRIMES_80)
        a = self.COPRIMES_80[stride_idx]
        # staggered base to equalize coverage
        base = (slot_index * m) % self.FEATURE_DIM
        idxs = [int((base + r * a) % self.FEATURE_DIM) for r in range(m)]
        # disjoint Paley/Hadamard rows for sign balance
        sign_row = (5 * h + 3 * l + 7 * qpos + axis) & 0xFFFF
        signs = self._walsh_row(length=m, row_id=sign_row)
        return idxs, signs

    def _proj_angle(self, x: np.ndarray, idxs: List[int], signs: List[int], scale: float) -> float:
        acc = 0.0
        for i, s in zip(idxs, signs):
            acc += float(s) * float(x[i])
        m = max(1, len(idxs))
        return scale * (acc / m)

    def _edges(self, wires: List[int], graph_type: int) -> List[Tuple[int, int]]:
        Q = len(wires)
        if Q < 2:
            return []
        edges: List[Tuple[int, int]] = []
        if graph_type == 0:  # ring
            for i in range(Q):
                edges.append((wires[i], wires[(i + 1) % Q]))
        elif graph_type == 1:  # distance-2 ring
            jump = 2 % Q
            for i in range(Q):
                edges.append((wires[i], wires[(i + jump) % Q]))
        else:  # sparse expander-like: two coprime jumps
            from math import gcd
            # choose two jumps depending on Q for dispersion
            j1 = max(3, Q // 3)
            while j1 < Q and gcd(j1, Q) != 1:
                j1 += 1
            if j1 >= Q:
                j1 = 3 if Q > 3 else 1
            j2 = max(5, Q // 2)
            while j2 < Q and (gcd(j2, Q) != 1 or j2 == j1):
                j2 += 1
            if j2 >= Q:
                j2 = (j1 + 2) % Q or 3
            seen = set()
            for jump in (j1 % Q, j2 % Q):
                for i in range(Q):
                    a, b = wires[i], wires[(i + jump) % Q]
                    e = (a, b) if a < b else (b, a)
                    if e not in seen:
                        seen.add(e)
                        edges.append((a, b))
        return edges

    def _permute_layer(self, wires: List[int], layer: int) -> None:
        Q = len(wires)
        if Q < 2:
            return
        if layer % 2 == 0:
            # Gray-order permutation: sort wires by Gray(i) = i^(i>>1)
            gray_pairs = [(i ^ (i >> 1), w) for i, w in enumerate(wires)]
            gray_pairs.sort(key=lambda t: t[0])
            order = [w for _, w in gray_pairs]
        else:
            # perfect shuffle (riffle)
            half = Q // 2
            left, right = wires[:half], wires[half:]
            order = []
            for i in range(max(len(left), len(right))):
                if i < len(left):
                    order.append(left[i])
                if i < len(right):
                    order.append(right[i])
        qml.Permute(permutation=order, wires=wires)

    # ------------------------ core circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for CLSD-MH feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.FEATURE_DIM:
            raise ValueError(f"Expected input of shape ({self.FEATURE_DIM},), got {x.shape}.")

        data_wires, anc_wires = self._split_wires()
        Q = len(data_wires)
        if Q == 0:
            return

        # Prepare ancilla head superposition if any (x-independent). No head-dependent controls by default.
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # layers: ensure both axes touch all 80 features early
        L = int(np.ceil(self.FEATURE_DIM / max(1.0, 2.0 * Q)))

        # per-head loop: default H = 1 unless ancillas are provided
        H = 1 if len(anc_wires) == 0 else (1 << len(anc_wires))

        for h in range(H):
            for l in range(L):
                m_l = self.FANIN_CYCLE[l % len(self.FANIN_CYCLE)]
                gamma_l = self.GAMMA_CYCLE[l % len(self.GAMMA_CYCLE)]
                eta_l = self.ETA_CYCLE[l % len(self.ETA_CYCLE)]

                # two-axis data upload
                for qpos, w in enumerate(data_wires):
                    # Z-axis projection
                    idxs_z, signs_z = self._latin_slot_indices(H=H, L=L, Q=Q, h=h, l=l, qpos=qpos, axis=0, m=m_l)
                    theta = self._proj_angle(x=x, idxs=idxs_z, signs=signs_z, scale=gamma_l)
                    qml.RZ(phi=theta, wires=w)
                    # X-axis projection
                    idxs_x, signs_x = self._latin_slot_indices(H=H, L=L, Q=Q, h=h, l=l, qpos=qpos, axis=1, m=m_l)
                    phi = self._proj_angle(x=x, idxs=idxs_x, signs=signs_x, scale=eta_l)
                    qml.RX(phi=phi, wires=w)

                # phase gadgets with low-discrepancy angle dithering
                t = self._van_der_corput(n=l + 1, base=2)
                zeta_l = self.zeta_floor + (self.zeta_ceil - self.zeta_floor) * t
                phi_ising = 2.0 * zeta_l  # Ising convention: exp(-i phi/2 * P⊗P)

                basis_sel = l % 3  # 0: ZZ, 1: XX, 2: YY
                graph_sel = l % 3  # 0: ring, 1: dist-2, 2: expander
                edges = self._edges(wires=data_wires, graph_type=graph_sel)
                for (i, j) in edges:
                    if basis_sel == 0:
                        qml.IsingZZ(phi=phi_ising, wires=(i, j))
                    elif basis_sel == 1:
                        qml.IsingXX(phi=phi_ising, wires=(i, j))
                    else:
                        qml.IsingYY(phi=phi_ising, wires=(i, j))

                # layer permutation to diversify pairings
                self._permute_layer(wires=data_wires, layer=l)
