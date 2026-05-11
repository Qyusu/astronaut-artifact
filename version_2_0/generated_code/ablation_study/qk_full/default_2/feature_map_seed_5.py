import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class SRLCQFMFeatureMap(BaseFeatureMap):
    """Stabilizer-Redundant Linear Code Feature Map (SRLC-QFM).

    Encodes redundant, sparse parity-like linear combinations (y = G x) with
    fixed stabilizer-style CZ star entanglers. Works for any number of qubits Q.

    Args:
        n_qubits (int): total number of qubits (all used as data/work qubits).
        redundancy (float, optional): rows-per-feature ratio for G (M ≈ redundancy * 80).
            Values are clipped to [1.5, 3.0]. Defaults to 2.0 (M=160 for 80 features).
        row_weight (int, optional): number of nonzero entries per generator row (sparsity).
            Defaults to 6.
        layers (Optional[int], optional): number of data re-uploading layers; if None,
            set to ceil(M / (2*Q)). Defaults to None.
        gamma (float, optional): scale for RZ angles. Defaults to np.pi.
        eta (float, optional): scale for RX angles. Defaults to np.pi/2.
        stars_per_layer (int, optional): number of CZ-star centers per layer (stabilizer checks).
            Defaults to 2.
        seed (int, optional): RNG seed for deterministic construction. Defaults to 19.
    """

    def __init__(
        self,
        n_qubits: int,
        redundancy: float = 2.0,
        row_weight: int = 6,
        layers: Optional[int] = None,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        stars_per_layer: int = 2,
        seed: int = 19,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.seed: int = int(seed)
        self.row_weight: int = int(max(2, row_weight))
        self.redundancy: float = float(np.clip(redundancy, 1.5, 3.0))
        self.stars_per_layer: int = int(max(1, stars_per_layer))

        # wires: all are work/data
        self.work_wires: List[int] = list(range(self.n_qubits))
        self.Q: int = len(self.work_wires)

        # generator rows count
        self.M: int = int(max(self.n_features, int(round(self.redundancy * self.n_features))))

        # number of layers; ensure coverage of all rows across Rx/Rz slots
        if layers is None:
            self.L: int = int(max(1, int(np.ceil(self.M / max(1, 2 * self.Q)))))
        else:
            self.L = int(max(1, layers))

        # build sparse generator rows as lists of (feature_idx, sign) with balanced coverage
        self.rows: List[List[Tuple[int, int]]] = self._build_generator_rows()

        # precompute assignment of row indices to [L][Q] for RZ and RX streams
        self.assign_rz: List[List[int]]
        self.assign_rx: List[List[int]]
        self.assign_rz, self.assign_rx = self._assign_rows_to_slots()

    def feature_map(self, x: np.ndarray) -> None:
        """Create the SRLC-QFM circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        # input safety
        if x.shape[0] < self.n_features:
            x_in = np.zeros(self.n_features, dtype=float)
            x_in[: x.shape[0]] = x
        else:
            x_in = x[: self.n_features]

        # initial mixing
        for w in self.work_wires:
            qml.H(wires=w)

        # layers of uploads and stabilizer star entanglers
        for l in range(self.L):
            # data re-uploading: per-qubit RZ (row u) and RX (row v)
            for qi, w in enumerate(self.work_wires):
                u = self.assign_rz[l][qi]
                v = self.assign_rx[l][qi]
                phi_z = self.gamma * float(sum(sign * float(x_in[idx]) for idx, sign in self.rows[u]))
                phi_x = self.eta * float(sum(sign * float(x_in[idx]) for idx, sign in self.rows[v]))
                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)

            # stabilizer-like CZ stars: partition wires into groups, star within each group
            groups = self._star_groups(Q=self.Q, L=self.L, l=l, stars_per_layer=self.stars_per_layer)
            for group in groups:
                if len(group) <= 1:
                    continue
                center = group[0]
                for t in group[1:]:
                    qml.CZ(wires=[self.work_wires[center], self.work_wires[t]])

    # -------------------- construction helpers --------------------
    def _build_generator_rows(self) -> List[List[Tuple[int, int]]]:
        """Construct M sparse rows with near-uniform coverage of features and balanced signs."""
        rng = np.random.default_rng(self.seed)
        M = self.M
        k = self.row_weight
        n = self.n_features

        # target total picks = M * k; build a pool that repeats features approximately evenly
        total = M * k
        reps = int(np.ceil(total / n))
        pool = np.tile(np.arange(n), reps)[:total]
        rng.shuffle(pool)

        rows: List[List[Tuple[int, int]]] = []
        ptr = 0
        for _ in range(M):
            idxs = pool[ptr : ptr + k]
            ptr += k
            # ensure uniqueness within the row
            uniq = list(dict.fromkeys(map(int, idxs)))
            # if collisions reduced count, top-up with random unused indices
            while len(uniq) < k:
                cand = int(rng.integers(0, n))
                if cand not in uniq:
                    uniq.append(cand)
            # balanced random signs
            signs = np.ones(len(uniq), dtype=int)
            signs[: len(uniq) // 2] = -1
            rng.shuffle(signs)
            rows.append([(int(i), int(s)) for i, s in zip(uniq, signs)])
        return rows

    def _assign_rows_to_slots(self) -> Tuple[List[List[int]], List[List[int]]]:
        """Map row indices to per-layer, per-qubit Rx/Rz slots with decorrelated streams."""
        rng = np.random.default_rng(self.seed + 12345)
        order = np.arange(self.M)
        rng.shuffle(order)
        # decorrelate Rx stream by offset
        offset = max(1, self.M // 2)

        rz: List[List[int]] = []
        rx: List[List[int]] = []
        for l in range(self.L):
            rz_layer: List[int] = []
            rx_layer: List[int] = []
            for qi in range(self.Q):
                base = l * self.Q + qi
                u = int(order[base % self.M])
                v = int(order[(base + offset) % self.M])
                rz_layer.append(u)
                rx_layer.append(v)
            rz.append(rz_layer)
            rx.append(rx_layer)
        return rz, rx

    @staticmethod
    def _star_groups(Q: int, L: int, l: int, stars_per_layer: int) -> List[List[int]]:
        """Create star groups by rotating wire indices each layer and slicing into chunks.

        Returns a list of groups (as lists of qubit indices in [0, Q)). First element is center.
        """
        if Q <= 1:
            return []
        s = max(1, min(stars_per_layer, Q))
        # rotate indices to diversify topology across layers
        rot = l % Q
        order = [(i + rot) % Q for i in range(Q)]
        # split into s contiguous chunks as evenly as possible
        groups: List[List[int]] = []
        sizes = SRLCQFMFeatureMap._even_partition_sizes(Q, s)
        ptr = 0
        for size in sizes:
            groups.append(order[ptr : ptr + size])
            ptr += size
        return groups

    @staticmethod
    def _even_partition_sizes(total: int, parts: int) -> List[int]:
        base = total // parts
        rem = total % parts
        return [base + (1 if i < rem else 0) for i in range(parts)]
