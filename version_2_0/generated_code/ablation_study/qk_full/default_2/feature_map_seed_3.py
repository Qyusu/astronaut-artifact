import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class GSPCQFMFeatureMap(BaseFeatureMap):
    """Group-Symmetrized Permutation-Covariant Feature Map (GSPC-QFM).

    This feature map coherently symmetrizes data encodings across a small set of
    permutations G of the 80 PCA features using an ancilla register prepared in
    uniform superposition. Each permutation head applies linear Rx/Rz encodings
    of permuted features, interleaved with fixed, data-independent entanglers.

    Args:
        n_qubits (int): total number of qubits (ancilla + work).
        n_permutations (int, optional): desired size of permutation set |G|. Rounded up to
            the nearest power-of-two for coherent multiplexing. Defaults to 4.
        layers (Optional[int], optional): number of data re-uploading layers; if None, set to
            ceil(80 / (2*Q)), where Q is the number of work qubits. Defaults to None.
        gamma (float, optional): scale for RZ angles. Defaults to np.pi.
        eta (float, optional): scale for RX angles. Defaults to np.pi/2.
        seed (int, optional): RNG seed for deterministic construction. Defaults to 11.
    """

    def __init__(
        self,
        n_qubits: int,
        n_permutations: int = 4,
        layers: Optional[int] = None,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        seed: int = 11,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.seed: int = int(seed)

        # Determine ancilla/work split from desired number of permutations
        desired_G = max(1, int(n_permutations))
        m = int(np.ceil(np.log2(desired_G))) if desired_G > 1 else 0
        # ensure at least one work qubit remains
        if m >= self.n_qubits:
            m = max(0, self.n_qubits - 1)
        self.m: int = m
        self.M: int = 1 << self.m  # actual number of permutation heads

        # Wire layout
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))
        self.Q: int = len(self.work_wires)
        if self.Q == 0:
            # fallback if no room for ancilla
            self.m = 0
            self.M = 1
            self.ancilla_wires = []
            self.work_wires = list(range(self.n_qubits))
            self.Q = len(self.work_wires)

        # Number of layers such that 2*Q*L >= 80
        if layers is None:
            self.L: int = int(max(1, int(np.ceil(self.n_features / max(1, 2 * self.Q)))))
        else:
            self.L = int(max(1, layers))

        # Precompute base slot assignments (distinct indices for RZ and RX per slot)
        rng = np.random.default_rng(self.seed)
        base_order = np.arange(self.n_features)
        rng.shuffle(base_order)
        self.base_idx_z: List[List[int]] = [[0 for _ in range(self.Q)] for _ in range(self.L)]
        self.base_idx_x: List[List[int]] = [[0 for _ in range(self.Q)] for _ in range(self.L)]
        slot = 0
        for l in range(self.L):
            for qi in range(self.Q):
                self.base_idx_z[l][qi] = int(base_order[slot % self.n_features]); slot += 1
                self.base_idx_x[l][qi] = int(base_order[slot % self.n_features]); slot += 1

        # Build permutation set G of size M (power-of-two), cycling if desired_G < M
        self.permutations: List[np.ndarray] = self._build_permutations(M=self.M, desired_G=desired_G)

        # Fixed entangler schedule per layer: alternate ring and distance-2 CZ
        self.entanglers: List[List[Tuple[int, int]]] = []
        for l in range(self.L):
            if l % 2 == 0:
                self.entanglers.append(self._ring_edges(self.Q))
            else:
                self.entanglers.append(self._distance_k_edges(self.Q, dist=2))

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the GSPC-QFM feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        # Input safety
        if x.shape[0] < self.n_features:
            x_in = np.zeros(self.n_features, dtype=float)
            x_in[: x.shape[0]] = x
        else:
            x_in = x[: self.n_features]

        # Prepare ancilla superposition over permutation heads
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)
        # Put work register into superposition
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        # Layered structure: fixed entangler then head-controlled encoders
        for l in range(self.L):
            # Fixed, data-independent entanglers (identical across heads)
            for (u, v) in self.entanglers[l]:
                if self.Q >= 2 and u != v:
                    qml.CZ(wires=[self.work_wires[u], self.work_wires[v]])

            # Apply each head's encoder conditioned on ancilla state
            for g in range(self.M):
                if self.m > 0:
                    bits = self._int_to_bits(g, self.m)
                    RZc = qml.ctrl(qml.RZ, control=self.ancilla_wires, control_values=bits)
                    RXc = qml.ctrl(qml.RX, control=self.ancilla_wires, control_values=bits)
                else:
                    RZc = qml.RZ
                    RXc = qml.RX

                perm = self.permutations[g]
                for qi, w in enumerate(self.work_wires):
                    jz = self.base_idx_z[l][qi]
                    jx = self.base_idx_x[l][qi]
                    phi_z = self.gamma * float(x_in[int(perm[jz])])
                    phi_x = self.eta * float(x_in[int(perm[jx])])
                    RZc(phi=phi_z, wires=w)
                    RXc(phi=phi_x, wires=w)

    # -------------------- helpers --------------------
    @staticmethod
    def _int_to_bits(val: int, width: int) -> List[int]:
        return [int((val >> i) & 1) for i in range(width)] if width > 0 else []

    @staticmethod
    def _ring_edges(Q: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        return [(i, (i + 1) % Q) for i in range(Q)]

    @staticmethod
    def _distance_k_edges(Q: int, dist: int = 2) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        pairs = set()
        for i in range(Q):
            j = (i + dist) % Q
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
        return list(pairs)

    def _build_permutations(self, M: int, desired_G: int) -> List[np.ndarray]:
        """Construct a list of M permutations over n_features.

        Mix cyclic shifts and neighbor swaps. If desired_G < M, repeat patterns to fill M.
        """
        perms: List[np.ndarray] = []
        base_shift = 5  # small shift to capture local invariance
        for k in range(max(M, desired_G)):
            shift = (k * base_shift) % self.n_features
            perm = (np.arange(self.n_features) + shift) % self.n_features
            if k % 2 == 1:
                # apply local neighbor swaps after shift
                perm2 = perm.copy()
                for i in range(0, self.n_features, 2):
                    a = i
                    b = i + 1 if i + 1 < self.n_features else i
                    perm2[a], perm2[b] = perm[b], perm[a]
                perm = perm2
            perms.append(perm.astype(int))
        # truncate or tile to exactly M
        if len(perms) >= M:
            return perms[:M]
        else:
            extra = []
            idx = 0
            while len(perms) + len(extra) < M:
                extra.append(perms[idx % len(perms)].copy())
                idx += 1
            return perms + extra
