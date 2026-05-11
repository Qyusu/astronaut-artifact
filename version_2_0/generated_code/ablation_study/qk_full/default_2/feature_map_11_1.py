import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class TwoH_OPS_Latin_PB3_ALTMB_v3(BaseFeatureMap):
    """2H-OPS-Latin-PB3-ALTMB-v3 Feature Map.

    Implements a two-head (Z/X) orthonormal-projection style (OPS) feature map
    with virtual sparsity via grouped linear aggregation, block-packed tiling,
    permutation-aware entanglers, and Latin-style reserved singletons.

    The circuit is deterministic, linear in features, and scalable in qubit count.

    Args:
        n_qubits (int): Number of qubits (wires) available on the device.
        layers (int, optional): Total number of block-packed layers. Defaults to 8.
        gamma_z (float, optional): Global encoding scale for Z-head. Defaults to 1.7.
        gamma_x (float, optional): Global encoding scale for X-head. Defaults to 1.7.
        groups (int, optional): Number of deterministic feature groups (g). Defaults to 16.
        micro_f (int, optional): Groups touched per micro-block (f). Defaults to 4.
        entangle (bool, optional): Whether to apply entanglers after each layer. Defaults to True.
        permute (bool, optional): Whether to apply active-range permutations per layer. Defaults to True.
        singles_per_head (Optional[int], optional): Count of reserved singleton coordinates per head.
            If None, a default is chosen based on n_qubits and groups. Defaults to None.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 8,
        gamma_z: float = 1.7,
        gamma_x: float = 1.7,
        groups: int = 16,
        micro_f: int = 4,
        entangle: bool = True,
        permute: bool = True,
        singles_per_head: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.gamma_z: float = float(gamma_z)
        self.gamma_x: float = float(gamma_x)
        # PCA-compressed feature count
        self.N: int = 80

        # group configuration (virtual sparsity)
        self.groups: int = int(max(1, min(groups, self.N)))
        self.micro_f: int = int(max(1, min(micro_f, self.groups)))
        self.T_micro: int = int(np.ceil(self.groups / self.micro_f))  # micro-blocks per row

        # layer ops
        self.entangle: bool = bool(entangle)
        self.permute: bool = bool(permute)

        # default singleton count per head
        if singles_per_head is None:
            self.singles_per_head: int = int(min(self.n_qubits, max(4, self.groups // 2)))
        else:
            self.singles_per_head: int = int(max(0, min(singles_per_head, self.N)))

        # deterministic signs s_j
        self.signs: np.ndarray = np.array([1 if (j % 2 == 0) else -1 for j in range(self.N)], dtype=float)

        # build groups (contiguous partition, near-equal sizes)
        self.group_indices: List[np.ndarray] = self._build_groups(self.N, self.groups)
        self.group_sizes: np.ndarray = np.array([len(idx) for idx in self.group_indices], dtype=float)

        # build deterministic bank seeds and obtain orthonormal banks via Householder-QR with positive diagonal
        A_dct: np.ndarray = self._dct2_matrix(self.N)
        A_paley: np.ndarray = self._paley_like_matrix(self.N)
        self.Qz: np.ndarray = self._householder_qr_positive(A_dct)   # Z-head bank
        self.Qx: np.ndarray = self._householder_qr_positive(A_paley) # X-head bank

        # precompute group-averaged weights u_k per row for both heads
        self.u_z: np.ndarray = self._precompute_group_weights(self.Qz, self.signs, self.group_indices)
        self.u_x: np.ndarray = self._precompute_group_weights(self.Qx, self.signs, self.group_indices)

        # Latin-style reserved singletons (disjoint per head, balanced across groups)
        self.singletons_z: List[int]
        self.singletons_x: List[int]
        self.singletons_z, self.singletons_x = self._latin_singletons(self.singles_per_head)

    # ----------------------- helper builders -----------------------
    def _build_groups(self, N: int, g: int) -> List[np.ndarray]:
        sizes = [N // g + (1 if i < (N % g) else 0) for i in range(g)]
        groups: List[np.ndarray] = []
        start = 0
        for sz in sizes:
            groups.append(np.arange(start, start + sz, dtype=int))
            start += sz
        return groups

    def _dct2_matrix(self, N: int) -> np.ndarray:
        # Orthonormal DCT-II rows
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        M = np.cos(np.pi * (n + 0.5) * k / N)
        alpha = np.sqrt(2.0 / N) * np.ones((N, 1))
        alpha[0, 0] = 1.0 / np.sqrt(N)
        return alpha * M

    def _paley_like_matrix(self, N: int) -> np.ndarray:
        # Deterministic ±1 pattern inspired by Walsh-Paley using bit parities
        mat = np.empty((N, N), dtype=float)
        for r in range(N):
            for c in range(N):
                parity = bin((r + 1) & (c + 1)).count("1") % 2
                mat[r, c] = -1.0 if parity == 1 else 1.0
        # add mild frequency tilt to increase diversity deterministically
        k = np.arange(N)[:, None]
        n = np.arange(N)[None, :]
        tilt = 0.25 * np.cos(2 * np.pi * (k + 1) * (n + 1) / (N + 1))
        return mat + tilt

    def _householder_qr_positive(self, A: np.ndarray) -> np.ndarray:
        # Deterministic QR with positive diagonal in R
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d[np.newaxis, :]
        return Q

    def _precompute_group_weights(
        self,
        Qbank: np.ndarray,
        signs: np.ndarray,
        groups: List[np.ndarray],
    ) -> np.ndarray:
        N, _ = Qbank.shape
        g = len(groups)
        u = np.zeros((N, g), dtype=float)
        rs = Qbank * signs[np.newaxis, :]
        for r in range(N):
            for k, idx in enumerate(groups):
                # mean over group (exact reconstruction across micro-blocks)
                u[r, k] = np.mean(rs[r, idx]) if len(idx) > 0 else 0.0
        return u

    def _latin_singletons(self, count_per_head: int) -> Tuple[List[int], List[int]]:
        # Choose representative indices per group in a Latin-like, offset manner for Z/X
        reps = []
        # one representative per group (first element)
        for idx in self.group_indices:
            if len(idx) > 0:
                reps.append(int(idx[0]))
        # extend cyclically to reach desired count
        def extend_to(replist: List[int], count: int) -> List[int]:
            if len(replist) == 0:
                return []
            out = []
            i = 0
            while len(out) < count:
                out.append(replist[i % len(replist)])
                i += 1
            return out

        base_z = [int(gidx[0]) for gidx in self.group_indices if len(gidx) > 0]
        base_x = [int(gidx[1 % len(gidx)]) if len(gidx) > 1 else int(gidx[0]) for gidx in self.group_indices if len(gidx) > 0]
        # ensure disjointness where possible by skipping overlaps while filling
        z_list = []
        x_list = []
        i = 0
        while len(z_list) < count_per_head or len(x_list) < count_per_head:
            if len(z_list) < count_per_head and i < len(base_z):
                cand = base_z[i]
                if cand not in z_list:
                    z_list.append(cand)
            if len(x_list) < count_per_head and i < len(base_x):
                candx = base_x[i]
                if candx not in x_list and candx not in z_list:
                    x_list.append(candx)
            i += 1
            if i >= max(len(base_z), len(base_x)) and (len(z_list) < count_per_head or len(x_list) < count_per_head):
                # cycle through remaining coordinates deterministically
                for gidx in self.group_indices:
                    for c in gidx:
                        if len(z_list) < count_per_head and (c not in z_list) and (c not in x_list):
                            z_list.append(int(c))
                        if len(x_list) < count_per_head and (c not in x_list) and (c not in z_list):
                            x_list.append(int(c))
                        if len(z_list) >= count_per_head and len(x_list) >= count_per_head:
                            break
                    if len(z_list) >= count_per_head and len(x_list) >= count_per_head:
                        break
        return z_list, x_list

    # ----------------------- feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare shifted features and group means
        assert x is not None
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.N:
            raise ValueError(f"Expected x shape ({self.N},), got {x.shape}")
        xt = x - 0.5

        # precompute group means of features
        g_means = np.zeros(self.groups, dtype=float)
        for k, idx in enumerate(self.group_indices):
            if len(idx) > 0:
                g_means[k] = float(np.mean(xt[idx]))
            else:
                g_means[k] = 0.0

        # derive per-head slot budgets
        L = self.layers
        Q = self.n_qubits
        layers_z = (L + 1) // 2  # even-indexed layers: 0,2,4,...
        layers_x = L // 2        # odd-indexed layers: 1,3,5,...
        total_slots_z = layers_z * Q
        total_slots_x = layers_x * Q
        singles_z = min(self.singles_per_head, total_slots_z)
        singles_x = min(self.singles_per_head, total_slots_x)
        micro_slots_z = max(0, total_slots_z - singles_z)
        micro_slots_x = max(0, total_slots_x - singles_x)
        rows_z = min(self.N, micro_slots_z // self.T_micro) if self.T_micro > 0 else 0
        rows_x = min(self.N, micro_slots_x // self.T_micro) if self.T_micro > 0 else 0

        # counters
        s_count_z = 0
        s_count_x = 0
        m_index_z = 0  # global micro index (row = m_index // T, t = m_index % T)
        m_index_x = 0

        # apply layers with block-packed tiling and active-range aware permutations/entanglers
        for layer in range(L):
            # determine head for this layer
            z_head = (layer % 2 == 0)
            gamma = self.gamma_z if z_head else self.gamma_x
            # active subarray by block-pack (for remainder layers if any)
            # With fixed L*Q scheduling, active_count is Q; still compute generally
            S_total = L * Q
            full_layers = S_total // Q
            remainder = S_total - full_layers * Q
            active_count = Q
            if layer == full_layers and remainder > 0:
                active_count = remainder
            elif layer > full_layers:
                active_count = 0

            # emit single-qubit encoders for this layer within active subarray [0..active_count-1]
            for pos in range(active_count):
                wire = pos
                if z_head:
                    # Z-head: prioritise singletons, then micro-blocks
                    if s_count_z < singles_z:
                        j = self.singletons_z[s_count_z % len(self.singletons_z)]
                        angle = gamma * self.signs[j] * xt[j]
                        qml.RZ(phi=angle, wires=wire)
                        s_count_z += 1
                    elif m_index_z < rows_z * self.T_micro:
                        r = m_index_z // self.T_micro
                        t = m_index_z % self.T_micro
                        start = t * self.micro_f
                        if start >= self.groups:
                            angle = 0.0
                        else:
                            end = min(self.groups, start + self.micro_f)
                            coeff = self.u_z[r, start:end]
                            angle = gamma * float(np.dot(coeff, g_means[start:end]))
                        qml.RZ(phi=angle, wires=wire)
                        m_index_z += 1
                    else:
                        qml.RZ(phi=0.0, wires=wire)
                else:
                    # X-head: prioritise singletons, then micro-blocks
                    if s_count_x < singles_x:
                        j = self.singletons_x[s_count_x % len(self.singletons_x)]
                        angle = gamma * self.signs[j] * xt[j]
                        qml.RX(phi=angle, wires=wire)
                        s_count_x += 1
                    elif m_index_x < rows_x * self.T_micro:
                        r = m_index_x // self.T_micro
                        t = m_index_x % self.T_micro
                        start = t * self.micro_f
                        if start >= self.groups:
                            angle = 0.0
                        else:
                            end = min(self.groups, start + self.micro_f)
                            coeff = self.u_x[r, start:end]
                            angle = gamma * float(np.dot(coeff, g_means[start:end]))
                        qml.RX(phi=angle, wires=wire)
                        m_index_x += 1
                    else:
                        qml.RX(phi=0.0, wires=wire)

            # entangler within active subarray
            if self.entangle and active_count >= 2:
                if layer % 2 == 0:
                    for i in range(active_count - 1):
                        qml.CNOT(wires=[i, i + 1])
                else:
                    for i in range(active_count - 1, 0, -1):
                        qml.CNOT(wires=[i, i - 1])

            # permutation aware of active range (rotate active wires; leave inactive untouched)
            if self.permute and active_count >= 2:
                shift = (layer + 1) % active_count
                active_wires = list(range(active_count))
                permuted = active_wires[shift:] + active_wires[:shift]
                qml.Permute(permutation=permuted, wires=active_wires)
