import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict
import pennylane as qml


class PH2HFDEPQFM(BaseFeatureMap):
    """PH2H-FDEP-QFM (master-schedule, ordering-robust variant).

    Device-agnostic, two-head, fixed-depth, entangling-permutation quantum feature map.
    Implements a Q-independent master schedule and deterministic packing into layers of up to
    2Q slots per layer. Two heads are coherently combined using a single ancilla when enabled.

    Args:
        n_qubits (int): total number of qubits on the device. If use_ancilla=True, one qubit
            is reserved as ancilla and the remaining are work qubits.
        S_len (int, optional): length of the master schedule (number of upload slots).
            Defaults to 160 (>=80), recommended 160.
        f (int, optional): number of PCA features used per slot (subset size). Defaults to 2.
        use_ancilla (bool, optional): whether to use one ancilla qubit to form the coherent
            two-head superposition. Defaults to True.
        phi (float, optional): ancilla relative phase between heads, in radians. Defaults to 0.0.
        theta_clip (float, optional): hard clip bound for per-slot rotation magnitudes. Defaults to 0.6.
        angle_scale (float, optional): global multiplier for slot angles. Defaults to 1.0.
        apply_permutation (bool, optional): enable fixed per-layer wire permutations. Defaults to True.

    Notes:
        - Input x must be a 1D numpy array with shape (80,) and values in [0, 1].
        - No measurements are performed in this feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        S_len: int = 160,
        f: int = 2,
        use_ancilla: bool = True,
        phi: float = 0.0,
        theta_clip: float = 0.6,
        angle_scale: float = 1.0,
        apply_permutation: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.S_len: int = int(max(80, S_len))
        self.f: int = int(max(1, min(2, f)))  # restrict to {1,2}
        self.use_ancilla: bool = bool(use_ancilla)
        self.phi: float = float(phi)
        self.theta_clip: float = float(theta_clip)
        self.angle_scale: float = float(angle_scale)
        self.apply_permutation: bool = bool(apply_permutation)

        # constants
        self._N_FEATURES: int = 80
        self._H_ORDER: int = 128

        # build fixed Hadamard rows and head-specific pruning/permutations
        self._H128: np.ndarray = self._build_hadamard(self._H_ORDER)
        self._F_heads: List[np.ndarray]
        self._row_order: List[np.ndarray]
        self._feat_map_j1: List[np.ndarray]
        self._feat_map_j2: List[np.ndarray]
        (
            self._F_heads,
            self._row_order,
            self._feat_map_j1,
            self._feat_map_j2,
        ) = self._init_heads_and_feature_maps()

        # build master schedule S = [(h, axis, row)] with deterministic rules
        self._schedule: List[Dict] = self._build_master_schedule()

    # ---------------------------- public API ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the PH2H-FDEP-QFM feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # validate input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._N_FEATURES:
            raise ValueError(f"x must have shape ({self._N_FEATURES},), got {x.shape}.")

        # determine wires
        if self.use_ancilla and self.n_qubits >= 2:
            work_wires = list(range(self.n_qubits - 1))
            ancilla = self.n_qubits - 1
        else:
            work_wires = list(range(self.n_qubits))
            ancilla = None

        Q = len(work_wires)
        if Q == 0:
            # nothing to apply if no work qubits are available
            return

        # base state on work qubits
        for w in work_wires:
            qml.Hadamard(wires=w)

        if ancilla is not None:
            # prepare ancilla in (|0> + e^{i phi} |1>) / sqrt(2)
            qml.Hadamard(wires=ancilla)
            if abs(self.phi) > 0:
                qml.RZ(phi=self.phi, wires=ancilla)

            # apply head-0 conditioned on ancilla |0>
            ctrl_h0 = qml.ctrl(self._apply_head_block, control=ancilla, control_values=[0])
            ctrl_h0(x=x, head=0, work_wires=work_wires)
            # apply head-1 conditioned on ancilla |1>
            ctrl_h1 = qml.ctrl(self._apply_head_block, control=ancilla, control_values=[1])
            ctrl_h1(x=x, head=1, work_wires=work_wires)
        else:
            # fallback: sequentially apply both heads without ancilla superposition
            self._apply_head_block(x=x, head=0, work_wires=work_wires)
            self._apply_head_block(x=x, head=1, work_wires=work_wires)

    # ------------------------- internal helpers ------------------------
    def _apply_head_block(self, x: np.ndarray, head: int, work_wires: List[int]) -> None:
        Q = len(work_wires)
        twoQ = 2 * Q
        L = math.ceil(self.S_len / max(1, twoQ))

        for layer in range(L):
            s_start = layer * twoQ
            s_end = min((layer + 1) * twoQ, self.S_len)

            # rotations packed within layer
            for local_pos, s_idx in enumerate(range(s_start, s_end)):
                slot = self._schedule[s_idx]
                wire = work_wires[local_pos % Q]

                if slot["h"] != head:
                    continue

                theta = self._slot_angle(x=x, head=head, row=slot["row"], axis=slot["axis"], layer=layer)
                if theta == 0.0:
                    continue

                if slot["axis"] == "z":
                    qml.RZ(phi=theta, wires=wire)
                else:
                    qml.RX(phi=theta, wires=wire)

            # fixed entangler per layer
            self._apply_entangler(layer=layer, wires=work_wires)

            # fixed permutation per layer (optional)
            if self.apply_permutation and Q > 1:
                self._apply_permutation(layer=layer, wires=work_wires)

    def _apply_entangler(self, layer: int, wires: List[int]) -> None:
        Q = len(wires)
        if Q < 2:
            return
        pattern = layer % 3
        if pattern == 0:
            # ring CZ
            for i in range(Q):
                a = wires[i]
                b = wires[(i + 1) % Q]
                qml.CZ(wires=[a, b])
        elif pattern == 1:
            # distance-2 CZ
            for i in range(Q):
                a = wires[i]
                b = wires[(i + 2) % Q]
                qml.CZ(wires=[a, b])
        else:
            # coprime chord CZ with step chosen deterministically
            step = 3 if math.gcd(Q, 3) == 1 else 2
            for i in range(Q):
                a = wires[i]
                b = wires[(i + step) % Q]
                qml.CZ(wires=[a, b])

    def _apply_permutation(self, layer: int, wires: List[int]) -> None:
        # rotate wire order by a deterministic shift per layer
        Q = len(wires)
        if Q <= 1:
            return
        shift = (2 * layer + 1) % Q
        permuted = wires[shift:] + wires[:shift]
        qml.Permute(permutation=permuted, wires=wires)

    # --------------------- schedule and angle logic --------------------
    def _slot_angle(self, x: np.ndarray, head: int, row: int, axis: str, layer: int) -> float:
        # choose per-layer dither
        if axis == "z":
            c = math.pi / math.sqrt(2.0)
        else:
            c = (math.pi / 2.0) if (layer % 2 == 0) else (3.0 * math.pi / 5.0)

        # feature subset indices (fixed, head/row-dependent)
        j1 = int(self._feat_map_j1[head][row] % self._N_FEATURES)
        if self.f == 1:
            idxs = [j1]
            norm = 1.0
        else:
            j2 = int(self._feat_map_j2[head][row] % self._N_FEATURES)
            if j2 == j1:
                j2 = (j2 + 1) % self._N_FEATURES
            idxs = [j1, j2]
            norm = math.sqrt(2.0)

        # sparse linear projection using normalized Hadamard row entries
        v = self._F_heads[head][row, :]  # shape (80,), entries in {+/-1}/sqrt(80)
        s = 0.0
        for j in idxs:
            s += float(v[j]) * float(x[j])

        theta = (c * self.angle_scale) * (s / norm)
        # clip for robustness
        if theta > self.theta_clip:
            theta = self.theta_clip
        elif theta < -self.theta_clip:
            theta = -self.theta_clip
        return float(theta)

    def _build_master_schedule(self) -> List[Dict]:
        # Deterministic schedule: alternate heads and axes; rows cycle via head-specific row orders
        sched: List[Dict] = []
        for s in range(self.S_len):
            h = s % 2  # alternate heads 0,1,0,1,...
            # alternate axes in pairs across layers: z, x, z, x, ...
            axis = "z" if ((s // 2) % 2 == 0) else "x"
            # row index cycles through a head-specific permutation
            row = int(self._row_order[h][s % self._H_ORDER])
            sched.append({"h": h, "axis": axis, "row": row})
        return sched

    # ------------------------- head primitives -------------------------
    def _init_heads_and_feature_maps(
        self,
    ) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
        # head-specific column permutations (pruning to 80) and row orders
        rng0 = np.random.RandomState(1337)
        rng1 = np.random.RandomState(4242)

        col_perm0 = rng0.permutation(self._H_ORDER)
        col_perm1 = rng1.permutation(self._H_ORDER)
        cols0 = col_perm0[: self._N_FEATURES]
        cols1 = col_perm1[: self._N_FEATURES]

        # Prune to 80 columns and normalize rows by sqrt(80)
        F0 = self._H128[:, cols0].astype(float) / math.sqrt(self._N_FEATURES)
        F1 = self._H128[:, cols1].astype(float) / math.sqrt(self._N_FEATURES)
        F_heads = [F0, F1]

        # Deterministic row orders per head
        row_order0 = rng0.permutation(self._H_ORDER)
        row_order1 = rng1.permutation(self._H_ORDER)

        # Fixed sparse feature index maps per head/row (for f in {1,2})
        # Use simple arithmetic maps that distribute coverage over 80 features
        j1_0 = (cols0[row_order0 % self._N_FEATURES] + 7 * np.arange(self._H_ORDER) + 11) % self._N_FEATURES
        j2_0 = (cols0[row_order0 % self._N_FEATURES] + 13 * np.arange(self._H_ORDER) + 37) % self._N_FEATURES
        j1_1 = (cols1[row_order1 % self._N_FEATURES] + 5 * np.arange(self._H_ORDER) + 19) % self._N_FEATURES
        j2_1 = (cols1[row_order1 % self._N_FEATURES] + 9 * np.arange(self._H_ORDER) + 41) % self._N_FEATURES

        return [F0, F1], [row_order0, row_order1], [j1_0, j1_1], [j2_0, j2_1]

    @staticmethod
    def _build_hadamard(n: int) -> np.ndarray:
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
        m = 2
        while m < n:
            H = np.kron(H, np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float))
            m *= 2
        return H
