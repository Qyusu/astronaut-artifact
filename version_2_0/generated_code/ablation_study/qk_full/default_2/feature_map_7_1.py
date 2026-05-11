import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class PH2HLWMAXOPB3v3FeatureMap(BaseFeatureMap):
    """PH2H-LWM-AXO-PB3-v3 feature map.

    Device-agnostic, multi-head (ancilla-based) linear feature embedding with
    hybrid folding/projection slot mapping, DCT/Paley banks with axis pairing,
    and deterministic entangler schedule. Works for any number of qubits.

    Defaults target high-expressivity regime on simulator (L0=16, m=2, H=4).
    """

    # fixed constants not exposed as __init__ args
    _N_INPUT: int = 80
    _DELTA_CYCLE: Tuple[float, ...] = (0.0, np.pi / 16.0, np.pi / 12.0, np.pi / 8.0)
    _BANK_TOP_K: int = 8
    _LOCAL_MIX_STRENGTH: float = 0.15
    _LOCAL_KERNEL_Z: np.ndarray = np.array([0.5, 1.0, 0.5], dtype=float)
    _LOCAL_KERNEL_X: np.ndarray = np.array([1.0, -2.0, 1.0], dtype=float)

    def __init__(
        self,
        n_qubits: int,
        L0: int = 16,
        m: int | None = None,
        gamma: float = 0.4 * np.pi,
        eta: float = 0.5,
    ) -> None:
        """Initialize the PH2HLWMAXOPB3v3 feature map.

        Args:
            n_qubits (int): total qubits available (data + ancilla)
            L0 (int, optional): number of layers. Defaults to 16.
            m (int | None, optional): number of ancilla qubits (heads H=2**m).
                Defaults to 2 when possible; adapted to ensure at least one data qubit.
            gamma (float, optional): Z-axis encoding strength. Defaults to 0.4*pi.
            eta (float, optional): X-axis encoding strength. Defaults to 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.L0: int = int(L0)
        # choose ancilla count to ensure at least 1 data qubit
        if m is None:
            m_default = 2
            self.m: int = max(0, min(m_default, self.n_qubits - 1))
        else:
            self.m: int = max(0, min(int(m), self.n_qubits - 1))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)

        # wires split
        self.ancilla_wires: List[int] = list(range(self.n_qubits - self.m, self.n_qubits)) if self.m > 0 else []
        self.data_wires: List[int] = list(range(0, self.n_qubits - self.m))
        self.Q: int = len(self.data_wires)
        self.H: int = 1 << self.m  # number of heads

        # precompute banks (80x80) and ancillary mixer weights
        self._DCT80: np.ndarray = self._dct_ii_matrix(self._N_INPUT)
        self._PALEY80: np.ndarray = self._paley_like_orthonormal(self._N_INPUT)

        # pools: low-frequency DCT columns for Z; Paley rows for X (use all rows)
        self._z_pool: np.ndarray = self._DCT80[:, : max(1, self._N_INPUT // 2)]  # shape (80, 40)
        self._x_pool: np.ndarray = self._PALEY80  # shape (80, 80)

        # entangler schedule (deterministic; Q-independent rule)
        self._entangler_pairs: List[List[Tuple[int, int]]] = self._build_entangler_schedule(self.Q, self.L0)

        # ancilla mixers weights (deterministic DCT modes per ancilla/layer)
        self._anc_weights: np.ndarray = self._build_ancilla_weights(self.m, self.L0)

        # slot assignment and per-slot axis vectors
        self.S: int = self.Q * self.L0  # total slots
        self._use_projection: bool
        self._vz_slots: np.ndarray
        self._vx_slots: np.ndarray
        self._prepare_slot_vectors()

    # -------------------- utilities (banks, schedules, mapping) --------------------
    @staticmethod
    def _dct_ii_matrix(n: int) -> np.ndarray:
        # Orthonormal DCT-II (columns are orthonormal)
        j = np.arange(n).reshape(n, 1)
        k = np.arange(n).reshape(1, n)
        alpha = np.sqrt(2.0 / n) * np.ones((1, n))
        alpha[0, 0] = np.sqrt(1.0 / n)
        M = alpha * np.cos(np.pi / n * (j + 0.5) * k)
        return M

    @staticmethod
    def _paley_like_orthonormal(n: int) -> np.ndarray:
        # Deterministic pseudo-Hadamard-like orthonormal matrix (rows orthonormal)
        # Build a circulant Rademacher matrix via LCG bits, then QR to orthonormalize rows
        a = 1103515245
        c = 12345
        mod = 2**31 - 1
        seed = 7
        row0 = []
        x = seed
        for _ in range(n):
            x = (a * x + c) % mod
            bit = (x >> 8) & 1
            row0.append(1.0 if bit else -1.0)
        row0 = np.array(row0, dtype=float)
        base = np.zeros((n, n), dtype=float)
        for i in range(n):
            base[i] = np.roll(row0, i)
        # Orthonormalize rows
        Q, _ = np.linalg.qr(base.T)  # columns of Q orthonormal; Q.T has orthonormal rows
        paley = Q.T
        return paley

    @staticmethod
    def _stride_coprime(q: int) -> int:
        if q <= 3:
            return 1
        for s in range(3, q + 3):
            if np.gcd(s, q) == 1:
                return s
        return 1

    def _build_entangler_schedule(self, Q: int, L0: int) -> List[List[Tuple[int, int]]]:
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return [[] for _ in range(L0)]
        stride3 = self._stride_coprime(Q)
        for ell in range(L0):
            mode = ell % 3
            stride = 1 if mode == 0 else (2 if mode == 1 else stride3)
            seen = set()
            layer_pairs: List[Tuple[int, int]] = []
            for q in range(Q):
                p = (q + stride) % Q
                a, b = (q, p) if q < p else (p, q)
                key = (a, b)
                if a != b and key not in seen:
                    seen.add(key)
                    # map to actual wire labels
                    layer_pairs.append((self.data_wires[a], self.data_wires[b]))
            pairs_per_layer.append(layer_pairs)
        return pairs_per_layer

    def _build_ancilla_weights(self, m: int, L0: int) -> np.ndarray:
        # Select deterministic DCT columns per ancilla and layer; already L2-normalized
        if m == 0:
            return np.zeros((0, L0, self._N_INPUT), dtype=float)
        W = np.zeros((m, L0, self._N_INPUT), dtype=float)
        for a in range(m):
            for ell in range(L0):
                idx = (13 * a + 7 * ell) % self._N_INPUT
                W[a, ell] = self._DCT80[:, idx]
        return W

    def _pair_x_for_vz(self, s: int, v_z: np.ndarray) -> np.ndarray:
        # choose among top-k Paley rows, striding deterministically, minimizing |<vz, x>|
        n = self._N_INPUT
        stride_s = 3
        stride2 = 11
        best_vec = self._x_pool[(s * stride_s) % n]
        best_val = abs(float(np.dot(v_z, best_vec)))
        for t in range(1, self._BANK_TOP_K):
            idx = (s * stride_s + t * stride2) % n
            cand = self._x_pool[idx]
            val = abs(float(np.dot(v_z, cand)))
            if val < best_val:
                best_val = val
                best_vec = cand
        return best_vec

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        if nrm == 0.0:
            return v
        return v / nrm

    def _prepare_slot_vectors(self) -> None:
        # Decide mapping policy
        if self.S == 0:
            self._use_projection = False
            self._vz_slots = np.zeros((0, self._N_INPUT), dtype=float)
            self._vx_slots = np.zeros((0, self._N_INPUT), dtype=float)
            return
        reps = int(np.ceil(self.S / self._N_INPUT))
        self._use_projection = (self.S < self._N_INPUT) or (reps > 2)

        vz = np.zeros((self.S, self._N_INPUT), dtype=float)
        vx = np.zeros((self.S, self._N_INPUT), dtype=float)

        if self._use_projection:
            # projection: use first S DCT columns for z-axis, pair x-axis by low-coherence Paley row
            for s in range(self.S):
                v_z = self._DCT80[:, s % self._N_INPUT]
                v_x = self._pair_x_for_vz(s, v_z)
                vz[s] = self._normalize(v_z)
                vx[s] = self._normalize(v_x)
        else:
            # folding with local mixing if repeats exist and multiplicity <= 2
            visited = np.zeros(self._N_INPUT, dtype=bool)
            for s in range(self.S):
                j = s % self._N_INPUT
                # low-frequency DCT column cycling for z-axis
                z_idx = s % self._z_pool.shape[1]
                v_z = self._z_pool[:, z_idx]
                # x-axis paired by low inner product from Paley
                v_x = self._pair_x_for_vz(s, v_z)

                if self.S > self._N_INPUT:
                    if visited[j]:
                        # apply deterministic local mixing around j
                        # Z-axis kernel
                        kmask = np.zeros(self._N_INPUT, dtype=float)
                        idxs = [((j - 1) % self._N_INPUT), j, ((j + 1) % self._N_INPUT)]
                        kmask[idxs] = self._LOCAL_KERNEL_Z
                        kmask = self._normalize(kmask)
                        v_z = self._normalize(v_z + self._LOCAL_MIX_STRENGTH * kmask)
                        # X-axis kernel (second-derivative pattern)
                        kmask_x = np.zeros(self._N_INPUT, dtype=float)
                        kmask_x[idxs] = self._LOCAL_KERNEL_X
                        kmask_x = self._normalize(kmask_x)
                        v_x = self._normalize(v_x + self._LOCAL_MIX_STRENGTH * kmask_x)
                    visited[j] = True

                vz[s] = self._normalize(v_z)
                vx[s] = self._normalize(v_x)

        self._vz_slots = vz
        self._vx_slots = vx

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center and validate input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._N_INPUT:
            raise ValueError(f"Expected input of shape ({self._N_INPUT},), got {x.shape}.")
        x_c = x - 0.5

        # initial Hadamards on data and ancilla wires
        for w in self.data_wires:
            qml.Hadamard(wires=w)
        for w in self.ancilla_wires:
            qml.Hadamard(wires=w)

        # layers
        for ell in range(self.L0):
            # ancilla mixers M_A per layer (if any ancillas)
            for a, aw in enumerate(self.ancilla_wires):
                delta = self._DELTA_CYCLE[ell % len(self._DELTA_CYCLE)]
                if delta != 0.0:
                    angle_a = float(delta * np.dot(self._anc_weights[a, ell], x_c))
                else:
                    angle_a = 0.0
                qml.Hadamard(wires=aw)
                if angle_a != 0.0:
                    qml.RZ(phi=angle_a, wires=aw)
                qml.Hadamard(wires=aw)

            # data entanglers (CZ patterns)
            for (wi, wj) in self._entangler_pairs[ell]:
                qml.CZ(wires=[wi, wj])

            # per-qubit micro-rotations with head multiplexing
            Q = self.Q
            for qi, w in enumerate(self.data_wires):
                s = ell * Q + qi
                if s >= self.S:
                    continue
                phi_z = float(np.dot(self._vz_slots[s], x_c))
                phi_x = float(np.dot(self._vx_slots[s], x_c))

                if self.m == 0:
                    # single-head (no ancilla controls)
                    if self.gamma != 0.0:
                        qml.RZ(phi=self.gamma * phi_z, wires=w)
                    if self.eta != 0.0:
                        qml.RX(phi=self.eta * phi_x, wires=w)
                else:
                    # multi-head via controlled rotations for each head state
                    for h in range(self.H):
                        # control pattern from ancilla bits (LSB at ancilla_wires[0])
                        ctrl_vals = [(h >> k) & 1 == 1 for k in range(self.m)]
                        # head-conditioned sign flips (simple, deterministic)
                        b0 = (h & 1)
                        b1 = ((h >> 1) & 1) if self.m >= 2 else 0
                        sign_z = 1.0 if b0 == 0 else -1.0
                        sign_x = (1.0 if b1 == 0 else -1.0) if self.m >= 2 else (-1.0 if b0 == 1 else 1.0)

                        theta_z = self.gamma * sign_z * phi_z
                        theta_x = self.eta * sign_x * phi_x

                        if theta_z != 0.0:
                            cRZ = qml.ctrl(op=qml.RZ, control=self.ancilla_wires, control_values=ctrl_vals)
                            cRZ(phi=theta_z, wires=w)
                        if theta_x != 0.0:
                            cRX = qml.ctrl(op=qml.RX, control=self.ancilla_wires, control_values=ctrl_vals)
                            cRX(phi=theta_x, wires=w)

        # no measurements here
