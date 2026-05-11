import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class PH2HOPSLatinMixPB3FeatureMap(BaseFeatureMap):
    """PH2H-OPS-Latin-MixPB3 feature map (time-multiplexed, Q-independent).

    - L0=5 layered two-pass embedding with a single ancilla (m=1, H=2 heads).
    - Logical, cost-free permutations (Q-independent schedule), CZ entanglers.
    - Linear, non-trainable angles from paired DCT/Paley banks with sparse Latin-like mixing.
    - Pass-A uses RZ then RX; Pass-B mirrors with RX then RZ; head-dependent sign flips.

    Defaults target the intended simulator setting and generally provide strong accuracy.
    """

    # fixed constants
    _N_INPUT: int = 80
    _BANK_SIZE: int = 128  # candidate bank size per axis
    _TOP_K: int = 8        # candidate scan for pairing
    _OFFS_Z: Tuple[int, ...] = (0, 3, 7, 13, 21, 1, 9, 27)
    _OFFS_X: Tuple[int, ...] = (0, 5, 11, 23, 2, 17, 29, 47)
    _DELTA_DEF: Tuple[float, ...] = (0.0, np.pi/16.0, np.pi/12.0, np.pi/10.0, np.pi/8.0)

    def __init__(
        self,
        n_qubits: int,
        L0: int = 5,
        m: Optional[int] = None,
        alpha: float = 1.0 / np.sqrt(2.0),
        beta: float = 0.79,
        gamma0: float = np.pi,
        eta0: float = np.pi / 2.0,
    ) -> None:
        """Initialize the PH2H-OPS-Latin-MixPB3 feature map.

        Args:
            n_qubits (int): total number of qubits (data + ancilla).
            L0 (int, optional): number of layers per pass. Defaults to 5.
            m (Optional[int], optional): number of ancilla qubits (heads=2**m).
                Defaults to 1 when possible while keeping at least one data qubit.
            alpha (float, optional): per-layer decay for Z angles (gamma_ell = gamma0 * alpha**ell).
            beta (float, optional): per-layer decay for X angles (eta_ell = eta0 * beta**ell).
            gamma0 (float, optional): base Z-axis encoding strength. Defaults to pi.
            eta0 (float, optional): base X-axis encoding strength. Defaults to pi/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.L0: int = int(L0)

        # select ancilla count m ensuring at least one data qubit
        if m is None:
            m_default = 1
            self.m: int = max(0, min(m_default, self.n_qubits - 1))
        else:
            self.m = max(0, min(int(m), self.n_qubits - 1))

        # split wires: ancilla at the end
        self.ancilla_wires: List[int] = list(range(self.n_qubits - self.m, self.n_qubits)) if self.m > 0 else []
        self.data_wires: List[int] = list(range(0, self.n_qubits - self.m))
        self.Q: int = len(self.data_wires)
        self.H: int = 1 << self.m

        # angle scales
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.gamma0: float = float(gamma0)
        self.eta0: float = float(eta0)

        # banks
        self._DCT80: np.ndarray = self._dct_ii_matrix(self._N_INPUT)  # shape (80,80), columns orthonormal
        self._paley_bank: np.ndarray = self._paley_bank(self._N_INPUT, self._BANK_SIZE)  # (128,80), rows L2-normalized

        # ancilla mixer weights and deltas
        self._anc_w: List[np.ndarray] = [self._DCT80[:, i % self._N_INPUT] for i in range(self.L0)]
        self._anc_w_l1: np.ndarray = np.array([np.sum(np.abs(w)) for w in self._anc_w], dtype=float)
        self._delta_seq: List[float] = [self._DELTA_DEF[i % len(self._DELTA_DEF)] for i in range(self.L0)]

        # entangler schedule per layer (logical relabeling; no physical SWAPs)
        self._entangler_pairs: List[List[Tuple[int, int]]] = self._build_entangler_schedule(self.Q, self.L0)

        # precompute slot vectors for both passes (A and B)
        self.S: int = self.Q * self.L0
        self._vz_A: np.ndarray
        self._vx_A: np.ndarray
        self._vz_B: np.ndarray
        self._vx_B: np.ndarray
        self._build_slot_vectors()

    # -------------------- banks and helpers --------------------
    @staticmethod
    def _dct_ii_matrix(n: int) -> np.ndarray:
        j = np.arange(n).reshape(n, 1)
        k = np.arange(n).reshape(1, n)
        alpha = np.sqrt(2.0 / n) * np.ones((1, n))
        alpha[0, 0] = np.sqrt(1.0 / n)
        M = alpha * np.cos(np.pi / n * (j + 0.5) * k)
        return M

    @staticmethod
    def _paley_bank(n: int, m: int) -> np.ndarray:
        # Deterministic Rademacher rows (±1) using LCG, L2-normalized
        a = 1103515245
        c = 12345
        mod = 2**31 - 1
        rows = []
        seed = 19
        for r in range(m):
            x = seed + 104729 * r  # stride by a large prime for reproducibility
            vec = np.empty(n, dtype=float)
            for i in range(n):
                x = (a * x + c) % mod
                bit = (x >> 8) & 1
                vec[i] = 1.0 if bit else -1.0
            # L2 normalize
            vec = vec / np.linalg.norm(vec)
            rows.append(vec)
        return np.stack(rows, axis=0)

    @staticmethod
    def _normalize(v: np.ndarray) -> np.ndarray:
        nrm = float(np.linalg.norm(v))
        if nrm == 0.0:
            return v
        return v / nrm

    def _build_sparse(self, b: np.ndarray, center: int, f: int, seed: int, is_z: bool) -> np.ndarray:
        # Latin-like sparse support around center with deterministic offsets and signs
        offs_src = self._OFFS_Z if is_z else self._OFFS_X
        L = len(offs_src)
        r = np.zeros(self._N_INPUT, dtype=float)
        rot = seed % L
        # choose f offsets cyclically from rotated list
        for t in range(f):
            off = offs_src[(rot + t) % L]
            j = (center + off) % self._N_INPUT
            sign = 1.0 if ((t + seed) % 2 == 0) else -1.0
            r[j] = sign * b[j]
        r = r / np.sqrt(float(f))
        return self._normalize(r)

    def _choose_x_pair(self, s: int, v_z: np.ndarray, center: int, f: int, seed: int) -> np.ndarray:
        # Pick among TOP_K paley candidates minimizing |<vz, vx_cand>| after sparse pipeline
        best_v = None
        best_val = None
        M = self._paley_bank.shape[0]
        for t in range(self._TOP_K):
            idx = (s * 11 + t * 13) % M
            b_x = self._paley_bank[idx]
            v_x = self._build_sparse(b=b_x, center=center, f=f, seed=seed + t, is_z=False)
            val = abs(float(np.dot(v_z, v_x)))
            if (best_val is None) or (val < best_val):
                best_val = val
                best_v = v_x
        return best_v

    def _choose_x_pair_B(self, s: int, v_z: np.ndarray, center: int, f: int, seed: int) -> np.ndarray:
        # Alternative stride set for pass B to diversify pairing
        best_v = None
        best_val = None
        M = self._paley_bank.shape[0]
        for t in range(self._TOP_K):
            idx = (s * 17 + t * 19) % M
            b_x = self._paley_bank[idx]
            v_x = self._build_sparse(b=b_x, center=center, f=f, seed=seed + 2 * t + 1, is_z=False)
            val = abs(float(np.dot(v_z, v_x)))
            if (best_val is None) or (val < best_val):
                best_val = val
                best_v = v_x
        return best_v

    def _build_entangler_schedule(self, Q: int, L0: int) -> List[List[Tuple[int, int]]]:
        pairs_per_layer: List[List[Tuple[int, int]]] = []
        if Q < 2:
            return [[] for _ in range(L0)]
        # strides per layer: 1, 2, coprime, 1, 2 (repeats if L0>5)
        def stride_coprime(q: int) -> int:
            for s in range(3, q + 3):
                if np.gcd(s, q) == 1:
                    return s
            return 1
        for ell in range(L0):
            mode = ell % 3
            stride = 1 if mode == 0 else (2 if mode == 1 else stride_coprime(Q))
            seen = set()
            layer_pairs: List[Tuple[int, int]] = []
            for idx in range(Q):
                jdx = (idx + stride) % Q
                a, b = (idx, jdx) if idx < jdx else (jdx, idx)
                if a != b and (a, b) not in seen:
                    seen.add((a, b))
                    wa, wb = self.data_wires[a], self.data_wires[b]
                    layer_pairs.append((wa, wb))
            pairs_per_layer.append(layer_pairs)
        return pairs_per_layer

    def _build_slot_vectors(self) -> None:
        S = self.S
        if S == 0:
            self._vz_A = np.zeros((0, self._N_INPUT), dtype=float)
            self._vx_A = np.zeros((0, self._N_INPUT), dtype=float)
            self._vz_B = np.zeros((0, self._N_INPUT), dtype=float)
            self._vx_B = np.zeros((0, self._N_INPUT), dtype=float)
            return
        Q = self.Q
        # sparse sizes
        fz, fx = 4, 6
        vz_A = np.zeros((S, self._N_INPUT), dtype=float)
        vx_A = np.zeros((S, self._N_INPUT), dtype=float)
        vz_B = np.zeros((S, self._N_INPUT), dtype=float)
        vx_B = np.zeros((S, self._N_INPUT), dtype=float)
        for ell in range(self.L0):
            for qi in range(Q):
                s = ell * Q + qi
                cA = s % self._N_INPUT
                # DCT column for A
                b_zA = self._DCT80[:, cA]
                v_zA = self._build_sparse(b=b_zA, center=cA, f=fz, seed=(ell + 5 * qi), is_z=True)
                v_xA = self._choose_x_pair(s=s, v_z=v_zA, center=cA, f=fx, seed=(3 * ell + 7 * qi))
                vz_A[s] = v_zA
                vx_A[s] = v_xA

                # Pass B uses a different center permutation
                cB = (s * 7 + 3) % self._N_INPUT
                b_zB = self._DCT80[:, cB]
                v_zB = self._build_sparse(b=b_zB, center=cB, f=fz, seed=(2 * ell + 11 * qi + 1), is_z=True)
                v_xB = self._choose_x_pair_B(s=s, v_z=v_zB, center=cB, f=fx, seed=(5 * ell + 13 * qi + 1))
                vz_B[s] = v_zB
                vx_B[s] = v_xB
        self._vz_A, self._vx_A, self._vz_B, self._vx_B = vz_A, vx_A, vz_B, vx_B

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # input processing
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._N_INPUT:
            raise ValueError(f"Expected input of shape ({self._N_INPUT},), got {x.shape}.")
        x_c = x - 0.5

        # initial Hadamards
        for w in self.data_wires:
            qml.Hadamard(wires=w)
        for w in self.ancilla_wires:
            qml.Hadamard(wires=w)

        # precompute per-layer scales
        gamma_layers = [self.gamma0 * (self.alpha ** ell) for ell in range(self.L0)]
        eta_layers = [self.eta0 * (self.beta ** ell) for ell in range(self.L0)]

        # helper to apply controlled rotations for two heads (m=1 or m=0)
        def apply_headed_rotations_passA(wire: int, ell: int, s_idx: int) -> None:
            phi_z = float(np.dot(self._vz_A[s_idx], x_c))
            phi_x = float(np.dot(self._vx_A[s_idx], x_c))
            gz = gamma_layers[ell]
            ex = eta_layers[ell]
            if self.m == 0:
                if gz != 0.0 and phi_z != 0.0:
                    qml.RZ(phi=gz * phi_z, wires=wire)
                if ex != 0.0 and phi_x != 0.0:
                    qml.RX(phi=ex * phi_x, wires=wire)
            else:
                aw = self.ancilla_wires[0]
                # head 0: ancilla |0>, head 1: ancilla |1>
                for h in (0, 1):
                    ctrl_val = bool(h)
                    sign_z = 1.0 if h == 0 else -1.0
                    sign_x = -1.0 if h == 0 else 1.0
                    if gz != 0.0 and phi_z != 0.0:
                        cRZ = qml.ctrl(op=qml.RZ, control=aw, control_values=ctrl_val)
                        cRZ(phi=sign_z * gz * phi_z, wires=wire)
                    if ex != 0.0 and phi_x != 0.0:
                        cRX = qml.ctrl(op=qml.RX, control=aw, control_values=ctrl_val)
                        cRX(phi=sign_x * ex * phi_x, wires=wire)

        def apply_headed_rotations_passB(wire: int, ell: int, s_idx: int) -> None:
            phi_z = float(np.dot(self._vz_B[s_idx], x_c))
            phi_x = float(np.dot(self._vx_B[s_idx], x_c))
            gz = gamma_layers[ell]
            ex = eta_layers[ell]
            if self.m == 0:
                if ex != 0.0 and phi_x != 0.0:
                    qml.RX(phi=ex * phi_x, wires=wire)
                if gz != 0.0 and phi_z != 0.0:
                    qml.RZ(phi=gz * phi_z, wires=wire)
            else:
                aw = self.ancilla_wires[0]
                for h in (0, 1):
                    ctrl_val = bool(h)
                    sign_z = -1.0 if h == 0 else 1.0
                    sign_x = 1.0 if h == 0 else -1.0
                    if ex != 0.0 and phi_x != 0.0:
                        cRX = qml.ctrl(op=qml.RX, control=aw, control_values=ctrl_val)
                        cRX(phi=sign_x * ex * phi_x, wires=wire)
                    if gz != 0.0 and phi_z != 0.0:
                        cRZ = qml.ctrl(op=qml.RZ, control=aw, control_values=ctrl_val)
                        cRZ(phi=sign_z * gz * phi_z, wires=wire)

        # Pass A: L0 layers
        Q = self.Q
        for ell in range(self.L0):
            # entanglers (logical relabeling schedule)
            for (wi, wj) in self._entangler_pairs[ell]:
                qml.CZ(wires=[wi, wj])
            # headed per-qubit rotations
            for qi, w in enumerate(self.data_wires):
                s = ell * Q + qi
                if s < self.S:
                    apply_headed_rotations_passA(wire=w, ell=ell, s_idx=s)

        # Ancilla mixer M_A between passes
        if self.m >= 1:
            aw = self.ancilla_wires[0]
            for ell in range(self.L0):
                delta = self._delta_seq[ell]
                w = self._anc_w[ell]
                denom = self._anc_w_l1[ell] if self._anc_w_l1[ell] != 0.0 else 1.0
                angle = float(delta * (np.dot(w, x_c) / denom))
                qml.Hadamard(wires=aw)
                if angle != 0.0:
                    qml.RZ(phi=angle, wires=aw)
                qml.Hadamard(wires=aw)

        # Pass B: L0 layers (mirror ordering RX then RZ)
        for ell in range(self.L0):
            for (wi, wj) in self._entangler_pairs[ell]:
                qml.CZ(wires=[wi, wj])
            for qi, w in enumerate(self.data_wires):
                s = ell * Q + qi
                if s < self.S:
                    apply_headed_rotations_passB(wire=w, ell=ell, s_idx=s)

        # no measurement operations here
