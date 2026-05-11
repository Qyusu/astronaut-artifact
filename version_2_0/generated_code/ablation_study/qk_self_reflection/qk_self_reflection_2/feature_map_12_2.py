import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, sqrt
from typing import List, Tuple, Optional, Dict


class HCEchoDualMaskXXSideFeatureMap(BaseFeatureMap):
    """HC‑Echo‑DualMask‑XXSide feature map (device independent).

    - Head-conditioned encoders with dual orthonormalized masks (pre/post)
    - Ancilla–work coin echo with explicit ancilla-controlled permutation (CSWAP mesh)
    - Side-staggered XX (realized via H–IsingZZ–H on the pre side), ZZ on both sides
    - Deterministic sparse LCG banks for linear projections; fixed shallow depth

    Args:
        n_qubits (int): number of qubits
        layers (int): encoder depth (recommended 1..3; default 2)
        heads (int): number of heads (recommended small; default 4)
        strength (float): global multiplicative scale on all data angles (default 1.0)
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 2,
        heads: int = 4,
        strength: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.heads: int = max(1, int(heads))
        self.strength: float = float(strength)

        # wire layout
        self.ancilla: int = 0
        self.work_wires: List[int] = list(range(1, max(1, self.n_qubits)))

        # deterministic incommensurate layer multipliers (cycled)
        self._cset: List[float] = [1.0, 1.0 / sqrt(2.0), 1.0 / sqrt(3.0), (1.0 + sqrt(5.0)) / 4.0]

        # base scales (conservative)
        self._alpha_x0: float = np.pi / 8.0
        self._alpha_z0: float = np.pi / 8.0
        self._alpha_y0: float = np.pi / 9.0
        self._beta_z0: float = np.pi / 48.0  # in [pi/64, pi/32]
        self._beta_x0: float = np.pi / 64.0  # in [pi/96, pi/48]
        self._delta_x: float = np.pi / 80.0  # side-staggered XX taps scale
        self._delta_coin: float = np.pi / 96.0  # ancilla coin Z scale
        self._delta_cw: float = np.pi / 96.0  # ancilla–work ZZ scale
        # fixed fan-ins for sparse masks
        self._fan_cycle: List[int] = [3, 4, 9, 12]

        # lazy cache keyed by input dimension D
        self._D: Optional[int] = None
        self._dual_masks: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}

    # ------------------------
    # Deterministic utilities
    # ------------------------
    @staticmethod
    def _coprime_stride(n: int) -> int:
        if n <= 2:
            return 1
        for s in range(2, n + 2):
            if gcd(s, n) == 1:
                return s
        return 1

    @staticmethod
    def _lcg_next(state: int) -> int:
        # 32-bit LCG (Numerical Recipes constants)
        a = 1664525
        c = 1013904223
        m = 2 ** 32
        return (a * state + c) % m

    @staticmethod
    def _uid_hash(vals: Tuple[int, ...]) -> int:
        acc = 2166136261
        for v in vals:
            acc = (acc ^ (v & 0xFFFFFFFF)) * 16777619
            acc &= 0xFFFFFFFF
        return acc

    def _sparse_mask_vector(self, D: int, uid: int, fan_in: int) -> np.ndarray:
        # Deterministic sparse ±1 vector with given fan-in, L1-normalized
        fan = max(1, min(int(fan_in), D))
        state = (uid + 0x9E3779B9) & 0xFFFFFFFF
        idxs: List[int] = []
        chosen = set()
        while len(idxs) < fan:
            state = self._lcg_next(state)
            idx = int(state % D)
            if idx in chosen:
                continue
            chosen.add(idx)
            idxs.append(idx)
        vec = np.zeros(D, dtype=float)
        for i, idx in enumerate(idxs):
            state = self._lcg_next(state)
            sgn = 1.0 if (state & 0x80000000) == 0 else -1.0
            vec[idx] = sgn
        vec /= max(1.0, np.sum(np.abs(vec)))
        return vec

    @staticmethod
    def _l1_normalize(v: np.ndarray) -> np.ndarray:
        n = float(np.sum(np.abs(v)))
        if n == 0.0:
            return v
        return v / n

    @staticmethod
    def _topk_mask(v: np.ndarray, k: int) -> np.ndarray:
        if k >= v.size:
            return v
        idx = np.argpartition(np.abs(v), -k)[-k:]
        out = np.zeros_like(v)
        out[idx] = v[idx]
        return out

    def _dual_masks_for_head(self, D: int, head_k: int) -> Tuple[np.ndarray, np.ndarray]:
        # Orthonormalized dual masks (pre/post) with sparsity and L1 normalization
        uid1 = self._uid_hash((1001, head_k, D))
        uid2 = self._uid_hash((1002, head_k, D))
        v1 = self._sparse_mask_vector(D=D, uid=uid1, fan_in=12)
        # build second, orthogonalize (Gram–Schmidt on L2), then sparsify and L1-normalize
        w2 = self._sparse_mask_vector(D=D, uid=uid2, fan_in=12)
        denom = float(np.dot(v1, v1))
        if denom > 1e-12:
            proj = float(np.dot(w2, v1)) / denom
        else:
            proj = 0.0
        v2 = w2 - proj * v1
        # if nearly collinear, perturb deterministically
        if float(np.linalg.norm(v2)) < 1e-8:
            uid3 = self._uid_hash((1003, head_k, D))
            v2 = self._sparse_mask_vector(D=D, uid=uid3, fan_in=12)
            denom = float(np.dot(v1, v1))
            proj = float(np.dot(v2, v1)) / (denom if denom > 1e-12 else 1.0)
            v2 = v2 - proj * v1
        # sparsify to top-K and L1-normalize
        v1s = self._l1_normalize(self._topk_mask(v1, 12))
        v2s = self._l1_normalize(self._topk_mask(v2, 12))
        return v1s, v2s

    def _ensure_dual_masks_cache(self, D: int) -> None:
        if self._D == D and D in self._dual_masks:
            return
        self._D = D
        self._dual_masks = {D: []}
        for k in range(self.heads):
            self._dual_masks[D].append(self._dual_masks_for_head(D=D, head_k=k))

    @staticmethod
    def _disjoint_pairs_shift(Q: int, shift: int) -> List[Tuple[int, int]]:
        if Q <= 1:
            return []
        used = [False] * Q
        pairs: List[Tuple[int, int]] = []
        for i in range(Q):
            if used[i]:
                continue
            j = (i + shift) % Q
            if i == j or used[j]:
                continue
            used[i] = True
            used[j] = True
            pairs.append((i, j))
        return pairs

    @staticmethod
    def _cswap_pairs(Q: int) -> List[Tuple[int, int]]:
        # Fixed self-inverse permutation: pair symmetric indices
        pairs: List[Tuple[int, int]] = []
        for i in range(Q // 2):
            pairs.append((i, Q - 1 - i))
        return pairs

    def _c(self, l: int, off: int = 0) -> float:
        return self._cset[(l + off) % len(self._cset)]

    # ------------------------
    # Circuit components
    # ------------------------
    def _single_qubit_side(self, x: np.ndarray, head_k: int, layer_l: int, side: int) -> None:
        # side: 0 = pre, 1 = post
        Q = len(self.work_wires)
        if Q == 0:
            return
        for qi, qw in enumerate(self.work_wires):
            fanx = self._fan_cycle[(qi + side) % 4]
            fanz = self._fan_cycle[(qi + 1 + side) % 4]
            # RX
            uid_x = self._uid_hash((200, head_k, layer_l, side, qi, qw))
            ang_x = (self._alpha_x0 * self._c(layer_l, 0)) * np.dot(
                self._sparse_mask_vector(D=x.size, uid=uid_x, fan_in=fanx), x
            )
            qml.RX(phi=self.strength * float(ang_x), wires=qw)
            # RZ
            uid_z = self._uid_hash((201, head_k, layer_l, side, qi, qw))
            ang_z = (self._alpha_z0 * self._c(layer_l, 1)) * np.dot(
                self._sparse_mask_vector(D=x.size, uid=uid_z, fan_in=fanz), x
            )
            qml.RZ(phi=self.strength * float(ang_z), wires=qw)
            # RY only on post side (side-staggered)
            if side == 1:
                fany = self._fan_cycle[(qi + 2) % 4]
                uid_y = self._uid_hash((202, head_k, layer_l, side, qi, qw))
                ang_y = (self._alpha_y0 * self._c(layer_l, 2)) * np.dot(
                    self._sparse_mask_vector(D=x.size, uid=uid_y, fan_in=fany), x
                )
                qml.RY(phi=self.strength * float(ang_y), wires=qw)

    def _two_qubit_pre(self, x: np.ndarray, head_k: int, layer_l: int) -> None:
        # Pre side: ZZ and XX (via H–ZZ–H) with disjoint matchings
        Q = len(self.work_wires)
        if Q <= 1:
            return
        shift_z = (head_k + 2 * layer_l + 1) % Q
        shift_x = (head_k + 2 * layer_l + 2) % Q
        pairs_z = self._disjoint_pairs_shift(Q, shift_z)
        pairs_x = self._disjoint_pairs_shift(Q, shift_x)
        for ei, (i, j) in enumerate(pairs_z):
            uid = self._uid_hash((300, head_k, layer_l, i, j, ei))
            ang = (self._beta_z0 * self._c(layer_l, 3)) * np.dot(
                self._sparse_mask_vector(D=x.size, uid=uid, fan_in=12), x
            )
            qml.IsingZZ(phi=self.strength * float(ang), wires=[self.work_wires[i], self.work_wires[j]])
        for ei, (i, j) in enumerate(pairs_x):
            uid = self._uid_hash((301, head_k, layer_l, i, j, ei))
            ang = (self._beta_x0 * self._c(layer_l, 3)) * np.dot(
                self._sparse_mask_vector(D=x.size, uid=uid, fan_in=9), x
            )
            # Realize XX via H–ZZ–H
            wi, wj = self.work_wires[i], self.work_wires[j]
            qml.H(wires=wi)
            qml.H(wires=wj)
            qml.IsingZZ(phi=self.strength * float(ang), wires=[wi, wj])
            qml.H(wires=wi)
            qml.H(wires=wj)

    def _two_qubit_post(self, x: np.ndarray, head_k: int, layer_l: int) -> None:
        # Post side: ZZ only, different matching
        Q = len(self.work_wires)
        if Q <= 1:
            return
        shift_z = (head_k + 2 * layer_l + 3) % Q
        pairs_z = self._disjoint_pairs_shift(Q, shift_z)
        for ei, (i, j) in enumerate(pairs_z):
            uid = self._uid_hash((310, head_k, layer_l, i, j, ei))
            ang = (self._beta_z0 * self._c(layer_l, 0)) * np.dot(
                self._sparse_mask_vector(D=x.size, uid=uid, fan_in=12), x
            )
            qml.IsingZZ(phi=self.strength * float(ang), wires=[self.work_wires[i], self.work_wires[j]])

    def _coin_echo(self, x: np.ndarray, head_k: int) -> None:
        # Swap-test-inspired ancilla coin echo with self-inverse S_aw (CSWAP mesh)
        Q = len(self.work_wires)
        if Q == 0:
            return
        m_pre, m_post = self._dual_masks[self._D][head_k]

        def C_pos() -> None:
            # ancilla Z coin (pre mask)
            ang_a = self._delta_coin * self._c(0, head_k % len(self._cset)) * float(np.dot(m_pre, x))
            qml.RZ(phi=self.strength * float(ang_a), wires=self.ancilla)
            # ancilla–work ZZ couplings (use mask-composed rows per target)
            for qi, qw in enumerate(self.work_wires):
                uid = self._uid_hash((400, head_k, qi, qw))
                # compose with target-specific sparse vector, elementwise product with dual mask keeps linearity
                p = self._sparse_mask_vector(D=x.size, uid=uid, fan_in=9)
                g = self._l1_normalize(m_pre * p)
                ang = self._delta_cw * float(np.dot(g, x))
                qml.IsingZZ(phi=self.strength * float(ang), wires=[self.ancilla, qw])

        def C_neg() -> None:
            # ancilla Z coin (post mask) with opposite sign
            ang_a = -self._delta_coin * self._c(1, head_k % len(self._cset)) * float(np.dot(m_post, x))
            qml.RZ(phi=self.strength * float(ang_a), wires=self.ancilla)
            # ancilla–work ZZ couplings (post mask) with opposite sign
            for qi, qw in enumerate(self.work_wires):
                uid = self._uid_hash((401, head_k, qi, qw))
                p = self._sparse_mask_vector(D=x.size, uid=uid, fan_in=9)
                g = self._l1_normalize(m_post * p)
                ang = -self._delta_cw * float(np.dot(g, x))
                qml.IsingZZ(phi=self.strength * float(ang), wires=[self.ancilla, qw])

        # C_echo = C_neg · S_aw · C_pos
        C_pos()
        # self-inverse ancilla-controlled permutation (mesh of CSWAPs)
        for (i, j) in self._cswap_pairs(Q):
            wi, wj = self.work_wires[i], self.work_wires[j]
            qml.CSWAP(wires=[self.ancilla, wi, wj])
        C_neg()

    # ------------------------
    # Public API: feature map
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the HC‑Echo‑DualMask‑XXSide feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare
        x = np.asarray(x, dtype=float)
        D = int(x.size)
        self._ensure_dual_masks_cache(D=D)

        # initial superposition
        qml.H(wires=self.ancilla)
        for qw in self.work_wires:
            qml.H(wires=qw)

        # heads loop
        for k in range(self.heads):
            # pre side encoders
            for l in range(self.layers):
                self._single_qubit_side(x=x, head_k=k, layer_l=l, side=0)
                self._two_qubit_pre(x=x, head_k=k, layer_l=l)
            # ancilla coin echo (uses dual masks)
            self._coin_echo(x=x, head_k=k)
            # post side encoders
            for l in range(self.layers):
                self._single_qubit_side(x=x, head_k=k, layer_l=l, side=1)
                self._two_qubit_post(x=x, head_k=k, layer_l=l)

        # final light ring ZZ to stabilize global phases (optional; degree-1)
        Q = len(self.work_wires)
        if Q > 1:
            for i in range(0, Q - 1, 2):
                wi, wj = self.work_wires[i], self.work_wires[(i + 1) % Q]
                qml.IsingZZ(phi=self.strength * (self._beta_z0 * 0.25), wires=[wi, wj])
