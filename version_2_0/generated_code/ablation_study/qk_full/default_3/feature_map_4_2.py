import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional
import math


class SYKPaMHISv3FeatureMap(BaseFeatureMap):
    """sY-K-PaM-HIS v3 feature map.

    Resource-aware, leader-tied Y parities with adaptive permutations,
    diffuser, and HIS-style parity mixers. Works with any number of qubits.

    Args:
        n_qubits (int): number of qubits.
        blocks (Optional[int]): number of encoding blocks B. If None, set to ceil(F / Q) per sample.
        s_alpha (float): RY scaling in theta = pi * s_alpha * x.
        s_beta (float): RZ scaling in phi = pi * s_beta * x (local and parity-mixed RZ layers).
        s_gamma (float): Y-gadget scaling in theta_y = pi * s_gamma * x (applied with sign compensation).
        diffuser_layers (int): number of CZ ring layers inside each diffuser (between global H layers).
        y_stride (int): activate Y gadget every y_stride blocks (block index b % y_stride == 0).
        y_gadgets (int): number of Y gadgets per active block.
        y_size (int): size m of the qubit set S for each Y gadget (will be forced to odd and <= Q).
        y_skip (int): stride used to pick S qubits deterministically around the leader.
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: Optional[int] = None,
        s_alpha: float = 0.5,
        s_beta: float = 0.5,
        s_gamma: float = 0.6,
        diffuser_layers: int = 2,
        y_stride: int = 4,
        y_gadgets: int = 1,
        y_size: int = 5,
        y_skip: int = 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: Optional[int] = int(blocks) if blocks is not None else None
        self.s_alpha: float = float(s_alpha)
        self.s_beta: float = float(s_beta)
        self.s_gamma: float = float(s_gamma)
        self.diffuser_layers: int = max(0, int(diffuser_layers))
        self.y_stride: int = max(1, int(y_stride))
        self.y_gadgets: int = max(0, int(y_gadgets))
        self.y_size: int = max(1, int(y_size))
        self.y_skip: int = max(1, int(y_skip))

    # -------------------------------
    # internal helpers
    # -------------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _choose_mul(self, F: int, base: int) -> int:
        # choose a multiplier coprime with F; prefer odd near (2*base+1)
        a = (2 * base + 1) % F if F > 1 else 1
        if a == 0:
            a = 1
        if a % 2 == 0:
            a = (a + 1) % F or 1
        # increment by 2 until coprime
        tries = 0
        while self._gcd(a, F) != 1 and tries < F + 5:
            a = (a + 2) % F or 1
            tries += 1
        return a if F > 1 else 1

    def _perm_params(self, F: int, b: int, salt: int) -> Tuple[int, int]:
        a = self._choose_mul(F=F, base=b + 3 * salt)
        o = (b * (b + 1) // 2 + 5 * salt) % F if F > 0 else 0
        return a, o

    def _perm_index(self, q: int, F: int, b: int, salt: int) -> int:
        if F <= 0:
            return 0
        a, o = self._perm_params(F=F, b=b, salt=salt)
        return int((a * q + o) % F)

    def _diffuser(self, Q: int) -> None:
        # H^⊗Q CZ-ring layers H^⊗Q
        for w in range(Q):
            qml.Hadamard(wires=w)
        if Q >= 2:
            for l in range(self.diffuser_layers):
                shift = l % Q
                for i in range(Q):
                    j = (i + 1 + shift) % Q
                    if i != j:
                        qml.CZ(wires=[i, j])
        for w in range(Q):
            qml.Hadamard(wires=w)

    def _mixer_pairs(self, Q: int) -> List[Tuple[int, int]]:
        # two-layer nearest-neighbor brickwork
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        # layer 1: (0,1), (2,3), ...
        for i in range(0, Q - 1, 2):
            pairs.append((i, i + 1))
        # layer 2: (1,2), (3,4), ...
        for i in range(1, Q - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _apply_mixer(self, Q: int) -> List[Tuple[int, int]]:
        pairs = self._mixer_pairs(Q)
        for c, t in pairs:
            qml.CNOT(wires=[c, t])
        return pairs

    def _uncompute_mixer(self, pairs: List[Tuple[int, int]]) -> None:
        for c, t in reversed(pairs):
            qml.CNOT(wires=[c, t])

    def _odd_not_exceed(self, m: int, Q: int) -> int:
        m_eff = min(m, Q)
        if m_eff < 1:
            m_eff = 1
        if m_eff % 2 == 0:
            # prefer odd by reducing if possible, else increase but cap at Q
            if m_eff > 1:
                m_eff -= 1
            elif m_eff + 1 <= Q:
                m_eff += 1
        return m_eff

    def _pick_S(self, Q: int, leader: int, m: int, skip: int) -> List[int]:
        m_eff = self._odd_not_exceed(m=m, Q=Q)
        step = max(1, skip % Q)
        S: List[int] = []
        v = leader % Q
        used = set()
        while len(S) < m_eff and len(used) < Q + m_eff:
            if v not in used:
                S.append(v)
                used.add(v)
            v = (v + step) % Q
        if leader not in S and len(S) > 0:
            S[0] = leader  # ensure leader present
        return S

    def _y_gadget(self, x: np.ndarray, Q: int, F: int, b: int, g: int) -> None:
        # leader selection (deterministic)
        q_leader = (3 * b + 5 * g) % Q
        S = self._pick_S(Q=Q, leader=q_leader, m=self.y_size, skip=self.y_skip)
        # Basis change B = S^\dagger H (apply H then S^\dagger)
        for i in S:
            qml.Hadamard(wires=i)
            qml.adjoint(qml.S)(wires=i)
        # Parity compute to leader via star CNOTs: controls = i, target = leader
        for i in S:
            if i != q_leader:
                qml.CNOT(wires=[i, q_leader])
        # Feature for leader from tau mapping, with sign compensation (negative angle)
        f_idx = self._perm_index(q=q_leader, F=F, b=b, salt=1)  # tau_b mapping uses salt=1
        theta = math.pi * self.s_gamma * float(x[f_idx])
        qml.RZ(phi=-theta, wires=q_leader)
        # Uncompute parity
        for i in reversed(S):
            if i != q_leader:
                qml.CNOT(wires=[i, q_leader])
        # Undo basis change: B^\dagger = H S (apply S then H)
        for i in S:
            qml.S(wires=i)
            qml.Hadamard(wires=i)

    # -------------------------------
    # Core feature map
    # -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = int(self.n_qubits)
        if Q <= 0:
            return
        F: int = int(x.shape[0])
        # Determine blocks per sample if not fixed
        B: int = int(self.blocks) if self.blocks is not None else max(1, int(math.ceil(F / Q)))

        for b in range(B):
            # Diffuser H-E-H
            if self.diffuser_layers > 0:
                self._diffuser(Q=Q)

            # Y-gadgets on selected blocks
            if self.y_gadgets > 0 and (b % self.y_stride) == 0 and Q >= 1:
                for g in range(self.y_gadgets):
                    self._y_gadget(x=x, Q=Q, F=F, b=b, g=g)

            # Parity mixer around global RZ layer
            pairs = self._apply_mixer(Q=Q)
            # RZ on each qubit from tau2 mapping
            for q in range(Q):
                f_idx_tau2 = self._perm_index(q=q, F=F, b=b, salt=2)
                phi2 = math.pi * self.s_beta * float(x[f_idx_tau2])
                qml.RZ(phi=phi2, wires=q)
            self._uncompute_mixer(pairs)

            # Local uploads: RZ then RY with separate feature permutations
            for q in range(Q):
                f_idx_tau = self._perm_index(q=q, F=F, b=b, salt=1)
                f_idx_sig = self._perm_index(q=q, F=F, b=b, salt=0)
                phi1 = math.pi * self.s_beta * float(x[f_idx_tau])
                theta = math.pi * self.s_alpha * float(x[f_idx_sig])
                qml.RZ(phi=phi1, wires=q)
                qml.RY(phi=theta, wires=q)
