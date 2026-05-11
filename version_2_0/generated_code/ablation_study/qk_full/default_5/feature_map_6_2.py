import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List, Tuple
import pennylane as qml


class LoPAXACEV2FeatureMap(BaseFeatureMap):
    """LoPAX‑ACE v2 feature map — TN‑friendly entanglers and distributed parity.

    Deterministic time-multiplexed linear angle encoding with local windows (E1),
    dilated or butterfly long-range entanglers (E2), RX echo, and rotating 3-qubit
    parity gadgets per layer. Works for any number of qubits and feature dimension d.

    Args:
        n_qubits (int): number of qubits.
        L (Optional[int]): number of layers. If None, set to ceil(d/n_qubits). For n=10 and d>=80,
            the recommended default is L=8.
        epsilon (float): layer slope for m_l = min(1 + epsilon*l, cap).
        cap (float): maximum value for m_l.
        w_local (int): local window size for E1 entanglers (default 4).
        entangler_mode (str): 'dilated' (default) or 'butterfly'.
        sparse_e2 (bool): if True, use disjoint matching for E2 (q even only) to reduce edge count.
        h_max (Optional[int]): max hop for dilated E2. If None, set to min(ceil(n/4), 8).
        n_parity_blocks (Optional[int]): number of 3-qubit parity gadgets per layer; if None, set to max(1, n//8).
        sY (float): scale for RY upload angles (radians at |x|=1 and m_l=1).
        sZ (float): scale for RZ channel (radians at |x|=1 and m_l=1).
        sE (float): scale for RX echo channel (radians at |x|=1 and m_l=1).
        sPar (float): scale for parity RZ rotation (radians at |x|=1 and m_l=1).
    """

    def __init__(
        self,
        n_qubits: int,
        L: Optional[int] = None,
        epsilon: float = 0.06,
        cap: float = 1.25,
        w_local: int = 4,
        entangler_mode: str = "dilated",
        sparse_e2: bool = True,
        h_max: Optional[int] = None,
        n_parity_blocks: Optional[int] = None,
        sY: float = 0.50,
        sZ: float = 0.50,
        sE: float = 0.30,
        sPar: float = 0.35,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        # depth default: coverage L_min = ceil(d/n). If n=10 and d>=80, prefer 8
        self.L_default_10 = 8
        self.L: Optional[int] = L  # resolved per-call when d known
        self.epsilon: float = float(epsilon)
        self.cap: float = float(cap)
        # entanglers
        self.w_local: int = int(max(1, w_local))
        self.entangler_mode: str = entangler_mode.lower()
        self.sparse_e2: bool = bool(sparse_e2)
        self.h_max_user: Optional[int] = None if h_max is None else int(max(1, h_max))
        # parity
        self.n_parity_blocks_user: Optional[int] = None if n_parity_blocks is None else int(max(0, n_parity_blocks))
        # channel scales (safe perturbative defaults)
        self.sY: float = float(sY)
        self.sZ: float = float(sZ)
        self.sE: float = float(sE)
        self.sPar: float = float(sPar)

    # --------------------------- helpers ---------------------------
    @staticmethod
    def _coprime_step(d: int) -> int:
        # choose a small coprime step for time-multiplexing
        for c in (7, 11, 13, 17, 19, 23, 29, 31):
            if math.gcd(c % d if d > 0 else 1, d) == 1:
                return c % d if d > 0 else 1
        return 1 if d != 2 else 1  # fallback

    @staticmethod
    def _lin3(x: np.ndarray, j: int) -> float:
        # 3-tap linear filter with L1 norm 1: [1/4, 1/2, 1/4]
        d = int(x.shape[0])
        if d <= 0:
            return 0.0
        jm1 = (j - 1) % d
        jp1 = (j + 1) % d
        return 0.25 * float(x[jm1]) + 0.5 * float(x[j]) + 0.25 * float(x[jp1])

    def _idx(self, l: int, q: int, d: int, s: int) -> int:
        # time-multiplex map: pi_l(q) = (q + l*s) mod d
        return (q + l * s) % d

    def _edges_e1_windows(self, n: int) -> List[Tuple[int, int]]:
        # Local edges within size w_local windows: (q,q+1) and (q,q+2) if inside the same window
        if n < 2:
            return []
        edges: List[Tuple[int, int]] = []
        w = max(1, self.w_local)
        for b in range(0, n, w):
            end = min(n, b + w) - 1
            for q in range(b, min(n, b + w)):
                q1 = q + 1
                q2 = q + 2
                if q1 <= end:
                    edges.append((q, q1))
                if q2 <= end:
                    edges.append((q, q2))
        return edges

    def _edges_e2_dilated(self, n: int, l: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        h_max = self.h_max_user if self.h_max_user is not None else min(int(math.ceil(n / 4)), 8)
        if h_max < 3:
            return []
        hop_space = list(range(3, h_max + 1))  # avoid duplicates with E1 (1 and 2)
        hop = hop_space[l % len(hop_space)] if hop_space else 3
        edges: List[Tuple[int, int]] = []
        if self.sparse_e2:
            for q in range(0, n, 2):
                p = (q + hop) % n
                if q < p:
                    edges.append((q, p))
        else:
            for q in range(n):
                p = (q + hop) % n
                if q < p:
                    edges.append((q, p))
        return edges

    def _edges_e2_butterfly(self, n: int, l: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        kmax = int(math.floor(math.log2(n))) if n > 1 else 0
        if kmax <= 0:
            return []
        k = l % kmax
        step = 1 << k
        edges: List[Tuple[int, int]] = []
        # pair q with q XOR step when in range; unique pairs q < p
        for q in range(n):
            p = q ^ step
            if p < n and q < p:
                edges.append((q, p))
        return edges

    def _apply_edges(self, edges: List[Tuple[int, int]]) -> None:
        for a, b in edges:
            qml.CZ(wires=[a, b])

    def _apply_parity_triplet(self, a: int, b: int, c: int, theta: float) -> None:
        # compute Z-parity of (a,b) into c, rotate Z on c, uncompute
        qml.CNOT(wires=[a, c])
        qml.CNOT(wires=[b, c])
        qml.RZ(phi=theta, wires=c)
        qml.CNOT(wires=[b, c])
        qml.CNOT(wires=[a, c])

    # ------------------------- main circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the LoPAX‑ACE v2 feature map circuit.

        Args:
            x (np.ndarray): input data shape is (d,).
        """
        n = self.n_qubits
        d = int(x.shape[0])
        if d <= 0 or n <= 0:
            return

        # resolve depth and steps
        s = self._coprime_step(d=d)
        L_min = int(math.ceil(d / max(1, n)))
        if self.L is None:
            # prefer 8 for the common case (n=10, d>=80), else coverage
            L = self.L_default_10 if (n == 10 and d >= 80) else max(1, L_min)
        else:
            L = max(1, int(self.L))

        # parity blocks per layer
        t_blocks = self.n_parity_blocks_user if self.n_parity_blocks_user is not None else max(1, n // 8)
        t_blocks = min(t_blocks, max(0, n // 3))  # at most disjoint triplets

        # per-layer construction
        for l in range(L):
            m_l = min(1.0 + self.epsilon * (l + 1), self.cap)

            # Upload RY channel
            for q in range(n):
                j = self._idx(l=l, q=q, d=d, s=s)
                val = self._lin3(x=x, j=j)
                theta = m_l * self.sY * val
                qml.RY(phi=theta, wires=q)

            # Z channel (single tap per wire with deterministic offset)
            for q in range(n):
                j0 = self._idx(l=l, q=q, d=d, s=s)
                jz = (j0 + (l + 1) * s) % d
                val = self._lin3(x=x, j=jz)
                theta = m_l * self.sZ * val
                qml.RZ(phi=theta, wires=q)

            # Local entanglers E1 within windows
            e1_edges = self._edges_e1_windows(n=n)
            self._apply_edges(edges=e1_edges)

            # RX echo channel
            for q in range(n):
                j0 = self._idx(l=l, q=q, d=d, s=s)
                je = (j0 + d // 2 + 3) % d
                val = self._lin3(x=x, j=je)
                theta = m_l * self.sE * val
                qml.RX(phi=theta, wires=q)

            # Distributed parity gadgets (t disjoint triplets)
            if n >= 3 and t_blocks > 0:
                # rotating selection of disjoint triplets
                base = (3 * l) % n
                used = set()
                made = 0
                q_idx = base
                while made < t_blocks and len(used) + 2 < n:
                    a = q_idx % n
                    b = (q_idx + 1) % n
                    c = (q_idx + 2) % n
                    if a not in used and b not in used and c not in used:
                        jp = (self._idx(l=l, q=made, d=d, s=s) + 5 * made) % d
                        val = self._lin3(x=x, j=jp)
                        theta = m_l * self.sPar * val
                        self._apply_parity_triplet(a=a, b=b, c=c, theta=theta)
                        used.update({a, b, c})
                        made += 1
                    q_idx += 3

            # Long-range entanglers E2
            if self.entangler_mode == "butterfly":
                e2_edges = self._edges_e2_butterfly(n=n, l=l)
                self._apply_edges(edges=e2_edges)
            elif self.entangler_mode == "dilated":
                e2_edges = self._edges_e2_dilated(n=n, l=l)
                self._apply_edges(edges=e2_edges)
            else:
                # no E2
                pass
