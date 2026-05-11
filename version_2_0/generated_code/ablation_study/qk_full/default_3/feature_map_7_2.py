import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Dict, Tuple, List
import pennylane as qml


class HPMTv7LCGAXMPrimePP(BaseFeatureMap):
    """HPMT‑v7‑LCG‑AXM‑PRIME++ feature map (scrambled prime mapping, axis mixing, sparse parity).

    Deterministic, non-trainable, linear encodings with:
    - kappa = pi/4
    - s_{b,q} from a 7-length palette with step s_step=3
    - scramble+floor mapping using prime P >= max(F,97)
    - multiplicative generators with primitive roots modulo P
    - 11-bit LFSR axis/scale mixing (checkerboard)
    - optional sparse X-parity star every K blocks (default K=5)

    Works with any number of qubits (n_qubits). Recommended evaluation: n_qubits=10.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 64,
        parity_every_k: int = 5,
        parity_star_size: int = 3,
        enable_parity: bool = True,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            depth (int, optional): number of logical blocks B. Defaults to 64.
            parity_every_k (int, optional): insert sparse X-parity every K blocks. Defaults to 5.
            parity_star_size (int, optional): star size used by parity gadget. Defaults to 3.
            enable_parity (bool, optional): toggle the parity gadget. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.parity_every_k: int = max(0, int(parity_every_k))
        self.parity_star_size: int = max(2, int(parity_star_size))
        self.enable_parity: bool = bool(enable_parity)

        # Canonical constants (fixed by design)
        self._kappa: float = math.pi / 4.0
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self._s_palette: Tuple[float, ...] = (
            1.0,
            1.0 / math.sqrt(2.0),
            1.0 / phi,
            1.0 / math.pi,
            1.0 / 2.0,
            2.0 / 3.0,
            3.0 / 5.0,
        )
        self._s_step: int = 3  # co-prime to L=7
        self._scramble_m: int = 5  # gcd(m,P)=1, and m != chosen primitive roots
        self._perm_mult: int = 1  # identity permutation by default
        self._perm_add: int = 0
        self._d1_seed: int = 13
        self._d2_seed: int = 29

        # cache: number-theory objects per feature dimension F
        self._nt_cache: Dict[int, Tuple[int, int, int]] = {}

        # entangler policy
        self._ring_on_odd_b: bool = True

    # ------------------------------ number theory utils ------------------------------
    @staticmethod
    def _is_prime(p: int) -> bool:
        if p < 2:
            return False
        if p % 2 == 0:
            return p == 2
        r = int(math.sqrt(p))
        for k in range(3, r + 1, 2):
            if p % k == 0:
                return False
        return True

    @classmethod
    def _next_prime(cls, n: int) -> int:
        p = max(2, n)
        if p % 2 == 0:
            p += 1
        while not cls._is_prime(p):
            p += 2
        return p

    @staticmethod
    def _prime_factors(n: int) -> List[int]:
        factors: List[int] = []
        d = 2
        while d * d <= n:
            if n % d == 0:
                factors.append(d)
                while n % d == 0:
                    n //= d
            d += 1 if d == 2 else 2
        if n > 1:
            factors.append(n)
        return factors

    @classmethod
    def _primitive_root_mod_prime(cls, p: int) -> int:
        if p == 2:
            return 1
        phi = p - 1
        pf = cls._prime_factors(phi)
        for g in range(2, p):
            ok = True
            for q in pf:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _prepare_nt(self, F: int) -> Tuple[int, int, int]:
        # returns (P, a1, a2) and caches by F
        if F in self._nt_cache:
            return self._nt_cache[F]
        P = self._next_prime(max(F, 97))
        a1 = self._primitive_root_mod_prime(P)
        # choose a different primitive root for a2 deterministically
        a2 = a1
        g = a1 + 1
        while True:
            if g >= P:
                g = 2
            # ensure primitive and distinct from a1 and scramble m
            is_primitive = True
            phi = P - 1
            for q in self._prime_factors(phi):
                if pow(g, phi // q, P) == 1:
                    is_primitive = False
                    break
            if is_primitive and g != a1 and g != self._scramble_m:
                a2 = g
                break
            g += 1
        self._nt_cache[F] = (P, a1, a2)
        return P, a1, a2

    # ------------------------------ LFSR (11-bit) -----------------------------------
    class _LFSR11:
        def __init__(self, seed: int = 0x5A3) -> None:
            self.state = seed & 0x7FF
            if self.state == 0:
                self.state = 1
            # taps for polynomial x^11 + x^9 + 1 (Galois form) => mask with bits 10 and 8
            self.mask = (1 << 10) | (1 << 8)

        def step(self) -> int:
            lsb = self.state & 1
            self.state >>= 1
            if lsb:
                self.state ^= self.mask
            return lsb

    # ------------------------------ mapping utilities --------------------------------
    def _scramble_floor_map(self, residue: int, F: int, P: int) -> int:
        # Step1: multiplicative scramble, Step2: rescale+floor, Step3: small affine permutation
        r = (self._scramble_m * (residue % P)) % P
        idx = int((r * F) // P)
        # optional small permutation (identity by default)
        idx = (self._perm_mult * idx + self._perm_add) % F
        return idx

    def _sigma_tau_residues(self, b: int, q: int, d1_b: int, d2_b: int, P: int) -> Tuple[int, int, int]:
        # base sigma residue over Z_P
        o_b = (11 * b) % P
        sigma = (o_b + 7 * q) % P
        tau = (sigma + d1_b) % P
        tau2 = (sigma + d2_b) % P
        return sigma, tau, tau2

    # ------------------------------ entanglers and parity ----------------------------
    def _brickwork_entangler(self, b: int, wires: List[int]) -> None:
        Q = len(wires)
        for i in range(0, Q - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        for i in range(1, Q - 1, 2):
            qml.CZ(wires=[wires[i], wires[i + 1]])
        if self._ring_on_odd_b and (b % 2 == 1) and Q > 2:
            qml.CZ(wires=[wires[-1], wires[0]])

    def _parity_tree_edges(self, wires: List[int]) -> List[Tuple[int, int]]:
        cur = list(wires)
        edges: List[Tuple[int, int]] = []
        while len(cur) > 1:
            nxt: List[int] = []
            i = 0
            L = len(cur)
            while i + 1 < L:
                a = cur[i]
                b = cur[i + 1]
                edges.append((b, a))  # CNOT control b -> target a (compute parity into a)
                nxt.append(a)
                i += 2
            if i < L:
                nxt.append(cur[i])
            cur = nxt
        return edges

    def _apply_U_M(self, wires: List[int], forward: bool = True) -> None:
        edges = self._parity_tree_edges(wires)
        seq = edges if forward else list(reversed(edges))
        for control, target in seq:
            qml.CNOT(wires=[control, target])

    def _sparse_x_parity(self, b: int, leader: int, group: List[int], angle: float) -> None:
        # X-parity compute/uncompute around an RZ on the leader, in X basis (H toggles)
        for w in group:
            qml.Hadamard(wires=w)
        for t in group:
            if t != leader:
                qml.CNOT(wires=[leader, t])
        qml.RZ(phi=angle, wires=leader)
        for t in reversed(group):
            if t != leader:
                qml.CNOT(wires=[leader, t])
        for w in reversed(group):
            qml.Hadamard(wires=w)

    # -------------------------------- main feature map -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample compressed to 80 features by PCA, normalized to [0,1].

        Args:
            x (np.ndarray): input data shape is (F,), typically F=80.
        """
        Q = int(self.n_qubits)
        wires = list(range(Q))
        F = int(x.shape[0])
        P, a1, a2 = self._prepare_nt(F)

        # initialize multiplicative generators and LFSR
        d1 = self._d1_seed % P
        if d1 == 0:
            d1 = 1
        d2 = self._d2_seed % P
        if d2 == 0:
            d2 = 1
        lfsr = self._LFSR11(seed=0x5A3)

        L = len(self._s_palette)
        s0 = 0

        for b in range(self.depth):
            # block-specific generator updates (use current values for this b)
            d1_b = d1
            d2_b = d2
            # next for following block
            d1 = (d1 * a1) % P
            d2 = (d2 * a2) % P

            # axis/scale bits
            axis_bit_block = (lfsr.step() ^ (d1_b & 1)) & 1
            scale_bit_block = (lfsr.step() ^ (d2_b & 1)) & 1

            # H^\otimes Q
            for q in wires:
                qml.Hadamard(wires=q)
            # E_b
            self._brickwork_entangler(b=b, wires=wires)
            # H^\otimes Q
            for q in wires:
                qml.Hadamard(wires=q)

            # optional sparse X-parity gadget
            if self.enable_parity and self.parity_every_k > 0 and ((b + 1) % self.parity_every_k == 0):
                m = min(self.parity_star_size, Q)
                leader = wires[b % Q]
                start_idx = wires.index(leader)
                group = [wires[(start_idx + j) % Q] for j in range(m)]
                # choose a deterministic feature index for the gadget
                sigma_res, _, _ = self._sigma_tau_residues(b=b, q=leader, d1_b=d1_b, d2_b=d2_b, P=P)
                tauX_res = (sigma_res + 3 * d1_b + 5 * d2_b + 7 * b) % P
                tauX_idx = self._scramble_floor_map(residue=tauX_res, F=F, P=P)
                # scale for leader wire
                s_idx = (s0 + self._s_step * b + leader + (L // 2 if scale_bit_block else 0)) % L
                s_val = self._s_palette[s_idx]
                angle = float(self._kappa * s_val * float(x[tauX_idx]))
                self._sparse_x_parity(b=b, leader=leader, group=group, angle=angle)

            # U_M^\dagger
            self._apply_U_M(wires=wires, forward=False)
            # product RZ(kappa * s_{b,q} * x_{tau2_b(q)})
            for q in wires:
                sigma_res, tau_res, tau2_res = self._sigma_tau_residues(b=b, q=q, d1_b=d1_b, d2_b=d2_b, P=P)
                tau2_idx = self._scramble_floor_map(residue=tau2_res, F=F, P=P)
                s_idx = (s0 + self._s_step * b + q + (L // 2 if scale_bit_block else 0)) % L
                s_val = self._s_palette[s_idx]
                qml.RZ(phi=float(self._kappa * s_val * float(x[tau2_idx])), wires=q)
            # U_M
            self._apply_U_M(wires=wires, forward=True)

            # local uploads per wire: RZ(...tau_b(q)) then A_{b,q}(...sigma_b(q))
            for q in wires:
                sigma_res, tau_res, _ = self._sigma_tau_residues(b=b, q=q, d1_b=d1_b, d2_b=d2_b, P=P)
                tau_idx = self._scramble_floor_map(residue=tau_res, F=F, P=P)
                sigma_idx = self._scramble_floor_map(residue=sigma_res, F=F, P=P)

                s_idx = (s0 + self._s_step * b + q + (L // 2 if scale_bit_block else 0)) % L
                s_val = self._s_palette[s_idx]

                # RZ upload
                qml.RZ(phi=float(self._kappa * s_val * float(x[tau_idx])), wires=q)

                # Axis mixing with checkerboard: RX if (axis_bit XOR q_parity)==0 else RY
                axis_bit_q = axis_bit_block ^ (q & 1)
                angle_A = float(self._kappa * s_val * float(x[sigma_idx]))
                if axis_bit_q == 0:
                    qml.RX(phi=angle_A, wires=q)
                else:
                    qml.RY(phi=angle_A, wires=q)
