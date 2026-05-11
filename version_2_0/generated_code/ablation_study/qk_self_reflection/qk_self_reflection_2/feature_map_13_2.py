import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Sequence, Tuple
import math


class HCLambdaDualMaskEchoXXpreZZpostLCGFeatureMap(BaseFeatureMap):
    """HC-λ-DualMaskEcho-XXpre/ZZpost-LCG feature map.

    Deterministic, non-trainable head-conditioned feature map with linear-in-x angles.
    Works for any number of qubits; defaults tuned for 10-qubit noiseless simulation.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): encoder layers per side (pre/post) per head. Defaults to 2.
        n_heads (int, optional): number of logical heads. Defaults to 2.
        lambda_scale (float, optional): global bandwidth λ. Defaults to 0.8.
        fanin_single (int, optional): sparsity for single-qubit angles. Defaults to 9.
        fanin_pair (int, optional): sparsity for two-qubit angles. Defaults to 4.
        seed (int, optional): seed for deterministic LCG bank. Defaults to 20240531.
        use_expander (bool, optional): include sparse expander entanglers. Defaults to True.
    """

    # ---------------------- init ----------------------
    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        n_heads: int = 2,
        lambda_scale: float = 0.8,
        fanin_single: int = 9,
        fanin_pair: int = 4,
        seed: int = 20240531,
        use_expander: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.depth: int = max(1, int(depth))
        self.n_heads: int = max(1, int(n_heads))
        self.lambda_scale: float = float(lambda_scale)
        self.fanin_single: int = max(1, int(fanin_single))
        self.fanin_pair: int = max(1, int(fanin_pair))
        self.seed: int = int(seed)
        self.use_expander: bool = bool(use_expander)

        # Fixed per-layer scales (kept moderate to avoid angle wrapping; with ||row||_1=1 and x in [0,1]^80)
        self.alpha_X: np.ndarray = np.full(self.depth, np.pi / 2.0)   # RX
        self.alpha_Z: np.ndarray = np.full(self.depth, np.pi / 2.0)   # RZ
        self.alpha_Y: np.ndarray = np.full(self.depth, np.pi / 2.2)   # RY slightly smaller
        # two-qubit tap scales (small)
        self.beta_X: np.ndarray = np.full(self.depth, np.pi / 48.0)   # XX (pre)
        self.beta_Z: np.ndarray = np.full(self.depth, np.pi / 32.0)   # ZZ (post)
        # mixer scales
        self.delta_c: np.ndarray = np.array([np.pi / 4.0, np.pi / 4.0])  # local Z in echo (two steps)
        self.delta_cw: np.ndarray = np.array([np.pi / 6.0, np.pi / 6.0]) # ZZ in echo (two steps)
        self.delta_x: float = float(np.pi / 6.0)  # X-basis ZZ tap (halved per side)
        self.delta_aa: float = float(np.pi / 5.0) # ring ZZ mixer

    # ---------------------- deterministic LCG and helpers ----------------------
    class _LCG:
        def __init__(self, seed: int) -> None:
            self.m = 2 ** 32
            self.a = 1664525
            self.c = 1013904223
            self.state = seed % self.m
        def rand_uint(self) -> int:
            self.state = (self.a * self.state + self.c) % self.m
            return int(self.state)
        def rand_float(self) -> float:
            return self.rand_uint() / float(self.m)

    def _tag_seed(self, *tag: int) -> int:
        h = self.seed & 0xFFFFFFFF
        for t in tag:
            h = (h ^ (t + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2))) & 0xFFFFFFFF
        return int(h)

    def _sparse_row(self, dim: int, k: int, tag: Tuple[int, ...]) -> np.ndarray:
        # deterministic sparse ±1 row with l1-normalization
        k = max(1, min(k, dim))
        rng = self._LCG(self._tag_seed(*tag))
        idxs: List[int] = []
        used = set()
        tries = 0
        while len(idxs) < k and tries < 10 * dim:
            j = rng.rand_uint() % dim
            if j not in used:
                used.add(j)
                idxs.append(int(j))
            tries += 1
        # fallback sequential fill if needed
        j = 0
        while len(idxs) < k:
            if j not in used:
                idxs.append(j)
            j += 1
        v = np.zeros(dim, dtype=float)
        for j in idxs:
            v[j] = -1.0 if (rng.rand_uint() & 1) else 1.0
        l1 = float(np.sum(np.abs(v)))
        v = v / (l1 if l1 != 0.0 else 1.0)
        return v

    def _mask(self, dim: int, head: int, side: int) -> np.ndarray:
        # deterministic ±1 mask via LCG; side: 0=pre, 1=post
        rng = self._LCG(self._tag_seed(777, head, side))
        m = np.ones(dim, dtype=float)
        for j in range(dim):
            m[j] = -1.0 if (rng.rand_uint() & 1) else 1.0
        return m

    @staticmethod
    def _cyclic_shift(vec: np.ndarray, shift: int) -> np.ndarray:
        if vec.size == 0:
            return vec
        s = shift % vec.size
        return np.roll(vec, s)

    def _masked_bank_row(self, dim: int, base_tag: Tuple[int, ...], head: int, side: int, fanin: int, shift_sigma: int) -> np.ndarray:
        # base sparse row, apply cyclic shift, mask, and l1-normalize
        base = self._sparse_row(dim=dim, k=fanin, tag=base_tag)
        base = self._cyclic_shift(base, shift_sigma)
        m = self._mask(dim=dim, head=head, side=side)
        row = m * base
        l1 = float(np.sum(np.abs(row)))
        if l1 == 0.0:
            row = base
            l1 = float(np.sum(np.abs(row)))
        return row / (l1 if l1 != 0.0 else 1.0)

    @staticmethod
    def _dot(row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    # ---------------------- graph helpers ----------------------
    @staticmethod
    def _coprime_step(q: int, base: int) -> int:
        if q <= 1:
            return 1
        s = max(1, base % q)
        if s == 0:
            s = 1
        # ensure gcd(s,q)=1 (prefer odd steps)
        if math.gcd(s, q) != 1:
            s = 1 if math.gcd(1, q) == 1 else 2
            i = 3
            while math.gcd(s, q) != 1 and i < q:
                s = i
                i += 2
        return s

    @staticmethod
    def _disjoint_matching(q: int, step: int) -> List[Tuple[int, int]]:
        if q < 2:
            return []
        used = [False] * q
        pairs: List[Tuple[int, int]] = []
        for a in range(q):
            if used[a]:
                continue
            b = (a + step) % q
            if a == b or used[b]:
                continue
            used[a] = True
            used[b] = True
            pairs.append((a, b))
        return pairs

    @staticmethod
    def _ring_pairs(q: int, step: int) -> List[Tuple[int, int]]:
        if q < 2:
            return []
        edges = set()
        for a in range(q):
            b = (a + step) % q
            if a == b:
                continue
            u, v = (a, b) if a < b else (b, a)
            edges.add((u, v))
        return sorted(edges)

    @staticmethod
    def _apply_rxx(phi: float, a: int, b: int) -> None:
        qml.Hadamard(wires=a)
        qml.Hadamard(wires=b)
        qml.IsingZZ(phi=phi, wires=(a, b))
        qml.Hadamard(wires=a)
        qml.Hadamard(wires=b)

    # ---------------------- encoders ----------------------
    def _entangler_E(self, head: int, layer: int) -> None:
        Q = self.n_qubits
        # CZ ring step 1 and distance-2
        for (a, b) in self._ring_pairs(Q, 1):
            qml.CZ(wires=(a, b))
        if Q >= 4:
            for (a, b) in self._ring_pairs(Q, 2):
                qml.CZ(wires=(a, b))
        # optional sparse expander using fixed generators {1,3,7}
        if self.use_expander:
            gens = [1, 3, 7]
            seen = set(self._ring_pairs(Q, 1) + self._ring_pairs(Q, 2))
            for g in gens:
                for (a, b) in self._ring_pairs(Q, g):
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    qml.CZ(wires=(a, b))

    def _encoder_side(self, x: np.ndarray, head: int, side: int) -> None:
        # side: 0=pre (XX taps), 1=post (ZZ taps)
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale
        for layer in range(self.depth):
            # single-qubit RX -> RZ
            for q in range(Q):
                shift_sigma = (7 * (head + 1) + 11 * side + 5 * layer)  # coprime-based cyclic diversity
                rx_row = self._masked_bank_row(d, (101, head, side, layer, q), head, side, self.fanin_single, shift_sigma)
                rz_row = self._masked_bank_row(d, (102, head, side, layer, q), head, side, self.fanin_single, shift_sigma + 1)
                theta_x = lam * self.alpha_X[layer] * self._dot(rx_row, x)
                theta_z = lam * self.alpha_Z[layer] * self._dot(rz_row, x)
                qml.RX(phi=theta_x, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # degree-1 matching two-qubit taps
            step = self._coprime_step(Q, base=(layer + 1 + 2 * head + 3 * side))
            edges = self._disjoint_matching(Q, step)
            if side == 0:
                # XX via H–RZZ–H
                for (a, b) in edges:
                    r_row = self._masked_bank_row(d, (201, head, side, layer, a, b), head, side, self.fanin_pair, a + b + layer)
                    xi = lam * self.beta_X[layer] * self._dot(r_row, x)
                    self._apply_rxx(phi=xi, a=a, b=b)
            else:
                # ZZ directly
                for (a, b) in edges:
                    r_row = self._masked_bank_row(d, (202, head, side, layer, a, b), head, side, self.fanin_pair, a + b + 2 * layer)
                    zeta = lam * self.beta_Z[layer] * self._dot(r_row, x)
                    qml.IsingZZ(phi=zeta, wires=(a, b))

            # RY then entangler E_{k,ℓ}
            for q in range(Q):
                shift_sigma = (13 * (head + 1) + 17 * side + 19 * layer)
                ry_row = self._masked_bank_row(d, (103, head, side, layer, q), head, side, self.fanin_single, shift_sigma)
                theta_y = lam * self.alpha_Y[layer] * self._dot(ry_row, x)
                qml.RY(phi=theta_y, wires=q)

            self._entangler_E(head=head, layer=layer)

    # ---------------------- mixers ----------------------
    def _perm_Saw(self, j: int) -> None:
        # self-inverse permutation as swap network; alternate offset by j for diversity
        offset = j % 2
        for a in range(offset, self.n_qubits - 1, 2):
            qml.SWAP(wires=(a, a + 1))

    def _mixer_Z_echo(self, x: np.ndarray, head: int) -> None:
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale
        # two echo substeps j=0,1
        for j in range(2):
            # C_pos (pre-mask): local RZ and ZZ ring
            for q in range(Q):
                w_row = self._masked_bank_row(d, (301, head, 0, j, q), head, 0, self.fanin_single, q + 7 * j)
                phi = lam * self.delta_c[j] * self._dot(w_row, x)
                qml.RZ(phi=phi, wires=q)
            step = (j + 1)
            for (a, b) in self._ring_pairs(Q, step):
                p_row = self._masked_bank_row(d, (302, head, 0, j, a, b), head, 0, self.fanin_pair, a + 3 * b + 5 * j)
                ang = lam * self.delta_cw[j] * self._dot(p_row, x)
                qml.IsingZZ(phi=ang, wires=(a, b))

            # S_aw
            self._perm_Saw(j=j)

            # C_neg (post-mask): reverse signs to realize echo contrast
            for q in range(Q):
                w_row = self._masked_bank_row(d, (301, head, 1, j, q), head, 1, self.fanin_single, q + 11 * j)
                phi = -lam * self.delta_c[j] * self._dot(w_row, x)
                qml.RZ(phi=phi, wires=q)
            for (a, b) in self._ring_pairs(Q, step):
                p_row = self._masked_bank_row(d, (302, head, 1, j, a, b), head, 1, self.fanin_pair, a + 5 * b + 7 * j)
                ang = -lam * self.delta_cw[j] * self._dot(p_row, x)
                qml.IsingZZ(phi=ang, wires=(a, b))

    def _mixer_X_tap(self, x: np.ndarray, head: int, side: int) -> None:
        # single X-basis ZZ tap per side with half-scale
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale
        for q in range(Q):
            qml.Hadamard(wires=q)
        step = self._coprime_step(Q, base=(head + 1 + 2 * side))
        for (a, b) in self._ring_pairs(Q, step):
            r_row = self._masked_bank_row(d, (401, head, side, a, b), head, side, self.fanin_pair, a + b)
            ang = lam * (self.delta_x * 0.5) * self._dot(r_row, x)
            qml.IsingZZ(phi=ang, wires=(a, b))
        for q in range(Q):
            qml.Hadamard(wires=q)

    def _mixer_aa_ring(self, x: np.ndarray, head: int) -> None:
        # ancilla ring surrogate on work wires (circulant step 1)
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale
        for (a, b) in self._ring_pairs(Q, 1):
            v_row = self._masked_bank_row(d, (501, head, 0, a, b), head, 0, self.fanin_pair, a + 2 * b)
            ang = lam * self.delta_aa * self._dot(v_row, x)
            qml.IsingZZ(phi=ang, wires=(a, b))

    def _mixer(self, x: np.ndarray, head: int) -> None:
        self._mixer_Z_echo(x=x, head=head)
        self._mixer_X_tap(x=x, head=head, side=0)
        self._mixer_X_tap(x=x, head=head, side=1)
        self._mixer_aa_ring(x=x, head=head)

    # ---------------------- public API ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).ravel()
        # Head-conditioned composition: U_pre -> M -> U_post per head
        for k in range(self.n_heads):
            self._encoder_side(x=x, head=k, side=0)   # pre (XX taps)
            self._mixer(x=x, head=k)
            self._encoder_side(x=x, head=k, side=1)   # post (ZZ taps)
