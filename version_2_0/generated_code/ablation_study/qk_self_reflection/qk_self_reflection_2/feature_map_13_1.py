import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Iterable, List, Sequence, Tuple


class HCLambdaEchoLatinXXZLCGFeatureMap(BaseFeatureMap):
    """HC-λ-Echo-Latin-XXZ-LCG feature map.

    Deterministic, head-stacked encoder–mixer–encoder architecture with
    sparse linear angle functions θ = λ * α * <g, x>. Works for any qubit count.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of encoder layers per head. Defaults to 2.
        n_heads (int, optional): number of logical heads stacked sequentially. Defaults to 2.
        lambda_scale (float, optional): global bandwidth λ. Defaults to 0.8.
        fanin_single (int, optional): sparsity (fan-in) for single-qubit angle rows. Defaults to 9.
        fanin_pair (int, optional): sparsity (fan-in) for two-qubit angle rows. Defaults to 4.
        seed (int, optional): base seed for deterministic LCG bank. Defaults to 1337.
        use_expander (bool, optional): include expander CZ edges {1,3,7} mod Q. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        n_heads: int = 2,
        lambda_scale: float = 0.8,
        fanin_single: int = 9,
        fanin_pair: int = 4,
        seed: int = 1337,
        use_expander: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.n_heads: int = max(1, int(n_heads))
        self.lambda_scale: float = float(lambda_scale)
        self.fanin_single: int = max(1, int(fanin_single))
        self.fanin_pair: int = max(1, int(fanin_pair))
        self.seed: int = int(seed)
        self.use_expander: bool = bool(use_expander)

        # fixed scale constants (chosen to keep |θ| <= π with L1-normalized rows and λ≈0.8)
        self.alpha_X: np.ndarray = np.array([np.pi / 2.0] * self.depth)
        self.alpha_Z: np.ndarray = np.array([np.pi / 2.0] * self.depth)
        self.alpha_Y: np.ndarray = np.array([np.pi / 2.0] * self.depth)
        self.beta_Z: np.ndarray = np.array([np.pi / 3.0] * self.depth)
        self.beta_X: np.ndarray = np.array([np.pi / 3.0] * self.depth)
        self.delta_cw: np.ndarray = np.array([np.pi / 3.0, np.pi / 3.0])  # two echo steps
        self.delta_x: float = float(np.pi / 3.0)
        self.delta_aa: float = float(np.pi / 4.0)

    # ---------------------- Deterministic LCG bank utilities ----------------------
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
        # Deterministic mixing to produce per-object seeds
        h = self.seed & 0xFFFFFFFF
        for t in tag:
            h = (h ^ (t + 0x9E3779B9 + ((h << 6) & 0xFFFFFFFF) + (h >> 2))) & 0xFFFFFFFF
        return int(h)

    def _sparse_row(self, d: int, k: int, tag: Tuple[int, ...]) -> np.ndarray:
        # Deterministic sparse ±1 row with L1 normalization
        k = max(1, min(k, d))
        rng = self._LCG(self._tag_seed(*tag))
        # sample k unique indices by reservoir-like deterministic sampling
        idxs: List[int] = []
        chosen = set()
        attempts = 0
        while len(idxs) < k and attempts < 10 * d:
            j = rng.rand_uint() % d
            if j not in chosen:
                chosen.add(j)
                idxs.append(int(j))
            attempts += 1
        # fall back to sequential fill if needed
        j_fill = 0
        while len(idxs) < k:
            if j_fill not in chosen:
                idxs.append(j_fill)
            j_fill += 1
        vec = np.zeros(d, dtype=float)
        for j in idxs:
            sgn = -1.0 if (rng.rand_uint() & 1) else 1.0
            vec[j] = sgn
        l1 = float(np.sum(np.abs(vec)))
        if l1 == 0.0:
            vec[0] = 1.0
            l1 = 1.0
        vec /= l1
        return vec

    # ---------------------- Graph helpers ----------------------
    @staticmethod
    def _matching_pairs(n: int, offset: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = offset % 2
        for a in range(start, n - 1, 2):
            pairs.append((a, a + 1))
        return pairs

    @staticmethod
    def _ring_pairs(n: int, step: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        pairs = set()
        for q in range(n):
            p = (q + step) % n
            if q != p:
                a, b = (q, p) if q < p else (p, q)
                pairs.add((a, b))
        return sorted(pairs)

    def _expander_pairs(self, n: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        gens = [1, 3, 7] if self.use_expander else [1]
        edges = set()
        for g in gens:
            for q in range(n):
                p = (q + g) % n
                if q != p:
                    a, b = (q, p) if q < p else (p, q)
                    edges.add((a, b))
        return sorted(edges)

    @staticmethod
    def _apply_xx_phase(angle: float, wires: Tuple[int, int]) -> None:
        qml.Hadamard(wires=wires[0])
        qml.Hadamard(wires=wires[1])
        qml.IsingZZ(phi=angle, wires=wires)
        qml.Hadamard(wires=wires[0])
        qml.Hadamard(wires=wires[1])

    # ---------------------- Angle builders ----------------------
    def _dot(self, row: np.ndarray, x: np.ndarray) -> float:
        return float(np.dot(row, x))

    # ---------------------- Circuit blocks ----------------------
    def _encoder(self, x: np.ndarray, head: int) -> None:
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale

        for layer in range(self.depth):
            # Single-qubit rotations RX -> RZ
            for q in range(Q):
                rx_row = self._sparse_row(d, self.fanin_single, (1, head, layer, q))
                rz_row = self._sparse_row(d, self.fanin_single, (2, head, layer, q))
                theta_x = lam * self.alpha_X[layer] * self._dot(rx_row, x)
                theta_z = lam * self.alpha_Z[layer] * self._dot(rz_row, x)
                qml.RX(phi=theta_x, wires=q)
                qml.RZ(phi=theta_z, wires=q)

            # Degree-1 matching ZZ (Z coupling)
            for (a, b) in self._matching_pairs(Q, offset=(layer + head) % 2):
                r_row = self._sparse_row(d, self.fanin_pair, (3, head, layer, a, b))
                zeta = lam * self.beta_Z[layer] * self._dot(r_row, x)
                qml.IsingZZ(phi=zeta, wires=(a, b))

            # Disjoint degree-1 matching XX via H–ZZ–H
            for (a, b) in self._matching_pairs(Q, offset=(layer + head + 1) % 2):
                r_row = self._sparse_row(d, self.fanin_pair, (4, head, layer, a, b))
                xi = lam * self.beta_X[layer] * self._dot(r_row, x)
                self._apply_xx_phase(angle=xi, wires=(a, b))

            # RY per qubit
            for q in range(Q):
                ry_row = self._sparse_row(d, self.fanin_single, (5, head, layer, q))
                theta_y = lam * self.alpha_Y[layer] * self._dot(ry_row, x)
                qml.RY(phi=theta_y, wires=q)

            # EntanglerPattern: CZ ring (step 1), distance-2, and expander
            used = set()
            for edge in self._ring_pairs(Q, 1) + self._ring_pairs(Q, 2) + self._expander_pairs(Q):
                if edge in used:
                    continue
                used.add(edge)
                qml.CZ(wires=edge)

    def _perm_saw(self) -> None:
        # Involution: swap adjacent pairs
        for (a, b) in self._matching_pairs(self.n_qubits, offset=0):
            qml.SWAP(wires=(a, b))

    def _mixer_Z_echo(self, x: np.ndarray, head: int) -> None:
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale

        # two echo steps j=0,1
        for j in range(2):
            # C_pos: local Z phases + ZZ ring couplings (step depends on j)
            for q in range(Q):
                w_row = self._sparse_row(d, self.fanin_single, (6, head, j, q))
                phi = lam * self.delta_cw[j] * self._dot(w_row, x)
                qml.RZ(phi=phi, wires=q)

            # ZZ on ring with step = j+1
            for (a, b) in self._ring_pairs(Q, step=j + 1):
                p_row = self._sparse_row(d, self.fanin_pair, (7, head, j, a, b))
                ang = lam * (self.delta_cw[j] / 2.0) * self._dot(p_row, x)
                qml.IsingZZ(phi=ang, wires=(a, b))

            # S_aw permutation (self-inverse)
            self._perm_saw()

            # C_neg: reverse only the local Z phases (echo)
            for q in range(Q):
                w_row = self._sparse_row(d, self.fanin_single, (6, head, j, q))
                phi = -lam * self.delta_cw[j] * self._dot(w_row, x)
                qml.RZ(phi=phi, wires=q)

    def _mixer_X_tap(self, x: np.ndarray, head: int, side: int) -> None:
        # side: 0=pre, 1=post
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale

        # taps
        for q in range(Q):
            qml.Hadamard(wires=q)

        # ZZ under X-basis, use ring with step depending on (head,side)
        step = (1 + head + side) % max(2, Q)
        if step == 0:
            step = 1
        for (a, b) in self._ring_pairs(Q, step=step):
            p_row = self._sparse_row(d, self.fanin_pair, (8, head, side, a, b))
            ang = lam * (self.delta_x / 2.0) * self._dot(p_row, x)
            qml.IsingZZ(phi=ang, wires=(a, b))

        for q in range(Q):
            qml.Hadamard(wires=q)

    def _mixer_aa_ring(self, x: np.ndarray, head: int) -> None:
        # Ancilla ring surrogate on work qubits (circulant ZZ)
        Q = self.n_qubits
        d = int(x.shape[0])
        lam = self.lambda_scale
        for (a, b) in self._ring_pairs(Q, step=1):
            v_row = self._sparse_row(d, self.fanin_pair, (9, head, a, b))
            ang = lam * self.delta_aa * self._dot(v_row, x)
            qml.IsingZZ(phi=ang, wires=(a, b))

    def _mixer(self, x: np.ndarray, head: int) -> None:
        # Full per-head mixer
        self._mixer_Z_echo(x=x, head=head)
        self._mixer_X_tap(x=x, head=head, side=0)
        self._mixer_X_tap(x=x, head=head, side=1)
        self._mixer_aa_ring(x=x, head=head)

    # ---------------------- Public API ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure float64 for stable inner products
        x = np.asarray(x, dtype=float).ravel()
        # Sequential head-stacked: U_k(x) -> M^(k)(x) -> U_k(x) for k in [0..H-1]
        for k in range(self.n_heads):
            self._encoder(x=x, head=k)
            self._mixer(x=x, head=k)
            self._encoder(x=x, head=k)
