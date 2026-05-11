import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class HCAWEchoSideAltDualHOSFeatureMap(BaseFeatureMap):
    """HC‑AWEcho‑SideAlt‑DualHOS feature map.

    Head‑conditioned ancilla–work echo with side‑alternated in‑encoder RZZ
    placements and dual‑mask Walsh/Hadamard‑like (HOS) row banks.
    All angles are strictly linear in x and scaled by a global bandwidth.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of encoder layers per side. Defaults to 2.
        ancillas (int, optional): number of ancilla/head qubits. Defaults to 2.
        bandwidth (float, optional): global bandwidth scalar λ. Defaults to 2.0.
        product_state (bool, optional): disable work‑work in‑encoder RZZs if True. Defaults to False.
        pooling (bool, optional): enable ancilla ring pooling in the mixer. Defaults to True.
        seed (int, optional): deterministic seed for row generation. Defaults to 23.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        ancillas: int = 2,
        bandwidth: float = 2.0,
        product_state: bool = False,
        pooling: bool = True,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.ancillas: int = max(0, int(ancillas))
        self.bandwidth: float = float(bandwidth)
        self.product_state: bool = bool(product_state)
        self.pooling: bool = bool(pooling)
        self.seed: int = int(seed)

        # layer scales (chosen to target balanced ED on 10‑qubit, but qubit‑independent)
        self.Ax: List[float] = [1.10 * np.pi] * self.depth
        self.Az: List[float] = [0.80 * np.pi] * self.depth
        self.Ay: List[float] = [1.10 * np.pi] * self.depth
        # side‑alternated in‑encoder RZZ strengths (pre uses stronger than post)
        self.Bzz_pre: List[float] = [0.28 * np.pi] * self.depth
        self.Bzz_post: List[float] = [0.18 * np.pi] * self.depth
        # ancilla‑work and ancilla‑ancilla mixer strengths
        self.B_aw: float = 0.55 * np.pi
        self.B_aa: float = 0.22 * np.pi

        # internal constants
        self._dim_x: int = 80
        self._latin_stride: int = 2  # deterministic sparse AW coverage
        self._perm_shift: int = 1    # circulant S_aw shift

        # LCG parameters for deterministic low‑coherence indexing
        self._lcg_m: int = 2**61 - 1
        self._lcg_a: int = 2862933555777941757 % self._lcg_m
        self._lcg_c: int = 3037000493 % self._lcg_m

    # ----------------------- helpers: wires & combinatorics -----------------------
    def _split_wires(self) -> Tuple[List[int], List[int]]:
        if self.n_qubits <= 1:
            return [], [0]
        a = min(max(0, self.ancillas), self.n_qubits - 1)
        anc = list(range(a))
        work = list(range(a, self.n_qubits))
        return anc, work

    def _degree1_pairs(self, work: List[int], offset: int) -> List[Tuple[int, int]]:
        # disjoint nearest‑neighbor matching: (0,1),(2,3)... or shifted (1,2),(3,4)...
        pairs: List[Tuple[int, int]] = []
        W = len(work)
        if W < 2:
            return pairs
        start = offset % 2
        i = start
        while i + 1 < W:
            pairs.append((work[i], work[i + 1]))
            i += 2
        return pairs

    def _aw_edges(self, anc: List[int], work: List[int]) -> List[Tuple[int, int]]:
        # Latin coverage: each ancilla taps every _latin_stride‑th work qubit with phase shift by anc index
        edges: List[Tuple[int, int]] = []
        if len(anc) == 0 or len(work) == 0:
            return edges
        for ai, a in enumerate(anc):
            for wi, w in enumerate(work):
                if (wi + ai) % self._latin_stride == 0:
                    edges.append((a, w))
        return edges

    # ----------------------- helpers: deterministic HOS rows -----------------------
    def _lcg_next(self, s: int) -> int:
        return (self._lcg_a * s + self._lcg_c) % self._lcg_m

    def _parity(self, z: int) -> int:
        # returns 0 for even, 1 for odd
        z ^= z >> 32
        z ^= z >> 16
        z ^= z >> 8
        z ^= z >> 4
        z &= 0xF
        return (0x6996 >> z) & 1

    def _walsh_row(self, idx: int, dim: int) -> np.ndarray:
        # Hadamard/Walsh‑like row: w[j] = (-1)^{parity(idx & j)}
        j = np.arange(dim, dtype=np.int64)
        vv = ((idx & j) != 0).astype(np.int64)
        # parity over bits of (idx & j): use bitcount modulo 2
        # approximate efficiently: for deterministic variety, mix with idx>>1
        parity = (vv & 1) ^ (((idx >> 1) & j) != 0).astype(np.int64)
        w = 1.0 - 2.0 * parity.astype(float)
        return w

    def _dual_mask(self, side: int, key: int, dim: int) -> np.ndarray:
        # dual side masks: pre and post use different ±1 patterns
        base = (self.seed ^ (0x9E3779B97F4A7C15 * (1 + side)) ^ (key * 0xBF58476D1CE4E5B9)) & ((1 << 32) - 1)
        j = np.arange(dim, dtype=np.int64)
        mask = 1.0 - 2.0 * (((base & j) != 0).astype(float))
        return mask

    def _shift(self, v: np.ndarray, sigma: int) -> np.ndarray:
        return np.roll(v, int(sigma) % v.shape[0])

    def _row(self, role: int, layer: int, wire_key: int, side: int, ext: int = 0, dim: int = 80) -> np.ndarray:
        # role tags: 0=RX,1=RZ,2=RY,3=RZZ,4=AW,5=AA
        # deterministic indices via LCG
        s = (self.seed + 37 * role + 97 * (layer + 1) + 131 * (wire_key + 3) + 181 * (side + 5) + 199 * (ext + 7)) % self._lcg_m
        s = self._lcg_next(s)
        walsh_idx = int(s % dim)
        s = self._lcg_next(s)
        shift_sigma = int((1 + side) * 3 + (s % (dim - 1)))  # coprime‑like shifts
        base = self._walsh_row(idx=walsh_idx, dim=dim)
        base = self._shift(base, sigma=shift_sigma)
        mask = self._dual_mask(side=side, key=wire_key + role * 13 + layer * 3 + ext, dim=dim)
        g = base * mask
        # ℓ1 renormalization (constant across inputs for ±1 rows)
        g = g / float(dim)
        return g

    # ----------------------- blocks -----------------------
    def _encoder_side(self, x: np.ndarray, work: List[int], side: int) -> None:
        if len(work) == 0:
            return
        for l in range(self.depth):
            # RX
            for qi, w in enumerate(work):
                rx_row = self._row(role=0, layer=l, wire_key=qi, side=side)
                ang = self.bandwidth * self.Ax[l] * float(np.dot(rx_row, x))
                qml.RX(phi=ang, wires=w)
            # side‑alternated degree‑1 RZZ placement
            if not self.product_state:
                pairs = self._degree1_pairs(work=work, offset=0 if side == 0 else 1)
                for ei, (u, v) in enumerate(pairs):
                    rzz_row = self._row(role=3, layer=l, wire_key=ei, side=side)
                    coef = self.Bzz_pre[l] if side == 0 else self.Bzz_post[l]
                    ang = self.bandwidth * coef * float(np.dot(rzz_row, x))
                    qml.IsingZZ(phi=ang, wires=[u, v])
            # RZ then RY
            for qi, w in enumerate(work):
                rz_row = self._row(role=1, layer=l, wire_key=qi, side=side)
                ry_row = self._row(role=2, layer=l, wire_key=qi, side=side)
                ang_z = self.bandwidth * self.Az[l] * float(np.dot(rz_row, x))
                ang_y = self.bandwidth * self.Ay[l] * float(np.dot(ry_row, x))
                qml.RZ(phi=ang_z, wires=w)
                qml.RY(phi=ang_y, wires=w)

    def _permute_work_circulant(self, work: List[int], shift: int) -> None:
        # implement a cyclic rotation by 'shift' using SWAP network
        W = len(work)
        if W <= 1:
            return
        s = shift % W
        if s == 0:
            return
        # rotate right by s: perform adjacent swaps s times
        for _ in range(s):
            last = work[-1]
            for i in reversed(range(1, W)):
                qml.SWAP(wires=[work[i], work[i - 1]])
            # logical list rotated to match physical permutation for subsequent steps
            work[:] = [last] + work[:-1]

    def _mixer_echo(self, x: np.ndarray, anc: List[int], work: List[int]) -> None:
        if len(anc) == 0 or len(work) == 0:
            return
        # prepare head superposition
        for a in anc:
            qml.Hadamard(wires=a)

        # positive ancilla‑work couplings
        aw = self._aw_edges(anc=anc, work=work)
        if len(aw) > 0:
            for ei, (a, w) in enumerate(aw):
                row = self._row(role=4, layer=0, wire_key=ei, side=0)
                ang = self.bandwidth * self.B_aw * float(np.dot(row, x))
                qml.IsingZZ(phi=ang, wires=[a, w])

        # ancilla ring pooling (weak)
        if self.pooling and len(anc) > 1:
            for i, a in enumerate(anc):
                b = anc[(i + 1) % len(anc)]
                row = self._row(role=5, layer=0, wire_key=i, side=0)
                ang = self.bandwidth * self.B_aa * float(np.dot(row, x))
                qml.IsingZZ(phi=ang, wires=[a, b])

        # circulant permutation S_aw on work
        self._permute_work_circulant(work=work, shift=self._perm_shift)

        # negative ancilla‑work couplings (echo)
        if len(aw) > 0:
            for ei, (a, w) in enumerate(aw):
                # reuse same magnitude but opposite sign
                row = self._row(role=4, layer=0, wire_key=ei, side=1)
                ang = -self.bandwidth * self.B_aw * float(np.dot(row, x))
                qml.IsingZZ(phi=ang, wires=[a, w])

        # close head superposition
        for a in anc:
            qml.Hadamard(wires=a)

        # restore original work ordering for post‑encoder
        self._permute_work_circulant(work=work, shift=(len(work) - self._perm_shift))

    # ----------------------- main circuit -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input to 80 dims deterministically
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self._dim_x:
            if x.shape[0] < self._dim_x:
                reps = int(np.ceil(self._dim_x / max(1, x.shape[0])))
                x = np.tile(x, reps)[: self._dim_x]
            else:
                x = x[: self._dim_x]

        anc, work = self._split_wires()

        # pre‑encoder U_pre(x)
        self._encoder_side(x=x, work=work, side=0)

        # head‑conditioned mixer M(x) with ancilla–work echo and ring pooling
        self._mixer_echo(x=x, anc=anc, work=work)

        # post‑encoder U_post(x)
        self._encoder_side(x=x, work=work, side=1)
