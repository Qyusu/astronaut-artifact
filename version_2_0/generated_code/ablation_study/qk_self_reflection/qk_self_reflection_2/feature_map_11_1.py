import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class HCAWEchoLatinLCGFeatureMap(BaseFeatureMap):
    """HC‑AWEcho‑Latin‑LCG feature map.

    Head‑conditioned ancilla–work echo with Latin X‑tap coverage and low‑coherence
    LCG row banks. All runtime angles are linear projections of x.
    The map is device‑independent and scales with any number of qubits.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): encoder depth per side (pre/post mixer). Defaults to 2.
        ancillas (int, optional): number of ancilla selector qubits. Defaults to 2.
        distances (Optional[List[int]], optional): encoder ZZ ring distances. Defaults to (1, 3).
        fanin_single (int, optional): fan‑in for single‑qubit rows. Defaults to 9.
        fanin_coupling (int, optional): fan‑in for coupling rows. Defaults to 7.
        latin_stride (int, optional): stride for Latin X‑tap coverage. Defaults to 2.
        product_state (bool, optional): disable work‑work entanglers if True. Defaults to False.
        pooling (bool, optional): enable ancilla ring pooling. Defaults to True.
        seed (int, optional): deterministic seed for LCG row generation. Defaults to 13.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        ancillas: int = 2,
        distances: Optional[List[int]] = None,
        fanin_single: int = 9,
        fanin_coupling: int = 7,
        latin_stride: int = 2,
        product_state: bool = False,
        pooling: bool = True,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.ancillas: int = max(0, int(ancillas))
        self.distances: List[int] = list(distances) if distances is not None else [1, 3]
        self.fanin_single: int = max(1, int(fanin_single))
        self.fanin_coupling: int = max(1, int(fanin_coupling))
        self.latin_stride: int = max(1, int(latin_stride))
        self.product_state: bool = bool(product_state)
        self.pooling: bool = bool(pooling)
        self.seed: int = int(seed)

        # scales (chosen to target mid‑range ED and strong alignment on 10‑qubit simulator)
        self.alpha_x: List[float] = [1.10 * np.pi] * self.depth
        self.alpha_z: List[float] = [0.85 * np.pi] * self.depth
        self.alpha_y: List[float] = [1.10 * np.pi] * self.depth
        self.alpha_zz_enc: List[float] = [0.35 * np.pi] * self.depth
        self.alpha_aw: float = 0.60 * np.pi
        self.alpha_aa: float = 0.25 * np.pi

        # LCG constants (fixed, co‑prime to modulus)
        self._lcg_m: int = 2**61 - 1  # large Mersenne prime
        self._lcg_a: int = 6364136223846793005 % self._lcg_m
        self._lcg_c: int = 1442695040888963407 % self._lcg_m

        # latin offsets for pre/post X‑tap
        self._latin_offsets: Tuple[int, int] = (0, 1)

    # ----------------------- helper methods -----------------------
    def _prepare_wires(self) -> Tuple[List[int], List[int]]:
        # reserve ancillas but ensure at least one work qubit
        if self.n_qubits <= 1:
            return [], [0]
        anc = min(max(0, self.ancillas), self.n_qubits - 1)
        ancilla_wires = list(range(anc))
        work_wires = list(range(anc, self.n_qubits))
        return ancilla_wires, work_wires

    def _lcg_next(self, state: int) -> int:
        return (self._lcg_a * state + self._lcg_c) % self._lcg_m

    def _gen_row(self, fanin: int, state: int, dim: int = 80) -> Tuple[np.ndarray, int]:
        # sparse +/-1 row with exactly fanin nonzeros, normalized
        v = np.zeros(dim, dtype=float)
        used = set()
        st = state
        while len(used) < min(fanin, dim):
            st = self._lcg_next(st)
            j = int(st % dim)
            if j in used:
                continue
            used.add(j)
            sgn = -1.0 if ((st >> 3) & 1) else 1.0
            v[j] = sgn
        if len(used) > 0:
            v /= np.sqrt(float(len(used)))
        return v, st

    def _gen_rows(self, count: int, fanin: int, seed_offset: int, dim: int = 80) -> Tuple[np.ndarray, int]:
        rows = np.zeros((count, dim), dtype=float)
        st = (self.seed ^ (seed_offset * 0x9E3779B97F4A7C15)) % self._lcg_m
        for i in range(count):
            r, st = self._gen_row(fanin=fanin, state=st, dim=dim)
            rows[i] = r
        return rows, st

    def _work_edges(self, wlist: List[int], distances: List[int]) -> List[Tuple[int, int]]:
        n = len(wlist)
        if n <= 1:
            return []
        edges = []
        for d in distances:
            dd = int(d) % n
            if dd == 0:
                continue
            for i in range(n):
                j = (i + dd) % n
                if i < j:
                    edges.append((wlist[i], wlist[j]))
        return edges

    def _latin_subset(self, work_wires: List[int], offset: int) -> List[int]:
        if len(work_wires) == 0:
            return []
        return [w for idx, w in enumerate(work_wires) if (idx + offset) % self.latin_stride == 0]

    def _encoder_block(self, x: np.ndarray, work_wires: List[int], seed_bump: int) -> None:
        W = len(work_wires)
        if W == 0:
            return
        # single-qubit rows per layer
        for l in range(self.depth):
            rows_x, _ = self._gen_rows(count=W, fanin=self.fanin_single, seed_offset=101 * (seed_bump + 17 * (l + 1)))
            rows_z, _ = self._gen_rows(count=W, fanin=self.fanin_single, seed_offset=103 * (seed_bump + 19 * (l + 1)))
            rows_y, _ = self._gen_rows(count=W, fanin=self.fanin_single, seed_offset=107 * (seed_bump + 23 * (l + 1)))
            # RX, RZ
            for qi, w in enumerate(work_wires):
                ax = float(self.alpha_x[l]) * float(np.dot(rows_x[qi], x))
                az = float(self.alpha_z[l]) * float(np.dot(rows_z[qi], x))
                qml.RX(phi=ax, wires=w)
                qml.RZ(phi=az, wires=w)
            # optional in-encoder ZZ
            if not self.product_state:
                edges = self._work_edges(work_wires, self.distances)
                if len(edges) > 0:
                    rows_rzz, _ = self._gen_rows(count=len(edges), fanin=self.fanin_coupling, seed_offset=109 * (seed_bump + 29 * (l + 1)))
                    for ei, (u, v) in enumerate(edges):
                        ang = float(self.alpha_zz_enc[l]) * float(np.dot(rows_rzz[ei], x))
                        qml.IsingZZ(phi=ang, wires=[u, v])
            # RY
            for qi, w in enumerate(work_wires):
                ay = float(self.alpha_y[l]) * float(np.dot(rows_y[qi], x))
                qml.RY(phi=ay, wires=w)

    def _aw_edges(self, ancilla_wires: List[int], work_wires: List[int]) -> List[Tuple[int, int]]:
        if len(ancilla_wires) == 0 or len(work_wires) == 0:
            return []
        edges = []
        # connect ancilla a to a Latin subset of work wires shifted by a
        for ai, a in enumerate(ancilla_wires):
            for idx, w in enumerate(work_wires):
                if (idx + ai) % self.latin_stride == 0:
                    edges.append((a, w))
        return edges

    def _mixer_block(self, x: np.ndarray, ancilla_wires: List[int], work_wires: List[int], seed_bump: int) -> None:
        if len(ancilla_wires) == 0 or len(work_wires) == 0:
            return
        # prepare head superposition
        for a in ancilla_wires:
            qml.Hadamard(wires=a)

        # Latin X-tap pre
        pre_subset = self._latin_subset(work_wires, self._latin_offsets[0])
        for w in pre_subset:
            qml.Hadamard(wires=w)

        # ancilla-work couplings (positive branch)
        aw_edges = self._aw_edges(ancilla_wires, work_wires)
        if len(aw_edges) > 0:
            rows_aw, _ = self._gen_rows(count=len(aw_edges), fanin=self.fanin_coupling, seed_offset=233 * (seed_bump + 1))
            angles = [float(self.alpha_aw) * float(np.dot(rows_aw[i], x)) for i in range(len(aw_edges))]
            for (a, w), ang in zip(aw_edges, angles):
                qml.IsingZZ(phi=ang, wires=[a, w])

        # optional ancilla pooling (ring ZZ)
        if self.pooling and not self.product_state and len(ancilla_wires) > 1:
            rows_aa, _ = self._gen_rows(count=len(ancilla_wires), fanin=self.fanin_coupling, seed_offset=239 * (seed_bump + 3))
            for i, a in enumerate(ancilla_wires):
                b = ancilla_wires[(i + 1) % len(ancilla_wires)]
                ang = float(self.alpha_aa) * float(np.dot(rows_aa[i], x))
                qml.IsingZZ(phi=ang, wires=[a, b])

        # echo via X on ancillas and negative branch
        for a in ancilla_wires:
            qml.PauliX(wires=a)
        if len(aw_edges) > 0:
            for (a, w), ang in zip(aw_edges, angles):
                qml.IsingZZ(phi=-ang, wires=[a, w])
        for a in ancilla_wires:
            qml.PauliX(wires=a)

        # Latin X-tap post
        post_subset = self._latin_subset(work_wires, self._latin_offsets[1])
        for w in post_subset:
            qml.Hadamard(wires=w)

        # close head superposition
        for a in ancilla_wires:
            qml.Hadamard(wires=a)

    # ----------------------- main circuit -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != 80:
            # deterministic linear adjustment to 80 dims if needed
            if x.shape[0] < 80:
                reps = int(np.ceil(80 / x.shape[0]))
                x = np.tile(x, reps)[:80]
            else:
                x = x[:80]

        ancilla_wires, work_wires = self._prepare_wires()

        # C–U(x)
        self._encoder_block(x=x, work_wires=work_wires, seed_bump=1)

        # C–M(x)
        self._mixer_block(x=x, ancilla_wires=ancilla_wires, work_wires=work_wires, seed_bump=5)

        # C–U(x)
        self._encoder_block(x=x, work_wires=work_wires, seed_bump=7)
