import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, pi
from typing import List, Tuple


class TriAxisEPEv15CalPyrEchoOnly(BaseFeatureMap):
    """TriAxis‑EPE v15‑CalPyr‑EchoOnly (RobustCal & HW‑Aware) feature map.

    Core map: tri-axial single-qubit rotations from fixed orthonormal (DCT) bases
    at block scales s in {16, 8}, coverage-before-reuse, and echoed palindromic
    ZZ entanglers with Cayley ring pairing. Linear encodings; caps act as safety.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of encoding repetitions (T). Defaults to 3.
        singles_cap (float, optional): max magnitude for single-qubit rotation angles (rad). Defaults to pi/2.
        zz_cap (float, optional): max magnitude for ZZ rotation angles (rad). Defaults to pi/8.
        singles_gain (float, optional): global scale on singles before capping. Defaults to 0.30.
        zz_gain (float, optional): global scale on ZZ before capping. Defaults to 0.06.
        axis_strengths (Tuple[float,float,float], optional): per-axis strength (RX, RY, RZ). Defaults to (1.0, 1.0, 1.0).

    Notes:
        - Input x is expected in [0,1]^80 after PCA. Implementation is qubit-count agnostic.
        - All encodings are linear in x; caps are conservative safety bounds.
        - Pairing follows Cayley generators on a ring; an echo-only palindromic pattern
          is used to enhance robustness.
    """

    # floors (used by calibration tooling; kept as constants here for reproducibility)
    P99_FLOOR: float = 1e-6
    SIGMA_FLOOR: float = 1e-6

    def __init__(
        self,
        n_qubits: int,
        depth: int = 3,
        singles_cap: float = pi / 2,
        zz_cap: float = pi / 8,
        singles_gain: float = 0.30,
        zz_gain: float = 0.06,
        axis_strengths: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.singles_cap: float = float(singles_cap)
        self.zz_cap: float = float(zz_cap)
        self.singles_gain: float = float(singles_gain)
        self.zz_gain: float = float(zz_gain)
        self.axis_strengths: Tuple[float, float, float] = axis_strengths
        # echo is always on for this variant
        self._use_echo: bool = True

    # --------------------- helper utilities ---------------------
    def _pad_to_block(self, x: np.ndarray, block: int) -> np.ndarray:
        """Zero-pad x to a multiple of block size (no effect if already divisible)."""
        L = x.shape[0]
        r = L % block
        if r == 0:
            return x
        pad = block - r
        if pad <= 0:
            return x
        return np.concatenate([x, np.zeros(pad, dtype=x.dtype)], axis=0)

    def _dct_vector(self, block: int, k: int) -> np.ndarray:
        """Orthonormal DCT-II basis vector of length `block` for frequency k >= 0."""
        j = np.arange(block, dtype=float)
        if k == 0:
            alpha = np.sqrt(1.0 / block)
        else:
            alpha = np.sqrt(2.0 / block)
        v = alpha * np.cos(np.pi * (j + 0.5) * (k / block))
        return v

    def _block_project_component(self, x: np.ndarray, block: int, k: int) -> np.ndarray:
        """Project x onto DCT component k, block-wise. Returns array of length num_blocks."""
        x_pad = self._pad_to_block(x, block)
        num_blocks = x_pad.shape[0] // block
        v = self._dct_vector(block, k)  # L2-orthonormal
        out = np.empty(num_blocks, dtype=float)
        for b in range(num_blocks):
            seg = x_pad[b * block : (b + 1) * block]
            out[b] = float(np.dot(v, seg))
        return out  # linear in x

    def _make_axis_pool(self, x: np.ndarray, k: int) -> np.ndarray:
        """Create a pool of projections for a given DCT component index k by concatenating
        block scales s=16 and s=8 to support coverage-before-reuse.
        """
        # s in {16, 8}
        p16 = self._block_project_component(x=x, block=16, k=k)
        p8 = self._block_project_component(x=x, block=8, k=k)
        return np.concatenate([p16, p8], axis=0)

    def _generator_offsets(self, n: int, T: int) -> List[int]:
        """Choose Cayley generators as small coprime offsets (deterministic)."""
        candidates = [k for k in range(1, n) if gcd(k, n) == 1]
        if not candidates:
            # fallback: use nearest non-zero offsets
            candidates = list(range(1, n))
        # Prefer small offsets first for shorter paths
        candidates.sort()
        # Repeat if fewer than T
        reps = (T + len(candidates) - 1) // len(candidates)
        seq = (candidates * reps)[:T]
        return seq

    def _matching_from_generator(self, n: int, g: int) -> List[Tuple[int, int]]:
        """Build a perfect (or near-perfect if n odd) matching using ring offset g."""
        used = [False] * n
        pairs: List[Tuple[int, int]] = []
        for q in range(n):
            if used[q]:
                continue
            r = (q + g) % n
            if r == q or used[r]:
                continue
            used[q] = True
            used[r] = True
            pairs.append((q, r))
        return pairs

    # --------------------- main feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        T = self.depth

        # Prepare axis-specific projection pools from fixed orthonormal bases (DCT components k=0,1,2)
        # RX uses k=1, RY uses k=2, RZ uses k=0
        pool_rx = self._make_axis_pool(x=x, k=1)
        pool_ry = self._make_axis_pool(x=x, k=2)
        pool_rz = self._make_axis_pool(x=x, k=0)
        # For ZZ we use a different mix to emulate B/B' pairing with signs
        pool_e0 = self._make_axis_pool(x=x, k=0)  # endpoint i
        pool_e1 = self._make_axis_pool(x=x, k=1)  # endpoint j

        # Strengths
        w_x, w_y, w_z = self.axis_strengths
        sg = self.singles_gain
        zg = self.zz_gain

        # Precompute generator offsets and per-layer matchings (Cayley pairing)
        offsets = self._generator_offsets(n=n, T=T)
        layer_pairs = [self._matching_from_generator(n=n, g=g) for g in offsets]

        # Coverage-before-reuse indexing
        def idx_axis(t: int, q: int, length: int) -> int:
            # linear index over layers and qubits
            return (t * n + q) % max(1, length)

        def idx_ent(t: int, q: int, length: int) -> int:
            return (t * n + q) % max(1, length)

        # Build layers
        for t in range(T):
            # Single-qubit tri-axial rotations (linear in x)
            for q in range(n):
                vx = pool_rx[idx_axis(t, q, len(pool_rx))]
                vy = pool_ry[idx_axis(t, q, len(pool_ry))]
                vz = pool_rz[idx_axis(t, q, len(pool_rz))]

                th_x = w_x * sg * vx
                th_y = w_y * sg * vy
                th_z = w_z * sg * vz

                # safety caps (kept conservative)
                if abs(th_x) > self.singles_cap:
                    th_x = np.sign(th_x) * self.singles_cap
                if abs(th_y) > self.singles_cap:
                    th_y = np.sign(th_y) * self.singles_cap
                if abs(th_z) > self.singles_cap:
                    th_z = np.sign(th_z) * self.singles_cap

                qml.RZ(phi=th_z, wires=q)
                qml.RX(phi=th_x, wires=q)
                qml.RY(phi=th_y, wires=q)

            # Echoed palindromic ZZ entanglers using Cayley ring matching
            pairs = layer_pairs[t]
            for (i, j) in pairs:
                vi = pool_e0[idx_ent(t, i, len(pool_e0))]
                vj = pool_e1[idx_ent(t, j, len(pool_e1))]
                sigma = 1.0 if ((i + j + t) % 2 == 0) else -1.0
                theta = zg * (vi + sigma * vj)
                if abs(theta) > self.zz_cap:
                    theta = np.sign(theta) * self.zz_cap

                if self._use_echo:
                    # echo-only palindromic pattern
                    qml.IsingZZ(phi=theta / 2.0, wires=(i, j))
                    qml.PauliX(wires=i)
                    qml.PauliX(wires=j)
                    qml.IsingZZ(phi=theta / 2.0, wires=(i, j))
                    qml.PauliX(wires=i)
                    qml.PauliX(wires=j)
                else:
                    qml.IsingZZ(phi=theta, wires=(i, j))
