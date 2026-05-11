import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple
from math import ceil, pi


class TriAxisEPEv15QuantEqBandStrict(BaseFeatureMap):
    """TriAxis‑EPE v15‑QuantEq‑BandStrict (Operational+Surrogate Enhancements).

    Deterministic, linear feature map with:
    - Tri-axial single-qubit rotations (RZ, RX, RY) from orthonormal projections.
    - Echoed palindromic ZZ entanglers with a ring-based matching per layer.
    - Depth cap via orthonormal tiling when 80/Q would exceed a configured maximum.

    All scalings are fixed (non-trainable). Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): repetition count of the encoded block. Defaults to 1.
        max_layers (int, optional): T_max cap for sublayers from coverage/tiling. Defaults to 40.
        singles_cap (float, optional): hard cap (radians) for single-qubit angles. Defaults to pi/2.
        zz_cap (float, optional): hard cap (radians) for ZZ angles. Defaults to pi/6.
        singles_gain (float, optional): global scale for singles. Defaults to 0.32.
        zz_gain (float, optional): global scale for ZZ. Defaults to 0.08.
        axis_strengths (Tuple[float, float, float], optional): per-axis gains (RX, RY, RZ). Defaults to (1.0, 1.0, 0.8).
        alpha_echo (float, optional): echo scaling factor for the second ZZ half. Defaults to 1.0.

    Notes:
        - Input x must be shape (80,) with values in [0,1].
        - Basis matrices are deterministic (seeded QR) and frozen.
        - When 80/n_qubits <= max_layers, the mapping uses index-consumption with
          deterministic permutations; otherwise, orthonormal tiling is used.
    """

    # Floors/constants (kept fixed for robustness and determinism)
    P99_FLOOR: float = 1e-6
    KAPPA_MAX: float = 10.0  # placeholder for diagnostics (not enforced in-circuit)

    # Deterministic seeds for orthonormal bases (frozen)
    _SEED_X: int = 1337
    _SEED_Y: int = 2027
    _SEED_Z: int = 3001

    def __init__(
        self,
        n_qubits: int,
        depth: int = 1,
        max_layers: int = 40,
        singles_cap: float = pi / 2,
        zz_cap: float = pi / 6,
        singles_gain: float = 0.32,
        zz_gain: float = 0.08,
        axis_strengths: Tuple[float, float, float] = (1.0, 1.0, 0.8),
        alpha_echo: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(max(1, depth))
        self.max_layers: int = int(max(1, max_layers))
        self.singles_cap: float = float(singles_cap)
        self.zz_cap: float = float(zz_cap)
        self.singles_gain: float = float(singles_gain)
        self.zz_gain: float = float(zz_gain)
        self.axis_strengths: Tuple[float, float, float] = axis_strengths
        self.alpha_echo: float = float(alpha_echo)

        # Precompute deterministic orthonormal bases for each axis (80x80)
        self._B: Dict[str, np.ndarray] = {
            "X": self._orthonormal_from_seed(self._SEED_X),
            "Y": self._orthonormal_from_seed(self._SEED_Y),
            "Z": self._orthonormal_from_seed(self._SEED_Z),
        }

        # Deterministic permutation ensemble (we choose one fixed representative per axis)
        base = np.arange(80, dtype=int)
        perm_id = base.copy()
        perm_rev = base[::-1].copy()
        perm_eo = np.concatenate([base[::2], base[1::2]])
        self._perm: Dict[str, np.ndarray] = {
            "X": perm_id,
            "Y": perm_eo,
            "Z": perm_rev,
        }

    # ------------- helpers -------------
    def _orthonormal_from_seed(self, seed: int) -> np.ndarray:
        """Deterministically construct an 80x80 orthonormal matrix via seeded QR.
        Columns form an orthonormal basis. Signs are adjusted for stable orientation.
        """
        rng = np.random.default_rng(seed)
        A = rng.standard_normal((80, 80))
        Q, R = np.linalg.qr(A)
        d = np.sign(np.diag(R))
        d[d == 0.0] = 1.0
        Q = Q * d  # column sign normalization
        return Q.astype(float, copy=False)

    def _ring_matching(self, n: int, offset: int) -> List[Tuple[int, int]]:
        """Perfect or near-perfect matching on a ring using given offset (Cayley generator)."""
        used = [False] * n
        pairs: List[Tuple[int, int]] = []
        for q in range(n):
            if used[q]:
                continue
            r = (q + offset) % n
            if r == q or used[r]:
                continue
            used[q] = True
            used[r] = True
            pairs.append((q, r))
        return pairs

    def _cap(self, v: float, bound: float) -> float:
        if v > bound:
            return bound
        if v < -bound:
            return -bound
        return v

    # ------------- main feature map -------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        assert x.ndim == 1 and x.shape[0] == 80, "Input x must have shape (80,)"
        n = self.n_qubits
        Q = max(1, min(n, 80))  # qubits effectively used by the mapping logic

        # Required sublayers under coverage-before-reuse
        T_req = int(ceil(80 / Q))
        use_tiling = T_req > self.max_layers
        if use_tiling:
            T_layers = self.max_layers
        else:
            T_layers = T_req

        # Precompute orthonormal projections for index-consumption case
        proj_X = self._B["X"] @ x  # shape (80,)
        proj_Y = self._B["Y"] @ x
        proj_Z = self._B["Z"] @ x

        # Per-axis permutations (deterministic)
        piX = self._perm["X"]
        piY = self._perm["Y"]
        piZ = self._perm["Z"]

        # Gains
        gx, gy, gz = self.axis_strengths
        sg = self.singles_gain
        zg = self.zz_gain

        # Repeat the whole encoded block 'depth' times (outer repetitions)
        for rep in range(self.depth):
            # Build each sublayer
            for t in range(T_layers):
                # Single-qubit rotations
                if not use_tiling:
                    # Index-consumption mapping across axes (coverage-before-reuse)
                    for q in range(n):
                        # Indices roll over 80 deterministically
                        ix = int(piX[(t * Q + (q % Q)) % 80])
                        iy = int(piY[(t * Q + (q % Q)) % 80])
                        iz = int(piZ[(t * Q + (q % Q)) % 80])

                        thx = float(sg * gx * proj_X[ix])
                        thy = float(sg * gy * proj_Y[iy])
                        thz = float(sg * gz * proj_Z[iz])

                        thx = self._cap(thx, self.singles_cap)
                        thy = self._cap(thy, self.singles_cap)
                        thz = self._cap(thz, self.singles_cap)

                        qml.RZ(phi=thz, wires=q)
                        qml.RX(phi=thx, wires=q)
                        qml.RY(phi=thy, wires=q)
                else:
                    # Orthonormal tiling: each tile uses Q columns from the X/Y/Z bases
                    for q in range(n):
                        col_idx = (t * Q + (q % Q)) % 80
                        # Per-axis tile projections are column-wise inner products
                        vx = float(np.dot(self._B["X"][:, col_idx], x))
                        vy = float(np.dot(self._B["Y"][:, col_idx], x))
                        vz = float(np.dot(self._B["Z"][:, col_idx], x))

                        thx = float(sg * gx * vx)
                        thy = float(sg * gy * vy)
                        thz = float(sg * gz * vz)

                        thx = self._cap(thx, self.singles_cap)
                        thy = self._cap(thy, self.singles_cap)
                        thz = self._cap(thz, self.singles_cap)

                        qml.RZ(phi=thz, wires=q)
                        qml.RX(phi=thx, wires=q)
                        qml.RY(phi=thy, wires=q)

                # Entangling: echoed palindromic ZZ with ring matchings
                # Choose a small offset that cycles layers to diversify pairs
                offset = 1 + (t % max(1, (n - 1)))
                pairs = self._ring_matching(n=n, offset=offset)

                for (i, j) in pairs:
                    # Band-strict linear ZZ angle from mixed axes to reduce aliasing
                    # Left endpoint uses Z-basis projection, right uses X-basis projection
                    if not use_tiling:
                        iz = int(piZ[(t * Q + (i % Q)) % 80])
                        jx = int(piX[(t * Q + (j % Q)) % 80])
                        li = float(proj_Z[iz])
                        rj = float(proj_X[jx])
                    else:
                        ci = (t * Q + (i % Q)) % 80
                        cj = (t * Q + (j % Q)) % 80
                        li = float(np.dot(self._B["Z"][:, ci], x))
                        rj = float(np.dot(self._B["X"][:, cj], x))

                    sigma = 1.0 if ((i + j + t + rep) % 2 == 0) else -1.0
                    theta = float(zg * (li + sigma * rj))
                    theta = self._cap(theta, self.zz_cap)

                    # Echoed palindromic sequence
                    # First half
                    qml.IsingZZ(phi=theta / 2.0, wires=(i, j))
                    qml.PauliX(wires=i)
                    qml.PauliX(wires=j)
                    # Second half with echo scaling (sign chosen to maintain palindromic structure)
                    qml.IsingZZ(phi=self.alpha_echo * theta / 2.0, wires=(i, j))
                    qml.PauliX(wires=i)
                    qml.PauliX(wires=j)
