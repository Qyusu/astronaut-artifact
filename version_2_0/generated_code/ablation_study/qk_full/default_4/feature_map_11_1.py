import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd


class IDAX2AxisLogical80(BaseFeatureMap):
    """IDAX-2Axis-Logical80 feature map.

    Implements a 2-axis logical feature map defined on 80 canonical slots with
    a deterministic linear compression to r = min(n_qubits, 80) logical slots for device execution.
    The map uses DCT/DST codebooks, Latin affine schedules, sign masks, and ZZ ring entanglers.

    Args:
        n_qubits (int): number of physical qubits available on the device
        n_layers (int, optional): number of reupload layers. Defaults to 8.
        scale_y (float, optional): scale for Y-axis rotations. Defaults to np.pi.
        scale_z (float, optional): scale for Z-axis rotations. Defaults to np.pi.
        ent_scale (float, optional): scale for ZZ entanglers. Defaults to 0.35 * np.pi.
        proj_method (str, optional): linear projector from 80 to r slots. Supported: 'dct'. Defaults to 'dct'.

    Notes:
        - Input x must have shape (80,) and values in [0, 1]. Internally centered to [-0.5, 0.5].
        - For n_qubits >= 80, the map uses the first 80 qubits; extra qubits remain idle.
        - No measurements are added; this method only prepares the feature-encoded state.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 8,
        scale_y: float = np.pi,
        scale_z: float = np.pi,
        ent_scale: float = 0.35 * np.pi,
        proj_method: str = "dct",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.scale_y: float = float(scale_y)
        self.scale_z: float = float(scale_z)
        self.ent_scale: float = float(ent_scale)
        self.proj_method: str = str(proj_method).lower()

        # logical sizes
        self._logical_dim: int = 80
        self._r: int = min(self.n_qubits, self._logical_dim)

        # Precompute canonical orthonormal codebooks
        self._DCT80: np.ndarray = self._orthonormal_dct(self._logical_dim)
        self._P_r: np.ndarray = self._build_projector(self._r, self._logical_dim, self.proj_method)

        # Reduced logical codebooks on r slots
        self._V_r: np.ndarray = self._orthonormal_dct(self._r)          # Y-axis codebook
        self._W_r: np.ndarray = self._orthonormal_dst(self._r)          # Z-axis codebook (coherent complement)

        # Masks per axis and layer (±1 patterns)
        self._masks_Y: np.ndarray = self._build_masks(self._r, self.n_layers, axis_seed=1)
        self._masks_Z: np.ndarray = self._build_masks(self._r, self.n_layers, axis_seed=7)

        # Latin affine schedules a*s + b mod r (coprime a to r)
        self._aY, self._bY = self._latin_schedule(self._r, self.n_layers, seed_a=3, seed_b=5)
        self._aZ, self._bZ = self._latin_schedule(self._r, self.n_layers, seed_a=11, seed_b=13)

    # ---------------------- helpers (deterministic, no randomness) ----------------------
    @staticmethod
    def _orthonormal_dct(n: int) -> np.ndarray:
        """Orthonormal DCT-II matrix of size n x n."""
        k = np.arange(n, dtype=float).reshape(-1, 1)
        t = (np.arange(n, dtype=float) + 0.5).reshape(1, -1)
        M = np.cos(np.pi / n * k @ t)
        M[0, :] *= np.sqrt(1.0 / n)
        if n > 1:
            M[1:, :] *= np.sqrt(2.0 / n)
        return M

    @staticmethod
    def _orthonormal_dst(n: int) -> np.ndarray:
        """Orthonormal DST-II matrix of size n x n (sine basis)."""
        k = (np.arange(1, n + 1, dtype=float)).reshape(-1, 1)
        t = (np.arange(1, n + 1, dtype=float)).reshape(1, -1)
        M = np.sin(np.pi / (n + 1.0) * (k @ t))
        M *= np.sqrt(2.0 / (n + 1.0))
        return M

    def _build_projector(self, r: int, N: int, method: str) -> np.ndarray:
        """Build deterministic linear projector P_r in R^{r x N}."""
        if r == N:
            return np.eye(N)
        method = method.lower()
        if method == "dct":
            # take lowest-frequency DCT rows for energy preservation
            rows = np.arange(r)
            return self._DCT80[rows, :]
        # fallback: identity truncation to first r features (data-agnostic)
        P = np.zeros((r, N))
        for i in range(r):
            P[i, i] = 1.0
        return P

    @staticmethod
    def _build_masks(r: int, L: int, axis_seed: int = 1) -> np.ndarray:
        """Generate L length-r ±1 masks using phase-shifted cos-sign patterns."""
        if r <= 0 or L <= 0:
            return np.ones((max(L, 1), max(r, 1)))
        s = np.arange(r, dtype=float)
        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31]
        masks = np.empty((L, r), dtype=float)
        for ell in range(L):
            f = primes[(ell + axis_seed) % len(primes)] % r
            f = f if f != 0 else 1
            phase = 2.0 * np.pi * ((ell + 1 + axis_seed) / (2.0 * L + 1.0))
            seq = np.cos(2.0 * np.pi * f * s / max(r, 1) + phase)
            m = np.where(seq >= 0.0, 1.0, -1.0)
            masks[ell, :] = m
        return masks

    @staticmethod
    def _coprime_ge(seed: int, r: int) -> int:
        if r <= 1:
            return 1
        a = max(1, seed % r)
        # ensure odd start when r even to speed-up search
        if r % 2 == 0 and a % 2 == 0:
            a += 1
        tried = 0
        while gcd(a, r) != 1 and tried < 2 * r:
            a = (a + 1) % r
            a = r - 1 if a == 0 else a
            tried += 1
        return a if gcd(a, r) == 1 else 1

    def _latin_schedule(self, r: int, L: int, seed_a: int, seed_b: int):
        a = np.zeros(L, dtype=int)
        b = np.zeros(L, dtype=int)
        for ell in range(L):
            a[ell] = self._coprime_ge(seed_a + 2 * ell + 1, r)
            b[ell] = (seed_b * (ell + 1) + ell * ell + 1) % max(r, 1)
        return a, b

    # ---------------------- feature map circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # center input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._logical_dim:
            # robust fallback: pad/trim deterministically to 80
            if x.size < self._logical_dim:
                pad = np.full(self._logical_dim - x.size, 0.5, dtype=float)
                x = np.concatenate([x, pad])
            else:
                x = x[: self._logical_dim]
        x_c = x - 0.5

        # linear compression to r slots
        r = self._r
        if r <= 0:
            return
        x_r = self._P_r @ x_c  # shape (r,)

        wires = list(range(r))

        # L reupload layers with two-axis encodings and masked-coherence ZZ ring
        for ell in range(self.n_layers):
            # axis-wise masked inputs
            y_mask = self._masks_Y[ell] * x_r
            z_mask = self._masks_Z[ell] * x_r

            aY = self._aY[ell]
            bY = self._bY[ell]
            aZ = self._aZ[ell]
            bZ = self._bZ[ell]

            # single-qubit Y and Z rotations using Latin-indexed rows
            for s in range(r):
                idxY = (aY * s + bY) % r
                idxZ = (aZ * s + bZ) % r

                theta_y = float(self.scale_y * np.dot(self._V_r[idxY], y_mask))
                theta_z = float(self.scale_z * np.dot(self._W_r[idxZ], z_mask))

                qml.RY(phi=theta_y, wires=wires[s])
                qml.RZ(phi=theta_z, wires=wires[s])

            # masked-coherence ZZ ring entanglers
            if r >= 2:
                for s in range(r):
                    t = (s + 1) % r
                    # cross-axis mixed product encourages masked coherence
                    zz_angle = float(self.ent_scale * (y_mask[s] * z_mask[t]))
                    qml.PauliRot(theta=zz_angle, pauli_word="ZZ", wires=[wires[s], wires[t]])
