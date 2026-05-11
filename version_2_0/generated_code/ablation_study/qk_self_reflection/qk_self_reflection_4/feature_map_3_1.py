import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class CWHIPDCS2AFeatureMap(BaseFeatureMap):
    """C-WHIP-DCS-2A feature map.

    Pre-RX + Mixed Orthonormal Bases (DCT-II for Z, DST-II for Y) with deterministic
    chirp sign diagonals and ring entanglers (ZZ or XY), Q-independent definition
    packaged at runtime onto Q wires.

    Args:
        n_qubits (int): number of qubits (works for any Q >= 1)
        scale (float, optional): base encoding strength c (theta scales are 2π*c). Defaults to 0.10.
        entangler (str, optional): 'xy', 'zz', or 'mixed' (alternate per layer). Defaults to 'xy'.
        add_skip (bool, optional): whether to add skip links at distance floor(Q/2). Defaults to True.
        ring_angle (float, optional): primary ring entangler angle (θ). Defaults to np.pi/4.
        skip_angle (float, optional): skip-link entangler angle (θ_skip). Defaults to np.pi/8.
    """

    def __init__(
        self,
        n_qubits: int,
        scale: float = 0.10,
        entangler: str = "xy",
        add_skip: bool = True,
        ring_angle: float = np.pi / 4,
        skip_angle: float = np.pi / 8,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.N: int = 80  # fixed PCA dimension

        # encoding scales
        self.c_z: float = float(scale)
        self.c_y: float = float(scale) / np.sqrt(2.0)

        # entangler configuration
        self.entangler: str = str(entangler).lower()
        if self.entangler not in {"xy", "zz", "mixed"}:
            self.entangler = "xy"
        self.add_skip: bool = bool(add_skip)
        self.ring_angle: float = float(ring_angle)
        self.skip_angle: float = float(skip_angle)

        # deterministic schedule constants (kept fixed, not exposed as tunables)
        self._s_y_offset: int = 37
        self._b_len: int = 10
        self._T_blocks: List[int] = [40, 20, 16, 10, 8, 5, 4, 2]

        # precompute orthonormal bases and abstract projection rows p_{a,pos}
        self._Pz, self._Py = self._precompute_projections(self.N)

    # ------------------------------- helpers ---------------------------------
    def _dct2_orthonormal(self, N: int) -> np.ndarray:
        """Orthonormal DCT-II matrix (N x N). Rows indexed k=0..N-1, cols n=0..N-1."""
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        C = np.cos(np.pi / N * (n + 0.5) * k)
        C *= np.sqrt(2.0 / N)
        C[0, :] *= 1.0 / np.sqrt(2.0)  # k=0 row scaling
        return C

    def _dst2_orthonormal(self, N: int) -> np.ndarray:
        """Orthonormal DST-II matrix (N x N). Rows indexed k=0..N-1, cols n=0..N-1."""
        n = np.arange(N, dtype=float)
        k = (np.arange(N, dtype=float) + 1.0)[:, None]  # k+1 in formula
        S = np.sin(np.pi / N * (n + 0.5) * k)
        S *= np.sqrt(2.0 / N)
        return S

    def _chirp_vector(self, pos: int, N: int) -> np.ndarray:
        """Deterministic balanced ±1 sign vector of length N using block pattern and circular shift.

        Pattern parameters step with position via block index and shift schedule.
        Ensures exact 50/50 balance by a small deterministic adjustment if needed.
        """
        b_index = pos // self._b_len
        t = self._T_blocks[b_index % len(self._T_blocks)]
        sigma = (b_index * 29) % N
        period = 2 * t

        s = np.empty(N, dtype=float)
        for j in range(N):
            idx = (j + sigma) % period
            s[j] = 1.0 if idx < t else -1.0

        # enforce exact balance (sum should be 0); if not, flip the earliest needed entries
        ssum = int(np.sum(s))  # multiples of 2
        if ssum != 0:
            need = abs(ssum) // 2
            target = 1.0 if ssum > 0 else -1.0
            flipped = 0
            for j in range(N):
                if s[j] == target:
                    s[j] = -s[j]
                    flipped += 1
                    if flipped == need:
                        break
        return s

    def _precompute_projections(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        """Precompute p_{z,pos} and p_{y,pos} rows (80 x 80 each)."""
        Bz = self._dct2_orthonormal(N)
        By = self._dst2_orthonormal(N)
        Pz = np.empty((N, N), dtype=float)
        Py = np.empty((N, N), dtype=float)

        for pos in range(N):
            s = self._chirp_vector(pos=pos, N=N)
            r_z = pos
            r_y = (pos + self._s_y_offset) % N
            # apply chirp on columns: row-wise elementwise multiply by s
            Pz[pos, :] = Bz[r_z, :] * s
            Py[pos, :] = By[r_y, :] * s
        return Pz, Py

    # ----------------------------- main circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # sanitize input
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.shape[0] == self.N, "Input feature dimension must be 80."

        # centered features
        x_tilde = x - 0.5

        # linear angles from abstract projections (two axes)
        theta_z_all = 2.0 * np.pi * self.c_z * (self._Pz @ x_tilde)
        theta_y_all = 2.0 * np.pi * self.c_y * (self._Py @ x_tilde)

        Q = self.n_qubits
        Npos = self.N
        L = int(np.ceil(Npos / Q)) if Q > 0 else 0

        for layer in range(L):
            # local gates: RX(pi/2) then RZ(theta_z) then RY(theta_y)
            for q in range(Q):
                qml.RX(phi=np.pi / 2.0, wires=q)
            for q in range(Q):
                pos = layer * Q + q
                if pos < Npos:
                    phi_z = float(theta_z_all[pos])
                    phi_y = float(theta_y_all[pos])
                else:
                    phi_z = 0.0
                    phi_y = 0.0
                qml.RZ(phi=phi_z, wires=q)
                qml.RY(phi=phi_y, wires=q)

            # entanglers
            if Q > 1:
                # choose entangler type per layer
                ent_type = self.entangler
                if ent_type == "mixed":
                    ent_type = "xy" if (layer % 2 == 0) else "zz"

                # ring nearest-neighbor links
                if ent_type == "zz":
                    for q in range(Q):
                        qml.IsingZZ(phi=self.ring_angle, wires=[q, (q + 1) % Q])
                else:  # "xy"
                    for q in range(Q):
                        a, b = q, (q + 1) % Q
                        qml.IsingXX(phi=self.ring_angle, wires=[a, b])
                        qml.IsingYY(phi=self.ring_angle, wires=[a, b])

                # optional skip links at distance floor(Q/2)
                if self.add_skip and Q > 2:
                    shift = Q // 2
                    seen = set()
                    for q in range(Q):
                        a, b = q, (q + shift) % Q
                        if a == b:
                            continue
                        key = (a, b) if a < b else (b, a)
                        if key in seen:
                            continue
                        seen.add(key)
                        if ent_type == "zz":
                            qml.IsingZZ(phi=self.skip_angle, wires=[a, b])
                        else:
                            qml.IsingXX(phi=self.skip_angle, wires=[a, b])
                            qml.IsingYY(phi=self.skip_angle, wires=[a, b])
        # no measurements here; state is left for downstream usage
