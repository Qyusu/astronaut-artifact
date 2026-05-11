import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class DESTEPRotationInvariantFeatureMap(BaseFeatureMap):
    """DE‑STEP‑GLIDE (Refined v2): Rotation‑Invariant Scheduling with Circulant Uploads and CZ Shells.

    Rotation-invariant layers use circulant contrast rows and uniform hop‑distance CZ shells
    around a ring. All angles are linear in x and non-trainable. Works for any n_qubits.

    Defaults target strong accuracy on a 10‑qubit noiseless simulator while remaining conservative
    in two‑qubit cost.
    """

    # Fixed channel scales (kept internal to keep __init__ minimal)
    _THETA_Y: float = 0.8 * np.pi
    _THETA_Z: float = 0.7 * np.pi
    _THETA_E: float = 0.6 * np.pi

    # Layer multiplier m_l = min(1.8, 1 + 0.2*l)
    _LAYER_SLOPE: float = 0.20
    _LAYER_CAP: float = 1.80

    # Upload strides for multi-scale rows
    _STRIDES: Tuple[int, int, int] = (1, 2, 4)

    # Coprime progression coefficients for index schedule (chosen small, pairwise distinct)
    _PHI_MAP = {1: 13, 2: 19, 4: 23}

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 8,
        shell_hops: Optional[Tuple[int, int]] = None,
        enable_glide: bool = False,
        glide_alpha: int = 3,
    ) -> None:
        """Initialize the DE‑STEP‑GLIDE feature map.

        Args:
            n_qubits (int): number of qubits (>=1).
            n_layers (int, optional): number of rotation‑invariant layers. Default: 8.
            shell_hops (Optional[Tuple[int,int]], optional): two hop distances (h1,h2) for
                rotation‑symmetric CZ shells used in the echo. If None, set based on n_qubits:
                for n_qubits<=10 use (1,3); else use (1,2). Default: None.
            enable_glide (bool, optional): if True, apply a cyclic wire rotation by r_l = (alpha*l) mod n
                before each layer via qml.Permute. Since layers are rotation‑invariant, this
                does not change the logical unitary. Default: False.
            glide_alpha (int, optional): rotation step coefficient alpha used when enable_glide=True.
                Default: 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        if shell_hops is None:
            shell_hops = (1, 3) if n_qubits <= 10 else (1, 2)
        # sanitize hops
        h1, h2 = shell_hops
        self.shell_hops: Tuple[int, int] = (max(1, h1 % max(2, n_qubits)), max(1, h2 % max(2, n_qubits)))
        self.enable_glide: bool = bool(enable_glide)
        self.glide_alpha: int = int(max(1, glide_alpha))

    # ------------------------
    # Helpers
    # ------------------------
    @staticmethod
    def _l1_normalize(v: np.ndarray) -> np.ndarray:
        s = float(np.sum(np.abs(v)))
        if s < 1e-12:
            return np.ones_like(v) / float(len(v))
        return v / s

    @staticmethod
    def _mod(i: int, d: int) -> int:
        return int(i % d)

    def _circulant_row(self, center: int, stride: int, d: int) -> np.ndarray:
        """Three-tap smoothed delta at indices (center±stride, center). L1-normalized."""
        v = np.zeros(d, dtype=float)
        v[self._mod(center - stride, d)] = 0.25
        v[self._mod(center, d)] = 0.50
        v[self._mod(center + stride, d)] = 0.25
        return self._l1_normalize(v)

    def _schedule_row(self, l: int, q: int, stride: int, tau: int, d: int, psi: int) -> np.ndarray:
        phi = self._PHI_MAP.get(stride, 13)
        kappa = (7 * l + 11 * q + 5 * tau) % d
        idx = (phi * l + psi * q + kappa) % d
        return self._circulant_row(center=idx, stride=stride, d=d)

    def _cz_shell(self, hop: int) -> None:
        """Apply CZ between all pairs (i, i+hop mod n) once (unordered unique pairs)."""
        if self.n_qubits < 2:
            return
        hop = int(hop % self.n_qubits)
        if hop == 0:
            return
        seen = set()
        for i in range(self.n_qubits):
            j = (i + hop) % self.n_qubits
            a, b = (i, j) if i < j else (j, i)
            if a == b:
                continue
            if (a, b) in seen:
                continue
            seen.add((a, b))
            qml.CZ(wires=[a, b])

    def _rotate_wires(self, r: int) -> None:
        """Cyclic rotation by r positions using qml.Permute (optional, for diagnostics)."""
        if self.n_qubits <= 1:
            return
        r = int(r % self.n_qubits)
        if r == 0:
            return
        wires = list(range(self.n_qubits))
        perm = [(i + r) % self.n_qubits for i in range(self.n_qubits)]
        qml.Permute(permutation=perm, wires=wires)

    # ------------------------
    # Main circuit
    # ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d: int = int(x.shape[0])
        psi: int = int(np.ceil(d / max(1, self.n_qubits)))

        h1, h2 = self.shell_hops

        for l in range(self.n_layers):
            # Optional glide rotation (invariant layers -> no effect on logical unitary)
            if self.enable_glide:
                r_l = (self.glide_alpha * (l + 1)) % max(1, self.n_qubits)
                self._rotate_wires(r=r_l)

            m_l = min(1.0 + self._LAYER_SLOPE * l, self._LAYER_CAP)

            # 1) Amplitude-like upload via RY using stride s=1
            for q in range(self.n_qubits):
                u_y = self._schedule_row(l=l, q=q, stride=self._STRIDES[0], tau=0, d=d, psi=psi)
                ang = m_l * self._THETA_Y * float(np.dot(u_y, x))
                qml.RY(phi=ang, wires=q)

            # 2) Z-phase pass (s=2)
            for q in range(self.n_qubits):
                u_z1 = self._schedule_row(l=l, q=q, stride=self._STRIDES[1], tau=1, d=d, psi=psi)
                qml.RZ(phi=m_l * self._THETA_Z * float(np.dot(u_z1, x)), wires=q)

            # 3) Rotation‑symmetric entangler shell E1 at hop h1
            self._cz_shell(hop=h1)

            # 4) Echo part A: RX with larger stride (s=4)
            for q in range(self.n_qubits):
                u_e1 = self._schedule_row(l=l, q=q, stride=self._STRIDES[2], tau=2, d=d, psi=psi)
                qml.RX(phi=m_l * self._THETA_E * float(np.dot(u_e1, x)), wires=q)

            # 5) Rotation‑symmetric entangler shell E2 at hop h2
            self._cz_shell(hop=h2)

            # 6) Echo part B: RY with stride (s=2) for contrast
            for q in range(self.n_qubits):
                u_e2 = self._schedule_row(l=l, q=q, stride=self._STRIDES[1], tau=3, d=d, psi=psi)
                qml.RY(phi=m_l * self._THETA_E * float(np.dot(u_e2, x)), wires=q)

            # 7) Final Z polish (s=1)
            for q in range(self.n_qubits):
                u_z2 = self._schedule_row(l=l, q=q, stride=self._STRIDES[0], tau=4, d=d, psi=psi)
                qml.RZ(phi=0.7 * m_l * self._THETA_Z * float(np.dot(u_z2, x)), wires=q)
