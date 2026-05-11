import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple
import pennylane as qml


class IPR_EP_DMZZ_ICF(BaseFeatureMap):
    """IPR-EP-DMZZ-ICF feature map class.

    Implements phase-robust ZZ with fixed Rx conjugation and canonical bank mapping.

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int]): total number of data-encoding layers. If None, uses 2*ceil(B/n_qubits)
        theta_max (float): hard cap (radians) for any single rotation angle
        delta_mag (float): magnitude for per-qubit Rx conjugation angles around ZZ blocks
        zz_angle (float): fixed data-independent ZZ angle (zeta_e in formula)
        data_zz_scale (float): scale for data-dependent ZZ angles
        gamma_x (float): mixer RX angle used after RZ encodings
        gamma_y (float): mixer RY angle used after RY encodings
        seed (int): RNG seed for deterministic Gaussian bank A
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        theta_max: float = 1.2,
        delta_mag: float = 0.2,
        zz_angle: float = 0.35,
        data_zz_scale: float = 0.15,
        gamma_x: float = 0.6,
        gamma_y: float = 0.6,
        seed: int = 42,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.theta_max: float = float(theta_max)
        self.delta_mag: float = float(delta_mag)
        self.zz_angle: float = float(zz_angle)
        self.data_zz_scale: float = float(data_zz_scale)
        self.gamma_x: float = float(gamma_x)
        self.gamma_y: float = float(gamma_y)
        self.seed: int = int(seed)

        # constants for the canonical mapping
        self.B: int = 80  # bank size / PCA output dimension
        self.d_x: int = 80  # expected input dimension

        # determine number of layers, default per spec: 2 * ceil(B / n)
        L0 = int(np.ceil(self.B / float(max(1, n_qubits))))
        self.layers: int = int(2 * L0) if layers is None else int(layers)

        # build deterministic Gaussian bank A (rows L2-normalized)
        rng = np.random.RandomState(self.seed)
        A = rng.normal(loc=0.0, scale=1.0, size=(self.B, self.d_x))
        A /= (np.linalg.norm(A, ord=2, axis=1, keepdims=True) + 1e-12)
        self.A: np.ndarray = A

        # Two observable banks O_Z and O_Y derived deterministically from A
        self.O_Z: np.ndarray = self.A.copy()
        shift = 13 % self.B
        OY = np.roll(self.A, shift=shift, axis=0)
        signs = np.where(np.arange(self.B) % 2 == 0, 1.0, -1.0).astype(float)
        self.O_Y: np.ndarray = OY * signs[:, None]

        # deterministic per-qubit Rx conjugation angles delta_j in [-delta_mag, delta_mag]
        if self.n_qubits > 1:
            self.delta_vec: np.ndarray = np.linspace(-self.delta_mag, self.delta_mag, self.n_qubits)
        else:
            self.delta_vec: np.ndarray = np.array([self.delta_mag])

    # ---------------------------- helpers ----------------------------
    def _idx(self, layer: int, qubit: int) -> int:
        return int((layer * self.n_qubits + qubit) % self.B)

    def _angle_from_row(self, r: np.ndarray, xprime: np.ndarray) -> float:
        # scale to respect theta_max under an L1 bound; then clip as safeguard
        scale = self.theta_max / (np.pi * (np.sum(np.abs(r)) + 1e-12))
        phi = 2.0 * np.pi * scale * float(np.dot(r, xprime))
        return float(np.clip(phi, -self.theta_max, self.theta_max))

    def _ring_edges(self) -> List[Tuple[int, int]]:
        if self.n_qubits <= 1:
            return []
        return [(j, (j + 1) % self.n_qubits) for j in range(self.n_qubits)]

    def _pre_zz_rotated_block(self) -> None:
        # Apply per-edge rotated ZZ primitive with fixed zeta and Rx conjugation
        for p, q in self._ring_edges():
            dp = float(self.delta_vec[p])
            dq = float(self.delta_vec[q])
            qml.RX(phi=dp, wires=p)
            qml.RX(phi=dq, wires=q)
            # qml.IsingZZ uses exp(-i * phi/2 * Z⊗Z); we want exp(-i * zz_angle * Z⊗Z)
            qml.IsingZZ(phi=2.0 * self.zz_angle, wires=[p, q])
            qml.RX(phi=-dp, wires=p)
            qml.RX(phi=-dq, wires=q)

    # ------------------------- feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess input
        xv = np.asarray(x, dtype=float).ravel()
        if xv.size < self.d_x:
            xv = np.pad(xv, (0, self.d_x - xv.size), mode="constant")
        elif xv.size > self.d_x:
            xv = xv[: self.d_x]
        xprime = xv - 0.5  # center to [-0.5, 0.5]

        # precompute bank projection for data-dependent ZZ
        xB = self.A @ xprime  # shape (B,)

        # initial Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # layered structure
        for l in range(self.layers):
            # fixed rotated ZZ block (phase-robust mechanism)
            self._pre_zz_rotated_block()

            # data-dependent ZZ interactions on ring edges
            for p, q in self._ring_edges():
                idxp = self._idx(l, p)
                idxq = self._idx(l, q)
                zeta_data = 2.0 * np.pi * self.data_zz_scale * 0.5 * float(xB[idxp] + xB[idxq])
                phi = float(np.clip(2.0 * zeta_data, -2.0 * self.theta_max, 2.0 * self.theta_max))
                qml.IsingZZ(phi=phi, wires=[p, q])

            # per-qubit data rotations and mixers
            if (l % 2) == 0:
                # Z layer: RZ(data) then RX mixer
                for q in range(self.n_qubits):
                    ridx = self._idx(l, q)
                    r = self.O_Z[ridx]
                    phi = self._angle_from_row(r=r, xprime=xprime)
                    qml.RZ(phi=phi, wires=q)
                for q in range(self.n_qubits):
                    qml.RX(phi=self.gamma_x, wires=q)
            else:
                # Y layer: RY(data) then RY mixer
                for q in range(self.n_qubits):
                    ridx = self._idx(l, q)
                    r = self.O_Y[ridx]
                    phi = self._angle_from_row(r=r, xprime=xprime)
                    qml.RY(phi=phi, wires=q)
                for q in range(self.n_qubits):
                    qml.RY(phi=self.gamma_y, wires=q)

        # final Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
