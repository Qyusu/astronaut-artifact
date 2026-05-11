import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Optional


class IDAXMixAltOccEchoFeatureMap(BaseFeatureMap):
    """IDAX‑MixAlt‑OccEcho (Q‑Independent Streaming Variant — Sequenced & Bounded).

    Deterministic, qubit‑count‑agnostic implementation of the two‑sweep block with
    occasional echoes. Single‑qubit injections are data‑dependent (RZ/RY) using two
    orthonormal banks (DCT/DST rows over 80 features) with cyclic input permutations.

    Block (per layer t):
      Phase A: H^{\otimes Q} → (⊗_q RZ(θ_z) RY(θ_y))
      Phase B: Ring IsingZZ with strength ζ
      Phase C: Mixer RX(β)
    Echo (every echo_period layers):
      Phase A_echo: reversed order injections with negated angles
      Phase B_echo: Ring IsingZZ with strength ζ/2
      Phase C_echo: same mixer RX(β)

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int]): number of logical layers (blocks). Defaults to 8.
        bank_size (int): number of projection rows to cycle through. Defaults to 80.
        perm_stride (int): cyclic input rotation stride (co‑prime to 80). Defaults to 13.
        schedule_stride (int): bank row schedule stride (co‑prime to bank_size). Defaults to 7.
        gamma_z (float): scale for Z‑axis injections. Defaults to 1/16.
        gamma_y (float): scale for Y‑axis injections. Defaults to 1/32.
        zeta (float): ring entangler strength (per edge Hamiltonian coeff). Defaults to np.pi/4.
        mix_angle (float): mixer RX angle β. Defaults to np.pi/2.
        echo_period (int): insert echo after every k layers (k≥1). Defaults to 6.
        clip_value (float): symmetric clip bound for inner products. Defaults to 0.6.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = 8,
        bank_size: int = 80,
        perm_stride: int = 13,
        schedule_stride: int = 7,
        gamma_z: float = 1.0 / 16.0,
        gamma_y: float = 1.0 / 32.0,
        zeta: float = np.pi / 4.0,
        mix_angle: float = np.pi / 2.0,
        echo_period: int = 6,
        clip_value: float = 0.6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers if layers is not None else 8)
        self.bank_size: int = int(max(1, min(bank_size, 80)))
        self.perm_stride: int = self._make_coprime(int(perm_stride), 80)
        self.schedule_stride: int = self._make_coprime(int(schedule_stride), self.bank_size)
        self.gamma_z: float = float(gamma_z)
        self.gamma_y: float = float(gamma_y)
        self.zeta: float = float(zeta)
        self.mix_angle: float = float(mix_angle)
        self.echo_period: int = int(max(1, echo_period))
        self.clip_value: float = float(clip_value)

        # constants
        self._N_feats: int = 80
        self._sqrtN: float = math.sqrt(self._N_feats)
        self._two_pi: float = 2.0 * math.pi
        self._zeta_echo_scale: float = 0.5  # c = 1/2

        # Precompute orthonormal banks W (for Z) and V (for Y)
        # Use DCT-II and DST-II orthonormal bases over 80 dims
        self._W_bank: np.ndarray = self._build_dct_bank(self.bank_size, self._N_feats)
        self._V_bank: np.ndarray = self._build_dst_bank(self.bank_size, self._N_feats)

    # -------------------------
    # Helpers
    # -------------------------
    def _make_coprime(self, a: int, m: int) -> int:
        if m <= 1:
            return max(1, a)
        a = a % m
        if a == 0:
            a = 1
        while math.gcd(a, m) != 1:
            a += 1
        return a % m

    def _build_dct_bank(self, rows: int, N: int) -> np.ndarray:
        # DCT-II orthonormal rows: k=0..rows-1, j=0..N-1
        k_idx = np.arange(rows).reshape(-1, 1)
        j_idx = (np.arange(N) + 0.5).reshape(1, -1)
        ang = (math.pi / N) * (k_idx @ j_idx)
        mat = np.cos(ang)
        # Orthonormal scaling
        scales = np.full((rows, 1), math.sqrt(2.0 / N), dtype=np.float64)
        scales[0, 0] = math.sqrt(1.0 / N)
        return (mat * scales).astype(np.float64)

    def _build_dst_bank(self, rows: int, N: int) -> np.ndarray:
        # DST-II orthonormal rows: k=0..rows-1, j=0..N-1
        k_idx = (np.arange(rows) + 1).reshape(-1, 1)
        j_idx = (np.arange(N) + 0.5).reshape(1, -1)
        ang = (math.pi / N) * (k_idx @ j_idx)
        mat = np.sin(ang)
        scale = math.sqrt(2.0 / N)
        return (scale * mat).astype(np.float64)

    def _permute_input(self, x: np.ndarray, t: int) -> np.ndarray:
        # Cyclic rotation permutation by s_t = t * perm_stride (mod N)
        shift = (t * self.perm_stride) % self._N_feats
        if shift == 0:
            return x
        return np.concatenate([x[-shift:], x[:-shift]], axis=0)

    # -------------------------
    # Circuit
    # -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare and center input in [-0.5, 0.5]
        xv = np.asarray(x, dtype=np.float64).reshape(-1)
        if xv.size < self._N_feats:
            pad = np.zeros(self._N_feats, dtype=np.float64)
            pad[: xv.size] = xv
            xv = pad
        elif xv.size > self._N_feats:
            xv = xv[: self._N_feats]
        x_c = xv - 0.5

        Q = self.n_qubits
        M = self.bank_size

        for t in range(self.layers):
            # Phase A: Hadamards then injections
            for q in range(Q):
                qml.Hadamard(wires=q)

            x_perm = self._permute_input(x_c, t)

            # Compute and apply per-qubit Z/Y injections
            for q in range(Q):
                k = (t * self.schedule_stride + q) % M
                # inner products with orthonormal bank rows
                ip_z = float(self._W_bank[k, :].dot(x_perm))
                ip_y = float(self._V_bank[k, :].dot(x_perm))
                # clipping
                ip_z = max(-self.clip_value, min(self.clip_value, ip_z))
                ip_y = max(-self.clip_value, min(self.clip_value, ip_y))
                theta_z = self._two_pi * self.gamma_z * ip_z
                theta_y = math.pi * self.gamma_y * ip_y
                qml.RZ(phi=float(theta_z), wires=q)
                qml.RY(phi=float(theta_y), wires=q)

            # Phase B: ring entangler, exp(-i zeta ZZ) via IsingZZ(phi=2*zeta)
            phi_ring = 2.0 * self.zeta
            for q in range(Q):
                q_next = (q + 1) % Q
                qml.IsingZZ(phi=float(phi_ring), wires=[q, q_next])

            # Phase C: mixer
            for q in range(Q):
                qml.RX(phi=float(self.mix_angle), wires=q)

            # Echo block (occasional)
            if (t % self.echo_period) == 0:
                # Echo Phase A: reversed order injections with negated angles
                x_perm_e = self._permute_input(x_c, t)  # same permutation per spec
                for q_rev in range(Q - 1, -1, -1):
                    k = (t * self.schedule_stride + q_rev) % M
                    ip_z = float(self._W_bank[k, :].dot(x_perm_e))
                    ip_y = float(self._V_bank[k, :].dot(x_perm_e))
                    ip_z = max(-self.clip_value, min(self.clip_value, ip_z))
                    ip_y = max(-self.clip_value, min(self.clip_value, ip_y))
                    theta_z = -self._two_pi * self.gamma_z * ip_z
                    theta_y = -math.pi * self.gamma_y * ip_y
                    qml.RZ(phi=float(theta_z), wires=q_rev)
                    qml.RY(phi=float(theta_y), wires=q_rev)

                # Echo Phase B: weaker ring entangler with scale 1/2
                phi_echo = 2.0 * (self.zeta * self._zeta_echo_scale)
                for q in range(Q):
                    q_next = (q + 1) % Q
                    qml.IsingZZ(phi=float(phi_echo), wires=[q, q_next])

                # Echo Phase C: same mixer
                for q in range(Q):
                    qml.RX(phi=float(self.mix_angle), wires=q)
