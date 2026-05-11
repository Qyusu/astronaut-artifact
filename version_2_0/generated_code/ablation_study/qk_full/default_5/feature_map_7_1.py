import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class DETMGRACEv12FeatureMap(BaseFeatureMap):
    """DE-TM-GRACE v1.2 feature map (resource-aware canonical map with echoes and parity scheduling).

    Implements a dynamic, qubit-count-agnostic quantum feature map based on the
    DE-TM-GRACE v1.2 design. Encodes input sample x via layered single-qubit channels,
    echoed entanglers (E1/E2), and capped parity gadgets.

    Args:
        n_qubits (int): number of qubits (wires)
        layers (int, optional): number of logical layers L. Defaults to 2.
        w_loc (int, optional): local entangler window size for E1. Defaults to 3.
        K_parity (int, optional): parity 3-wire blocks per layer (capped by n_qubits//3). Defaults to 2.
        theta_y (float, optional): amplitude RY strength. Defaults to 0.60*np.pi.
        theta_z (float, optional): Z-contrast channel strength. Defaults to 0.70*np.pi.
        theta_e1 (float, optional): RX echo strength inside U_A. Defaults to 0.40*np.pi.
        theta_e2 (float, optional): RY echo strength inside U_B. Defaults to 0.40*np.pi.
        theta_par (float, optional): parity gadget rotation strength. Defaults to 0.50*np.pi.
        b (int, optional): upload block size used in linear projection. Defaults to 8.

    Notes:
        - No measurements are performed here. The map produces a quantum state embedding only.
        - Angles are derived from deterministic, L2-normalized projections of x.
        - Time-multiplexing and routing reports are conceptual; this implementation focuses
          on the logical map executable on a simulator (device-independent QNode construction).
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 2,
        w_loc: int = 3,
        K_parity: int = 2,
        theta_y: float = 0.60 * np.pi,
        theta_z: float = 0.70 * np.pi,
        theta_e1: float = 0.40 * np.pi,
        theta_e2: float = 0.40 * np.pi,
        theta_par: float = 0.50 * np.pi,
        b: int = 8,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.w_loc: int = max(1, int(w_loc))
        self.K_parity: int = max(0, int(K_parity))
        self.theta_y: float = float(theta_y)
        self.theta_z: float = float(theta_z)
        self.theta_e1: float = float(theta_e1)
        self.theta_e2: float = float(theta_e2)
        self.theta_par: float = float(theta_par)
        self.b: int = max(1, int(b))

        # fixed canonical constants
        self._phi_s_list: Tuple[int, int, int] = (7, 11, 13)  # used in index schedule and Z channels
        self._perm_r: int = 7  # permutation rate for pi_l
        self._m_cap: float = 1.8  # cap for m_l = 1 + 0.2*l

    # --------------- helper utilities ---------------
    def _ml(self, l: int) -> float:
        # multiplicative layer scale m_l = 1 + 0.2*l (capped)
        return float(min(1.0 + 0.2 * float(l), self._m_cap))

    def _psi_log(self, d: int) -> int:
        # logical stride in feature index space
        return int(np.ceil(d / float(self.b)))

    def _lin_proj(self, x: np.ndarray, start: int, psi: int, b: int) -> float:
        # Deterministic b-term projection spaced by psi, L2-normalized (weights 1/sqrt(b))
        d = x.shape[0]
        acc = 0.0
        for t in range(b):
            acc += float(x[(start + t * psi) % d])
        return acc / np.sqrt(float(b))

    def _permute(self, l: int) -> List[int]:
        # pi_l(i) = (i + r*l) mod n_qubits
        return [int((i + self._perm_r * l) % self.n_qubits) for i in range(self.n_qubits)]

    def _apply_E1(self, wires_perm: List[int]) -> None:
        # Local entanglers up to window w_loc using CZs on a ring
        n = self.n_qubits
        seen = set()
        for k in range(1, min(self.w_loc, n - 1) + 1):
            for q in range(n):
                i = int(wires_perm[q])
                j = int(wires_perm[(q + k) % n])
                a, b = (i, j) if i < j else (j, i)
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                qml.CZ(wires=[a, b])

    def _apply_E2(self, wires_perm: List[int], l: int) -> None:
        # Expander entanglers at strides ~ n/3 and n/2 with basis toggling B_{s,q}^{(l)}
        n = self.n_qubits
        strides = [max(1, int(np.ceil(n / 3.0))), max(1, int(np.ceil(n / 2.0)))]
        for s in strides:
            # Basis toggling per wire: H or H then S depending on (q+l+s) parity
            for q in range(n):
                w = int(wires_perm[q])
                if ((q + l + s) % 2) == 0:
                    qml.H(wires=w)
                else:
                    qml.H(wires=w)
                    qml.S(wires=w)
            # Unique CZ pairs at stride s
            seen = set()
            for q in range(n):
                i = int(wires_perm[q])
                j = int(wires_perm[(q + s) % n])
                a, b = (i, j) if i < j else (j, i)
                if a == b or (a, b) in seen:
                    continue
                seen.add((a, b))
                qml.CZ(wires=[a, b])

    def _apply_parity_gadgets(self, wires_perm: List[int], l: int, x: np.ndarray) -> None:
        # Deterministic fallback schedule of 3-tuples, capped by K_parity
        if self.K_parity <= 0:
            return
        n = self.n_qubits
        if n < 3:
            return
        d = x.shape[0]
        psi = self._psi_log(d)
        max_blocks = min(self.K_parity, n // 3)
        base = (l * 3) % n
        for b_idx in range(max_blocks):
            a_idx = (base + 3 * b_idx + 0) % n
            t_idx = (base + 3 * b_idx + 1) % n
            c_idx = (base + 3 * b_idx + 2) % n
            a = int(wires_perm[a_idx])
            t = int(wires_perm[t_idx])
            c = int(wires_perm[c_idx])
            # Parity fan-in (2 CNOTs)
            qml.CNOT(wires=[a, t])
            qml.CNOT(wires=[c, t])
            # Parity-driven phase using deterministic projection a_B·x
            phi_choice = self._phi_s_list[b_idx % len(self._phi_s_list)]
            start = (phi_choice * (l + 1) + psi * t_idx + b_idx) % d
            angle = self._ml(l) * self.theta_par * self._lin_proj(x=x, start=int(start), psi=psi, b=self.b)
            qml.RZ(phi=angle, wires=t)
            # Uncompute (2 CNOTs)
            qml.CNOT(wires=[c, t])
            qml.CNOT(wires=[a, t])

    # --------------- main feature map ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,). Can be any 1D length d; values in [0, 1].
        """
        # Ensure 1D numpy array
        x = np.asarray(x, dtype=float).ravel()
        d = x.shape[0]
        n = self.n_qubits
        psi = self._psi_log(d)
        phi_list = self._phi_s_list

        for l in range(self.layers):
            m = self._ml(l)
            wires_perm = self._permute(l)

            # -- Amplitude channel: RY with Theta_y^{(l)}(x) = m_l * theta_y * W^{(l)} x
            for q in range(n):
                w = int(wires_perm[q])
                phi = phi_list[(l + q) % len(phi_list)]
                start = int((phi * (l + 1) + psi * q + 0) % d)
                angle = m * self.theta_y * self._lin_proj(x=x, start=start, psi=psi, b=self.b)
                qml.RY(phi=angle, wires=w)

            # -- Z-contrast channels: 3 strides x 3 operator-types (9 RZ channels)
            # Use small deterministic offsets kappa_tau for tau in {0,1,2}
            kappa = [0, max(1, psi // 2), max(2, psi - 1)]
            for s_val in phi_list:
                for tau in range(3):
                    off = kappa[tau]
                    for q in range(n):
                        w = int(wires_perm[q])
                        start = int((s_val * (l + 1) + psi * q + off) % d)
                        angle = m * self.theta_z * self._lin_proj(x=x, start=start, psi=psi, b=self.b)
                        # lightweight sign modulation to diversify channels
                        if ((q + tau + l) % 2) == 1:
                            angle = -angle
                        qml.RZ(phi=angle, wires=w)

            # -- U_A^{(l)} = E2^{(l)} -> RX(Theta_e1) -> E1^{(l)}
            self._apply_E2(wires_perm=wires_perm, l=l)
            for q in range(n):
                w = int(wires_perm[q])
                start = int((phi_list[(q + l) % 3] * (l + 2) + psi * q + 3) % d)
                angle = m * self.theta_e1 * self._lin_proj(x=x, start=start, psi=psi, b=self.b)
                qml.RX(phi=angle, wires=w)
            self._apply_E1(wires_perm=wires_perm)

            # -- Parity gadgets (cost-capped deterministic fallback schedule)
            self._apply_parity_gadgets(wires_perm=wires_perm, l=l, x=x)

            # -- U_B^{(l)} = E1^{(l)} -> RY(Theta_e2) -> E2^{(l)}
            self._apply_E1(wires_perm=wires_perm)
            for q in range(n):
                w = int(wires_perm[q])
                start = int((phi_list[(2 * l + q) % 3] * (l + 1) + psi * (q + 1) + 1) % d)
                angle = m * self.theta_e2 * self._lin_proj(x=x, start=start, psi=psi, b=self.b)
                qml.RY(phi=angle, wires=w)
            self._apply_E2(wires_perm=wires_perm, l=l)
