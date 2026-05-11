import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class IDAXGRIMv12FeatureMap(BaseFeatureMap):
    """iDAX-GRIM v1.2 feature map: Pauli-aware, deBruijn-mixed, interleaved dual-echo graph-ring
    with normalization and conservative parity scheduling.

    Design goals:
    - Qubit-count agnostic construction (works for any n_qubits).
    - Deterministic de Bruijn-style wire mixing per layer.
    - Linear, non-trainable encodings with selectable normalization.
    - Interleaved echo blocks (E2->RX->E1 and E1->RY->E2) per layer.
    - Optional capped parity gadgets on odd layers.

    Args:
        n_qubits (int): number of qubits
        layers (int, optional): number of logical layers. Defaults to 3.
        K_parity (int, optional): number of 3-wire parity gadgets per active layer (odd layers). Defaults to 2.
        theta_y (float, optional): amplitude channel strength (RY). Defaults to 0.7*np.pi.
        theta_z (float, optional): multi-scale contrast channel strength (RZ twirled). Defaults to 0.8*np.pi.
        theta_e (float, optional): echo channel strength (RX/RY in echoes). Defaults to 0.45*np.pi.
        theta_par (float, optional): parity gadget phase strength (RZ on target). Defaults to 0.6*np.pi.
        block_size (int, optional): upload block size b for linear projections. Defaults to 8.
        norm_mode (str, optional): one of {'l2','l1','var'}. Defaults to 'l2'.
        var_scale (float, optional): variance-preserving scalar when norm_mode='var'. Defaults to 1.0.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        K_parity: int = 2,
        theta_y: float = 0.7 * np.pi,
        theta_z: float = 0.8 * np.pi,
        theta_e: float = 0.45 * np.pi,
        theta_par: float = 0.6 * np.pi,
        block_size: int = 8,
        norm_mode: str = "l2",
        var_scale: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.layers: int = max(1, int(layers))
        self.K_parity: int = max(0, int(K_parity))
        self.theta_y: float = float(theta_y)
        self.theta_z: float = float(theta_z)
        self.theta_e: float = float(theta_e)
        self.theta_par: float = float(theta_par)
        self.block_size: int = max(1, int(block_size))
        self.norm_mode: str = str(norm_mode).lower()
        self.var_scale: float = float(var_scale)

        # fixed canonical constants
        self._phi_s_list: Tuple[int, int, int] = (7, 11, 13)  # channel index mixers
        self._s_list: Tuple[int, int, int] = (1, 2, 4)  # E2 step set and Z-channel scales
        self._s_weights: Tuple[float, float, float] = (0.25, 0.5, 0.25)  # S = [1/4, 1/2, 1/4]
        self._m_cap: float = 1.8  # m_l = min(1+0.2*l, 1.8)

        # precompute a coprime multiplier for layer permutations (de Bruijn-mixed affine map)
        self._perm_mult: int = self._find_coprime_multiplier(self.n_qubits)

    # -------------------- helpers --------------------
    def _find_coprime_multiplier(self, n: int) -> int:
        candidates = [3, 5, 7, 11, 13, 17, 19]
        for c in candidates:
            if np.gcd(c, n) == 1:
                return c
        return 1 if n > 1 else 1

    def _ml(self, l: int) -> float:
        return float(min(1.0 + 0.2 * float(l), self._m_cap))

    def _psi(self, d: int) -> int:
        # psi = ceil(d / n_phys) with n_phys = n_qubits in this logical map
        return int(np.ceil(d / float(max(1, self.n_qubits))))

    def _permute(self, l: int) -> List[int]:
        # de Bruijn-like affine permutation: i -> (mult*i + shift) mod n
        n = self.n_qubits
        if n == 1:
            return [0]
        shift = (l * (l + 1) // 2) % n
        return [int((self._perm_mult * i + shift) % n) for i in range(n)]

    def _lin_proj(self, x: np.ndarray, start: int, psi: int, b: int) -> float:
        # linear projection r·x over indices start + t*psi, t=0..b-1
        d = x.shape[0]
        acc = 0.0
        for t in range(b):
            acc += float(x[(start + t * psi) % d])
        # normalization modes (linear, non-trainable)
        if self.norm_mode == "l2":
            acc /= np.sqrt(float(b))
        elif self.norm_mode == "l1":
            acc /= float(b)
        elif self.norm_mode == "var":
            acc *= float(self.var_scale)
        else:
            # fallback safe: L2
            acc /= np.sqrt(float(b))
        return acc

    def _twirl(self, s: int, l: int, q: int, w: int) -> None:
        # Local single-qubit twirl T_{s,l,q}: choose {H, HS}
        if ((l + q + s) % 2) == 0:
            qml.H(wires=w)
        else:
            qml.H(wires=w)
            qml.S(wires=w)

    def _apply_matching_cz(self, wires_perm: List[int], step: int) -> None:
        # Build a disjoint matching of CZ pairs with ring step 'step'
        n = self.n_qubits
        used = set()
        for base in range(n):
            i = int(wires_perm[base])
            j = int(wires_perm[(base + step) % n])
            if i == j or i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            qml.CZ(wires=[min(i, j), max(i, j)])

    def _apply_E1(self, wires_perm: List[int]) -> None:
        # E1: local matching (step=1)
        self._apply_matching_cz(wires_perm=wires_perm, step=1)

    def _apply_E2(self, wires_perm: List[int], step: int) -> None:
        # E2: step-s matching
        self._apply_matching_cz(wires_perm=wires_perm, step=step)

    def _apply_parity_gadgets(self, wires_perm: List[int], l: int, x: np.ndarray, psi: int) -> None:
        # Conservative deterministic schedule: contiguous 3-tuples starting at base = 3*l
        if self.K_parity <= 0 or self.n_qubits < 3:
            return
        n = self.n_qubits
        max_blocks = min(self.K_parity, n // 3)
        d = x.shape[0]
        base = (3 * l) % n
        for b_idx in range(max_blocks):
            a_idx = (base + 3 * b_idx + 0) % n
            t_idx = (base + 3 * b_idx + 1) % n
            c_idx = (base + 3 * b_idx + 2) % n
            a = int(wires_perm[a_idx])
            t = int(wires_perm[t_idx])
            c = int(wires_perm[c_idx])
            # fan-in
            qml.CNOT(wires=[a, t])
            qml.CNOT(wires=[c, t])
            # angle from deterministic projection
            phi_choice = self._phi_s_list[b_idx % len(self._phi_s_list)]
            start = int((phi_choice * (l + 1) + psi * t_idx + b_idx) % d)
            angle = self._ml(l) * self.theta_par * self._lin_proj(x=x, start=start, psi=psi, b=self.block_size)
            qml.RZ(phi=angle, wires=t)
            # uncompute
            qml.CNOT(wires=[c, t])
            qml.CNOT(wires=[a, t])

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,). Values assumed in [0,1].
        """
        x = np.asarray(x, dtype=float).ravel()
        d = x.shape[0]
        n = self.n_qubits
        psi = self._psi(d)

        for l in range(self.layers):
            m_l = self._ml(l)
            wires_perm = self._permute(l)

            # 1) Amplitude channel: RY on all wires
            for q in range(n):
                w = int(wires_perm[q])
                phi_sel = self._phi_s_list[(l + q) % len(self._phi_s_list)]
                start = int((phi_sel * (l + 1) + psi * q) % d)
                angle = m_l * self.theta_y * self._lin_proj(x=x, start=start, psi=psi, b=self.block_size)
                qml.RY(phi=angle, wires=w)

            # 2) Multi-scale twirled Z-channels: for s in {1,2,4}, tau in {0,1,2}
            kappa = [0, max(1, psi // 2), max(2, psi - 1)]
            for si, s in enumerate(self._s_list):
                w_s = self._s_weights[si]
                for tau in range(3):
                    off = (kappa[tau] + s) % d if d > 0 else 0
                    for q in range(n):
                        w = int(wires_perm[q])
                        start = int(((self._phi_s_list[si]) * (l + 1) + psi * q + off) % d)
                        angle = m_l * self.theta_z * w_s * self._lin_proj(
                            x=x, start=start, psi=psi, b=self.block_size
                        )
                        # Implement T^\dagger RZ T to map axes while keeping locality
                        qml.adjoint(self._twirl)(s, l, q, w)
                        qml.RZ(phi=angle, wires=w)
                        self._twirl(s, l, q, w)

            # 3) Interleaved dual echoes
            # U_even: E2(step=2) -> RX(Theta_e1) -> E1
            self._apply_E2(wires_perm=wires_perm, step=2)
            for q in range(n):
                w = int(wires_perm[q])
                start = int((self._phi_s_list[(q + l) % 3] * (l + 2) + psi * (q + 1) + 2) % d)
                angle = m_l * self.theta_e * self._lin_proj(x=x, start=start, psi=psi, b=self.block_size)
                qml.RX(phi=angle, wires=w)
            self._apply_E1(wires_perm=wires_perm)

            # 4) Parity gadgets (odd layers active)
            if (l % 2) == 1:
                self._apply_parity_gadgets(wires_perm=wires_perm, l=l, x=x, psi=psi)

            # 5) U_odd: E1 -> RY(Theta_e2) -> E2(step=4)
            self._apply_E1(wires_perm=wires_perm)
            for q in range(n):
                w = int(wires_perm[q])
                start = int((self._phi_s_list[(2 * l + q) % 3] * (l + 1) + psi * q + 1) % d)
                angle = m_l * self.theta_e * self._lin_proj(x=x, start=start, psi=psi, b=self.block_size)
                qml.RY(phi=angle, wires=w)
            self._apply_E2(wires_perm=wires_perm, step=4)
