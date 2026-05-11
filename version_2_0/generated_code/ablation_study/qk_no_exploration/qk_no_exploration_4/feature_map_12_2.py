import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, List, Tuple
import pennylane as qml


class CDA_PRS_DxS_ZZ_CFC(BaseFeatureMap):
    """CDA‑PRS‑D×S‑ZZ‑CFC feature map class (validated, hardware‑aware).

    Design highlights implemented:
    - Canonical centered linear encoding x' = x - 0.5.
    - Layer count L_tot = 2 * min(ceil(80/n), L_max) with L_max=6 by default.
    - Coprime-stride row tiling with deterministic sign/permutation jitter (alias mitigation).
    - Stratified, disjoint matchings per layer for ZZ edges (ring topology), alternating parity.
    - Fixed base ZZ entangler plus data-dependent ZZ angles from sparse supports h (D×S scheme).
    - Per-layer Clifford frames F_l in {I, S^⊗n, H^⊗n S^⊗n} (CFC) placed as F_l^† [..] F_l.
    - Joint RZ and RY linear encodings per layer, followed by RX mixer.

    Args:
        n_qubits (int): number of qubits.
        layers (Optional[int]): total number of data-encoding layers. If None, uses 2*min(ceil(80/n), 6).
        theta_max (float): cap for any single rotation angle (radians).
        base_zz_phi (float): fixed ZZ entangler angle per matched edge (phi for qml.IsingZZ).
        data_zz_scale (float): scale for data-dependent ZZ angles (beta strength multiplier).
        gamma (float): single-qubit RX mixer angle applied each layer.
        seed (int): RNG seed for deterministic banks/supports.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        theta_max: float = 1.2,
        base_zz_phi: float = 0.30,
        data_zz_scale: float = 0.18,
        gamma: float = 0.65,
        seed: int = 1337,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.theta_max: float = float(theta_max)
        self.base_zz_phi: float = float(base_zz_phi)
        self.data_zz_scale: float = float(data_zz_scale)
        self.gamma: float = float(gamma)
        self.seed: int = int(seed)

        # fixed design constants
        self.B: int = 80  # PCA-dimension and bank size
        self.d_x: int = 80
        self.L_max: int = 6
        # coprime strides with B=80 for tiling and permutation jitter
        self.stride: int = 37  # gcd(37,80)=1
        self.perm_stride: int = 17  # additional layer offset jitter
        # sign jitter integers (coprime mixing)
        self.sign_a: int = 7
        self.sign_b: int = 11
        # sparse support degrees schedule (D×S): cycle across {2, 8, 4}
        self.k_schedule: List[int] = [2, 8, 4]
        # per-k conservative angle budget multipliers to avoid clipping too often
        self.k_budget_scale: float = 0.9

        # layers
        L0 = int(min(np.ceil(self.B / float(max(1, self.n_qubits))), self.L_max))
        self.layers: int = int(2 * L0) if layers is None else int(layers)

        # deterministic Gaussian bank A (row-normalized)
        rng = np.random.RandomState(self.seed)
        A = rng.normal(loc=0.0, scale=1.0, size=(self.B, self.d_x))
        A /= (np.linalg.norm(A, ord=2, axis=1, keepdims=True) + 1e-12)
        self.A: np.ndarray = A

        # Derive two banks O_Z and O_Y with permutation + sign jitter to reduce redundancy
        self.O_Z: np.ndarray = self.A.copy()
        roll_by = 19 % self.B
        OY = np.roll(self.A, shift=roll_by, axis=0)
        alt_signs = np.where(np.arange(self.B) % 2 == 0, 1.0, -1.0).astype(float)
        self.O_Y: np.ndarray = OY * alt_signs[:, None]

        # Precompute layer frames in {0:I, 1:S, 2:HS}
        self.frames: List[int] = [i % 3 for i in range(self.layers)]

        # Precompute disjoint matchings per layer (alternating parity on a ring)
        self.matchings: List[List[Tuple[int, int]]] = [self._matching_for_layer(l) for l in range(self.layers)]

        # Precompute sparse support vectors h for each (layer, edge_index)
        self.supports_h: List[List[np.ndarray]] = []
        for l in range(self.layers):
            pairs = self.matchings[l]
            h_list: List[np.ndarray] = []
            for e_idx, _ in enumerate(pairs):
                k = self.k_schedule[(l + e_idx) % len(self.k_schedule)]
                rs = np.random.RandomState(self.seed + 10_000 * l + e_idx)
                idxs = rs.choice(self.d_x, size=k, replace=False)
                signs = rs.choice([-1.0, 1.0], size=k)
                h = np.zeros(self.d_x, dtype=float)
                h[idxs] = signs / np.sqrt(k)
                h_list.append(h)
            self.supports_h.append(h_list)

    # ---------------------------- helpers ----------------------------
    def _matching_for_layer(self, layer: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        pairs: List[Tuple[int, int]] = []
        if layer % 2 == 0:
            # even: (0,1), (2,3), ...
            for a in range(0, n - 1, 2):
                pairs.append((a, a + 1))
            if n % 2 == 1:
                # connect last with first to keep ring coverage (optional; skip for 1 leftover)
                pass
        else:
            # odd: (1,2), (3,4), ..., wrap (n-1,0)
            for a in range(1, n - 1, 2):
                pairs.append((a, a + 1))
            if n % 2 == 0:
                pairs.append((n - 1, 0))
        return pairs

    def _bank_index(self, layer: int, qubit: int) -> int:
        # coprime stride + layer-dependent offset to mitigate aliasing
        offset = (layer * self.perm_stride) % self.B
        return int((offset + layer * self.stride + qubit) % self.B)

    def _sign_jitter(self, layer: int, qubit: int) -> float:
        return 1.0 if ((layer * self.sign_a + qubit * self.sign_b) % 2 == 0) else -1.0

    def _angle_linear_safe(self, r: np.ndarray, xprime: np.ndarray) -> float:
        # L1-safe scaling to keep |phi| <= theta_max, plus hard clip as safeguard
        denom = np.sum(np.abs(r)) + 1e-12
        scale = self.theta_max / (np.pi * denom)
        phi = 2.0 * np.pi * scale * float(np.dot(r, xprime))
        return float(np.clip(phi, -self.theta_max, self.theta_max))

    def _apply_frame(self, frame_id: int, adjoint: bool = False) -> None:
        # frame_id: 0 -> I, 1 -> S, 2 -> H then S (HS)
        if frame_id == 0:
            return
        if not adjoint:
            if frame_id == 1:
                for w in range(self.n_qubits):
                    qml.S(wires=w)
            else:  # HS
                for w in range(self.n_qubits):
                    qml.Hadamard(wires=w)
                    qml.S(wires=w)
        else:
            if frame_id == 1:
                for w in range(self.n_qubits):
                    qml.adjoint(qml.S)(wires=w)
            else:  # (HS)^† = S^† H
                for w in range(self.n_qubits):
                    qml.adjoint(qml.S)(wires=w)
                    qml.Hadamard(wires=w)

    # ------------------------- feature map ---------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # preprocess input to fixed length and center
        xv = np.asarray(x, dtype=float).ravel()
        if xv.size < self.d_x:
            xv = np.pad(xv, (0, self.d_x - xv.size), mode="constant")
        elif xv.size > self.d_x:
            xv = xv[: self.d_x]
        xprime = xv - 0.5

        # initial global Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # layered structure
        for l in range(self.layers):
            frame_id = self.frames[l]
            # F_l^dagger
            self._apply_frame(frame_id=frame_id, adjoint=True)

            # Base ZZ entangler on layer's disjoint matching
            for (p, q) in self.matchings[l]:
                qml.IsingZZ(phi=self.base_zz_phi, wires=[p, q])

            # Data-dependent ZZ angles via sparse supports h (per-edge)
            for e_idx, (p, q) in enumerate(self.matchings[l]):
                h = self.supports_h[l][e_idx]
                # angle target: exp(-i * lambda Z Z), IsingZZ(phi) uses exp(-i * phi/2 Z Z), so phi = 2*lambda
                # use lambda = 2*pi*beta*(h^T x') with beta scaled by theta_max and sparsity k
                k = np.count_nonzero(h)
                beta_cap = self.theta_max / (np.pi * np.sqrt(max(1, k)))
                beta = self.k_budget_scale * beta_cap * self.data_zz_scale
                lam = 2.0 * np.pi * beta * float(np.dot(h, xprime))
                phi = float(2.0 * lam)
                # conservative clamp to avoid overly large phases
                clamp = 2.0 * self.theta_max
                phi = float(np.clip(phi, -clamp, clamp))
                qml.IsingZZ(phi=phi, wires=[p, q])

            # Per-qubit Z and Y encodings with alias-mitigated tiling and sign jitter
            for q in range(self.n_qubits):
                idx_z = self._bank_index(layer=l, qubit=q)
                s_z = self._sign_jitter(layer=l, qubit=q)
                r_z = s_z * self.O_Z[idx_z]
                phi_z = self._angle_linear_safe(r=r_z, xprime=xprime)
                qml.RZ(phi=phi_z, wires=q)

            for q in range(self.n_qubits):
                idx_y = self._bank_index(layer=l, qubit=q)
                s_y = self._sign_jitter(layer=l + 1, qubit=q)  # offset jitter for Y
                r_y = s_y * self.O_Y[idx_y]
                phi_y = self._angle_linear_safe(r=r_y, xprime=xprime)
                qml.RY(phi=phi_y, wires=q)

            # Mixer
            for q in range(self.n_qubits):
                qml.RX(phi=self.gamma, wires=q)

            # F_l
            self._apply_frame(frame_id=frame_id, adjoint=False)

        # final global Hadamards
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)
