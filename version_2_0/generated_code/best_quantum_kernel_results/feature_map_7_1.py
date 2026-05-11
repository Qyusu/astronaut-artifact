import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Optional, Dict
import pennylane as qml


class TriMix2PassEC3StrictFeatureMap(BaseFeatureMap):
    """TriMix-2Pass-EC3-Strict feature map.

    Two-pass axis-separated reuploading with EC3 tri-channel pairwise couplings and sparse
    triplet MultiRZ insertions. Designed to be independent of the number of qubits.

    Args:
        n_qubits (int): number of qubits
        alpha_singles (float, optional): amplitude for single-qubit RX/RY encodings. Defaults to 0.02.
        beta_phase (float, optional): amplitude for per-qubit RZ encodings. Defaults to 0.02.
        gamma_pair (float, optional): amplitude for pairwise IsingZZ couplings in EC3 block. Defaults to 0.03.
        gamma_triplet (float, optional): amplitude for triplet MultiRZ insertions. Defaults to 0.05.
        multi_rz_period (int, optional): apply triplet block on layers ell with ell % K == 0. Defaults to 3.
        epsilon_edge (float, optional): micro-dither strength for pairwise channels. Defaults to 1/32.
        epsilon_channel (float, optional): micro-dither strength for per-qubit Z channel. Defaults to 1/16.
        use_micro_dither (bool, optional): enable ±1 micro-dither. Defaults to True.
        dither_seed (int, optional): seed used by deterministic hash for micro-dither. Defaults to 12345.

    Notes:
        - Input x must be a 1D array with values in [0, 1]. The circuit scales angles by the
          provided hyperparameters to remain in a conservative perturbative regime by default.
        - The circuit contains no measurements; it defines a unitary feature map U(x).
    """

    def __init__(
        self,
        n_qubits: int,
        alpha_singles: float = 0.02,
        beta_phase: float = 0.02,
        gamma_pair: float = 0.03,
        gamma_triplet: float = 0.05,
        multi_rz_period: int = 3,
        epsilon_edge: float = 1.0 / 32.0,
        epsilon_channel: float = 1.0 / 16.0,
        use_micro_dither: bool = True,
        dither_seed: int = 12345,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.alpha_singles: float = float(alpha_singles)
        self.beta_phase: float = float(beta_phase)
        self.gamma_pair: float = float(gamma_pair)
        self.gamma_triplet: float = float(gamma_triplet)
        self.multi_rz_period: int = int(max(1, multi_rz_period))
        self.epsilon_edge: float = float(epsilon_edge)
        self.epsilon_channel: float = float(epsilon_channel)
        self.use_micro_dither: bool = bool(use_micro_dither)
        self._dither_seed: int = int(dither_seed)

    # ---------------------------- helpers ----------------------------
    def _layers_count(self, F: int) -> int:
        # Two passes; each pass uses ceil(F / Q) layers
        if self.n_qubits <= 0:
            return 0
        return 2 * int(math.ceil(F / self.n_qubits))

    def _feature_index(self, layer: int, j: int, F: int) -> Optional[int]:
        # Block index within pass: each block addresses disjoint Q features
        block = layer // 2
        idx = block * self.n_qubits + j
        if 0 <= idx < F:
            return idx
        return None

    def _feat_val(self, x: np.ndarray, idx: Optional[int]) -> float:
        return float(x[idx]) if idx is not None else 0.0

    def _sign_hash(self, *vals: int) -> int:
        # Deterministic ±1 from integers (no RNG state). Mix in a fixed seed.
        h = self._dither_seed
        for v in vals:
            h ^= (0x9E3779B97F4A7C15 * (int(v) + 0x7f4a7c15)) & 0xFFFFFFFFFFFFFFFF
            h = ((h << 13) | (h >> 51)) & 0xFFFFFFFFFFFFFFFF
            h ^= 0xBF58476D1CE4E5B9
        return 1 if (h & 0x1) == 0 else -1

    def _matching_stride(self, stride: int) -> List[Tuple[int, int]]:
        # Build a disjoint edge set on a ring with given stride
        Q = self.n_qubits
        if Q < 2:
            return []
        s = max(1, min(stride, Q - 1))
        used = [False] * Q
        edges: List[Tuple[int, int]] = []
        for i in range(Q):
            if used[i]:
                continue
            j = (i + s) % Q
            if i == j or used[j]:
                continue
            edges.append((i, j))
            used[i] = True
            used[j] = True
        return edges

    def _ec3_edges(self, layer: int) -> Dict[str, List[Tuple[int, int]]]:
        # Three colored edge families with small strides
        Q = self.n_qubits
        if Q < 2:
            return {"red": [], "blue": [], "green": []}
        # Select strides that vary slowly with layer for diversity but keep locality
        base = 1 + (layer % 2)  # 1 or 2
        s_red = 1
        s_blue = 2 if Q > 2 else 1
        s_green = 3 if Q > 3 else base
        return {
            "red": self._matching_stride(s_red),
            "blue": self._matching_stride(s_blue),
            "green": self._matching_stride(s_green),
        }

    def _triplets(self) -> List[Tuple[int, int, int]]:
        # Non-overlapping triplets (0,1,2), (3,4,5), ...
        Q = self.n_qubits
        triplets: List[Tuple[int, int, int]] = []
        for a in range(0, Q - 2, 3):
            triplets.append((a, a + 1, a + 2))
        return triplets

    def _apply_M_layer(self, layer: int) -> None:
        # Entangling pre-block depending on pass and parity
        is_pass_A = (layer % 2 == 0)
        edges = self._matching_stride(1 if ((layer // 2) % 2 == 0) else 2)
        if is_pass_A:
            for (u, v) in edges:
                qml.CZ(wires=[u, v])
        else:
            # Pass B: alternate XY (ISWAP) and ZZ patterns across B-blocks
            b_idx = layer // 2
            if (b_idx % 2) == 1:
                for (u, v) in edges:
                    qml.ISWAP(wires=[u, v])
            else:
                for (u, v) in edges:
                    qml.IsingZZ(phi=np.pi / 2.0, wires=[u, v])

    def _apply_J3(self, x: np.ndarray, layer: int) -> None:
        if (layer % self.multi_rz_period) != 0:
            return
        coeffs = (1.0, -1.0, 1.0)
        for (a, b, c) in self._triplets():
            fa = self._feature_index(layer, a, x.shape[0])
            fb = self._feature_index(layer, b, x.shape[0])
            fc = self._feature_index(layer, c, x.shape[0])
            ang = self.gamma_triplet * (
                coeffs[0] * self._feat_val(x, fa)
                + coeffs[1] * self._feat_val(x, fb)
                + coeffs[2] * self._feat_val(x, fc)
            )
            if ang != 0.0:
                qml.MultiRZ(theta=ang, wires=[a, b, c])

    def _apply_J_A_EC3(self, x: np.ndarray, layer: int) -> None:
        groups = self._ec3_edges(layer)
        F = x.shape[0]
        # red: ZZ with sum channel
        for (u, v) in groups["red"]:
            fu = self._feature_index(layer, u, F)
            fv = self._feature_index(layer, v, F)
            ce = self._sign_hash(0xA1, layer, min(u, v), max(u, v)) if self.use_micro_dither else 1
            scale = 1.0 + self.epsilon_edge * ce
            phi = self.gamma_pair * scale * (self._feat_val(x, fu) + self._feat_val(x, fv))
            if phi != 0.0:
                qml.IsingZZ(phi=phi, wires=[u, v])
        # blue: ZX via H on v, use sum channel
        for (u, v) in groups["blue"]:
            fu = self._feature_index(layer, u, F)
            fv = self._feature_index(layer, v, F)
            ce = self._sign_hash(0xB2, layer, min(u, v), max(u, v)) if self.use_micro_dither else 1
            scale = 1.0 + self.epsilon_edge * ce
            phi = self.gamma_pair * scale * (self._feat_val(x, fu) + self._feat_val(x, fv))
            if phi != 0.0:
                qml.Hadamard(wires=v)
                qml.IsingZZ(phi=phi, wires=[u, v])
                qml.Hadamard(wires=v)
        # green: XZ via H on u, use difference channel
        for (u, v) in groups["green"]:
            fu = self._feature_index(layer, u, F)
            fv = self._feature_index(layer, v, F)
            ce = self._sign_hash(0xC3, layer, min(u, v), max(u, v)) if self.use_micro_dither else 1
            scale = 1.0 + self.epsilon_edge * ce
            phi = self.gamma_pair * scale * (self._feat_val(x, fu) - self._feat_val(x, fv))
            if phi != 0.0:
                qml.Hadamard(wires=u)
                qml.IsingZZ(phi=phi, wires=[u, v])
                qml.Hadamard(wires=u)

    def _apply_E(self, x: np.ndarray, layer: int) -> None:
        F = x.shape[0]
        is_pass_A = (layer % 2 == 0)
        reverse = ((layer // 2) % 2 == 1)
        for j in range(self.n_qubits):
            idx = self._feature_index(layer, j, F)
            val = self._feat_val(x, idx)
            if val == 0.0:
                continue
            cz = self._sign_hash(0xD4, layer, j) if self.use_micro_dither else 1
            scale_z = 1.0 + self.epsilon_channel * cz
            if is_pass_A:
                # Pass A: RX then RZ (or reversed)
                if not reverse:
                    qml.RX(phi=self.alpha_singles * val, wires=j)
                    qml.RZ(phi=self.beta_phase * scale_z * val, wires=j)
                else:
                    qml.RZ(phi=self.beta_phase * scale_z * val, wires=j)
                    qml.RX(phi=self.alpha_singles * val, wires=j)
            else:
                # Pass B: RY then RZ (or reversed)
                if not reverse:
                    qml.RY(phi=self.alpha_singles * val, wires=j)
                    qml.RZ(phi=self.beta_phase * scale_z * val, wires=j)
                else:
                    qml.RZ(phi=self.beta_phase * scale_z * val, wires=j)
                    qml.RY(phi=self.alpha_singles * val, wires=j)

    # ---------------------------- main API ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Sanitize input shape
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.shape[0])
        L = self._layers_count(F)
        # Layered structure
        for ell in range(L):
            # H^⊗Q
            for j in range(self.n_qubits):
                qml.Hadamard(wires=j)
            # Mixing pre-block
            self._apply_M_layer(layer=ell)
            # Sparse triplet block
            self._apply_J3(x=x, layer=ell)
            # EC3 tri-channel pairwise couplings
            self._apply_J_A_EC3(x=x, layer=ell)
            # (Optional diagonal block D_ell omitted; identity)
            # Per-qubit encodings
            self._apply_E(x=x, layer=ell)
