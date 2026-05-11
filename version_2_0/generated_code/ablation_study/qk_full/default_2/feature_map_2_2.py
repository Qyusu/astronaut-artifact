import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class PHLSFD3PQFMV3(BaseFeatureMap):
    """PHLS-FD3P-QFM v3 — Robust Paley–Hadamard Single-Head with Quantified Dithering

    Device-agnostic single-head quantum feature map with fixed dithering, three-pattern
    entanglers, and deterministic per-layer permutations. The mapping is independent
    of the number of qubits Q and packs rotations into layers of up to 2Q slots.

    Args:
        n_qubits (int): total device qubits (all used as work qubits).
        f (int, optional): number of PCA features used per slot (sparsity). Default: 5.
        extra_layers (int, optional): additional layers beyond ceil(80/(2Q)). Default: 1.
        dither_mode (str, optional): 'A' for two-value {pi, pi/sqrt(2)} and {pi/2, 3pi/5};
            'E' for three-value gamma {pi, pi*phi, pi/sqrt(2)} with phi=(1+sqrt(5))/2.
            Default: 'A'.
        theta_clip (float, optional): hard clip for rotation magnitudes (radians). Default: 0.9.
        angle_scale (float, optional): global multiplicative factor for all angles. Default: 1.0.
        use_permutation (bool, optional): enable deterministic per-layer wire permutations. Default: True.
        use_entangler (bool, optional): enable CZ entanglers each layer. Default: True.

    Notes:
        - Input x must be a 1D numpy array of shape (80,) with values in [0,1].
        - No measurements are performed in this feature map.
    """

    def __init__(
        self,
        n_qubits: int,
        f: int = 5,
        extra_layers: int = 1,
        dither_mode: str = "A",
        theta_clip: float = 0.9,
        angle_scale: float = 1.0,
        use_permutation: bool = True,
        use_entangler: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.f: int = int(max(1, f))
        self.extra_layers: int = int(max(0, extra_layers))
        self.dither_mode: str = dither_mode.upper() if dither_mode else "A"
        self.theta_clip: float = float(theta_clip)
        self.angle_scale: float = float(angle_scale)
        self.use_permutation: bool = bool(use_permutation)
        self.use_entangler: bool = bool(use_entangler)

        # constants
        self._N_FEATURES: int = 80
        self._H_ORDER: int = 128

        # deterministic Paley-style Sylvester Hadamard and pruning to 80 columns
        H128 = self._build_hadamard(self._H_ORDER)  # entries in {+1,-1}
        D = self._paley_row_signs(self._H_ORDER)    # diag signs for rows
        H128 = (D[:, None] * H128)
        cols = self._pruned_columns(self._H_ORDER, self._N_FEATURES)
        F = H128[:, cols].astype(float) / math.sqrt(self._N_FEATURES)
        self._F: np.ndarray = F  # shape (128, 80)

        # precompute sparse index sets for z/x per row (deterministic, coverage-spreading)
        self._idx_z, self._idx_x = self._make_sparse_index_sets(self._N_FEATURES, self._H_ORDER, self.f)

        # dithering sequences (per-layer coefficients)
        self._gamma_seq, self._eta_seq = self._make_dither_sequences(self.dither_mode)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data decomposed into 80 PCA features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self._N_FEATURES:
            raise ValueError(f"x must have shape ({self._N_FEATURES},), got {x.shape}.")

        wires = list(range(self.n_qubits))
        Q = len(wires)
        if Q == 0:
            return

        # baseline layers to cover 80 rows once with 2Q slots per layer
        L_base = math.ceil(self._N_FEATURES / max(1, 2 * Q))
        L = L_base + self.extra_layers

        # input layer: create superposition
        for w in wires:
            qml.Hadamard(wires=w)

        # layer loop
        for layer in range(L):
            # per-qubit uploads: one Z and one X rotation per layer
            for qpos, w in enumerate(wires):
                # map slots to row indices (cyclic over 80)
                row_z = (layer * 2 * Q + qpos) % self._H_ORDER
                row_x = (layer * 2 * Q + qpos + Q) % self._H_ORDER

                # compute angles with dithers
                gamma_l = self._gamma_seq[layer % len(self._gamma_seq)]
                eta_l = self._eta_seq[layer % len(self._eta_seq)]

                theta_z = self._slot_angle(x=x, row=row_z, idxs=self._idx_z[row_z], coeff=gamma_l)
                theta_x = self._slot_angle(x=x, row=row_x, idxs=self._idx_x[row_x], coeff=eta_l)

                if theta_z != 0.0:
                    qml.RZ(phi=theta_z, wires=w)
                if theta_x != 0.0:
                    qml.RX(phi=theta_x, wires=w)

            # CZ entangler with 3-pattern cycle
            if self.use_entangler:
                self._apply_entangler(layer=layer, wires=wires)

            # deterministic permutation per layer
            if self.use_permutation and Q > 1:
                self._apply_permutation(layer=layer, wires=wires)

    # ------------------------- helpers -------------------------
    def _slot_angle(self, x: np.ndarray, row: int, idxs: np.ndarray, coeff: float) -> float:
        v = self._F[row, :]  # length-80 row with entries in {+/-1}/sqrt(80)
        s = float(np.dot(v[idxs], x[idxs]))
        theta = (coeff * self.angle_scale) * (s / math.sqrt(max(1, len(idxs))))
        # clip for robustness
        if theta > self.theta_clip:
            theta = self.theta_clip
        elif theta < -self.theta_clip:
            theta = -self.theta_clip
        return float(theta)

    def _apply_entangler(self, layer: int, wires: List[int]) -> None:
        Q = len(wires)
        if Q < 2:
            return
        patt = layer % 3
        if patt == 0:
            # ring (chord 1)
            for i in range(Q):
                a, b = wires[i], wires[(i + 1) % Q]
                qml.CZ(wires=[a, b])
        elif patt == 1:
            # distance-2
            for i in range(Q):
                a, b = wires[i], wires[(i + 2) % Q]
                qml.CZ(wires=[a, b])
        else:
            # coprime chord d
            d = self._coprime_chord(Q)
            for i in range(Q):
                a, b = wires[i], wires[(i + d) % Q]
                qml.CZ(wires=[a, b])

    def _apply_permutation(self, layer: int, wires: List[int]) -> None:
        Q = len(wires)
        if Q <= 1:
            return
        s1, s2 = self._coprime_strides(Q)
        stride = s1 if (layer % 2 == 0) else s2
        permuted = [wires[(stride * i) % Q] for i in range(Q)]
        qml.Permute(permutation=permuted, wires=wires)

    # --------------------- deterministic banks ---------------------
    @staticmethod
    def _build_hadamard(n: int) -> np.ndarray:
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float)
        m = 2
        while m < n:
            H = np.kron(H, np.array([[1.0, 1.0], [1.0, -1.0]], dtype=float))
            m *= 2
        return H

    @staticmethod
    def _paley_row_signs(n: int) -> np.ndarray:
        # Deterministic sign pattern via Legendre symbol modulo a prime p > n
        p = 131  # prime > 128
        signs = []
        for i in range(n):
            val = pow(i + 1, (p - 1) // 2, p)
            s = 1.0 if val == 1 else -1.0
            signs.append(s)
        return np.array(signs, dtype=float)

    @staticmethod
    def _pruned_columns(n: int, m: int) -> np.ndarray:
        # Deterministic spread using arithmetic progression with coprime step
        step = 17  # coprime with 128
        cols = []
        seen = set()
        k = 0
        while len(cols) < m:
            c = (k * step) % n
            if c not in seen:
                cols.append(c)
                seen.add(c)
            k += 1
        return np.array(cols, dtype=int)

    @staticmethod
    def _make_sparse_index_sets(M: int, R: int, f: int) -> Tuple[np.ndarray, np.ndarray]:
        f_eff = max(1, f)
        idx_z = np.zeros((R, f_eff), dtype=int)
        idx_x = np.zeros((R, f_eff), dtype=int)
        for r in range(R):
            base_z = (7 * r + 11) % M
            base_x = (11 * r + 23) % M
            step_z = 13
            step_x = 17
            for t in range(f_eff):
                idx_z[r, t] = (base_z + t * step_z) % M
                idx_x[r, t] = (base_x + t * step_x) % M
        return idx_z, idx_x

    @staticmethod
    def _make_dither_sequences(mode: str) -> Tuple[List[float], List[float]]:
        if mode == "E":
            phi = (1.0 + math.sqrt(5.0)) / 2.0
            gamma_seq = [math.pi, math.pi * phi, math.pi / math.sqrt(2.0)]
            eta_seq = [math.pi / 2.0, 3.0 * math.pi / 5.0]
        else:
            gamma_seq = [math.pi, math.pi / math.sqrt(2.0)]
            eta_seq = [math.pi / 2.0, 3.0 * math.pi / 5.0]
        return gamma_seq, eta_seq

    @staticmethod
    def _coprime_chord(Q: int) -> int:
        if Q <= 3:
            return 1
        d = max(3, Q // 3)
        if d >= Q:
            d = Q - 1
        # adjust to be coprime with Q and not equal to 1 or 2
        while d in (1, 2) or math.gcd(d, Q) != 1:
            d = d + 1 if d + 1 < Q else 3
        return d

    @staticmethod
    def _coprime_strides(Q: int) -> Tuple[int, int]:
        # find two small coprime strides with Q, >1
        s_list = []
        s = 2
        while len(s_list) < 2 and s < 2 * Q + 5:
            if math.gcd(s, Q) == 1:
                s_list.append(s)
            s += 1
        if len(s_list) < 2:
            s_list = [2, 3] if Q % 2 != 0 else [3, 5]
        return s_list[0], s_list[1]
