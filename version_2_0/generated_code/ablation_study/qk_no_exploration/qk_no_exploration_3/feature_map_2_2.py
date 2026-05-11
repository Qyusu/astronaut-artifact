import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple
from math import gcd, sqrt


class BPCAXYv3FeatureMap(BaseFeatureMap):
    """BPC-AXY-v3: Robust Pair-Coverage with Coprime Row-Strides, Sum/Diff Linear Modes.

    Non-trainable, linear-in-x feature map. Single-qubit encoders are linear forms of x using
    orthogonal DCT rows with deterministic signs and permutations; two-qubit entanglers use
    alternated sum/difference linear modes tied to per-layer qubit-feature assignments.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers L_eff. Defaults to 40 (good for 10 qubits).
        s_phi (float, optional): single-qubit encoder scale. Defaults to pi/(4*sqrt(80)).
        s_gamma_diff (float, optional): two-qubit diff-mode scale. Defaults to pi/5.
        s_gamma_sum (float, optional): two-qubit sum-mode scale. Defaults to pi/6.
        enable_local_bias (bool, optional): add small local single-feature RZ on first qubit of pair.
            Defaults to True.
        s_local (Optional[float], optional): local bias scale. Defaults to s_phi/4 when None.
    """

    # Fixed design constants (not exposed as __init__ args)
    R: int = 80  # PCA dimensionality
    _stride_cycle_default: Tuple[int, int, int, int] = (3, 7, 11, 13)  # all coprime to 80
    _perm_shift_step: int = 3  # P_l = cyclic row shift by l*3
    _sign_block: int = 8       # D_l: flip sign every 8 rows (staggered with l)

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 40,
        s_phi: float = np.pi / (4.0 * sqrt(80.0)),
        s_gamma_diff: float = np.pi / 5.0,
        s_gamma_sum: float = np.pi / 6.0,
        enable_local_bias: bool = True,
        s_local: Optional[float] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = max(1, int(n_layers))
        self.s_phi: float = float(s_phi)
        self.s_gamma_diff: float = float(s_gamma_diff)
        self.s_gamma_sum: float = float(s_gamma_sum)
        self.enable_local_bias: bool = bool(enable_local_bias)
        self.s_local: float = float(s_phi / 4.0 if s_local is None else s_local)

        # Orthonormal DCT-II (R x R)
        self.C: np.ndarray = self._dct2_matrix(self.R)

        # Stride cycle (validated coprime to R)
        self.stride_cycle: List[int] = self._validate_stride_cycle(self._stride_cycle_default)

        # Precompute per-layer wire permutations for mixing
        self.wire_perms: List[List[int]] = self._precompute_wire_permutations(self.n_qubits)

    # ------------------------- helpers -------------------------
    def _dct2_matrix(self, R: int) -> np.ndarray:
        k = np.arange(R, dtype=float)
        r = np.arange(R, dtype=float)[:, None]
        C = np.sqrt(2.0 / R) * np.cos(np.pi * (k + 0.5) * r / R)
        C[0, :] = np.sqrt(1.0 / R)
        return C.astype(np.float64)

    def _validate_stride_cycle(self, strides: Tuple[int, ...]) -> List[int]:
        out: List[int] = []
        for s in strides:
            s = int(s)
            if s <= 0 or gcd(s, self.R) != 1:
                # deterministically find next coprime
                s = max(1, s)
                while gcd(s, self.R) != 1:
                    s += 1
            out.append(s)
        return out

    def _perm_and_sign(self, l: int) -> Tuple[np.ndarray, np.ndarray]:
        # P_l: cyclic shift by l*step
        shift = (l * self._perm_shift_step) % self.R
        perm = (np.arange(self.R, dtype=int) + shift) % self.R
        # D_l: sign flip blocks, staggered with layer
        idx = np.arange(self.R, dtype=int)
        flip = ((idx + l) // self._sign_block) % 2
        sign = np.where(flip == 0, 1.0, -1.0).astype(np.float64)
        return perm, sign

    def _row_for_qubit(self, l: int, q: int) -> int:
        # r_q(l,q) = (base_q + l * s_row(l)) mod R, base_q = q
        s_row = self.stride_cycle[l % len(self.stride_cycle)]
        return (q + l * s_row) % self.R

    def _brickwork_pairs(self, layer: int, n: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = 0 if (layer % 2 == 0) else 1
        for i in range(start, n - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _pauli_choice(self, l: int) -> str:
        return ("ZZ", "XX", "YY")[l % 3]

    def _layer_wire_perm(self, l: int, n: int) -> List[int]:
        base = np.arange(n, dtype=int)
        shift = (l + 1) % max(1, n)
        return np.roll(base, -shift).tolist()

    def _precompute_wire_permutations(self, n: int) -> List[List[int]]:
        perms: List[List[int]] = []
        for l in range(self.n_layers):
            perms.append(self._layer_wire_perm(l, n))
        return perms

    # ------------------------- feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        vx = np.asarray(x, dtype=np.float64).reshape(-1)
        if vx.size != self.R:
            raise ValueError(f"BPCAXYv3FeatureMap expects input of shape ({self.R},), got {vx.shape}")

        # Initial H^{\otimes n}
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

        # Precompute orthogonal projections: y = C @ x
        y = self.C @ vx  # shape (R,)

        # Layers
        for l in range(self.n_layers):
            perm, sign = self._perm_and_sign(l)

            # Single-qubit encoders: phi_{l,q} = s_phi * a_{l,r}^T x = s_phi * sign[r] * y[perm[r]]
            for q in range(self.n_qubits):
                r = self._row_for_qubit(l, q)
                angle_phi = self.s_phi * sign[r] * y[perm[r]]
                qml.RZ(phi=float(angle_phi), wires=q)

            # Two-qubit entanglers: alternate diff/sum per pair occurrence
            pairs = self._brickwork_pairs(layer=l, n=self.n_qubits)
            pauli = self._pauli_choice(l)
            inv_sqrt2 = 1.0 / sqrt(2.0)
            for k, (i, j) in enumerate(pairs):
                # Feature indices currently assigned to qubits (via r_q mapping)
                fi = self._row_for_qubit(l, i)
                fj = self._row_for_qubit(l, j)
                # Alternate linear mode
                if ((l + k) % 2) == 0:
                    gamma = self.s_gamma_diff * (vx[fi] - vx[fj]) * inv_sqrt2
                else:
                    gamma = self.s_gamma_sum * (vx[fi] + vx[fj]) * inv_sqrt2
                phi = 2.0 * float(gamma)  # Ising gates use exp(-i * phi/2 * P)
                if pauli == "ZZ":
                    qml.IsingZZ(phi=phi, wires=[i, j])
                elif pauli == "XX":
                    qml.IsingXX(phi=phi, wires=[i, j])
                else:
                    qml.IsingYY(phi=phi, wires=[i, j])

                # Optional local single-feature bias on first qubit of the pair
                if self.enable_local_bias:
                    qml.RZ(phi=float(self.s_local * vx[fi]), wires=i)

            # Lightweight mixing and deterministic wire permutation
            for w in range(self.n_qubits):
                qml.Hadamard(wires=w)
            if self.n_qubits >= 2:
                qml.Permute(permutation=self.wire_perms[l], wires=list(range(self.n_qubits)))
