import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, List, Tuple
import pennylane as qml


class SAASKFeatureMap(BaseFeatureMap):
    """SAASK: Symmetry-Averaged Ancilla Superposition Kernel.

    Coherently averages K symmetry-transformed encodings using an ancilla register.
    Each branch k encodes W_k x with a fixed linear map via per-qubit RY/RZ and a
    ZZ-ring entangler. Defaults are tuned for n_qubits=10.

    Args:
        n_qubits (int): total wires = data_qubits + ancilla_qubits
        K (Optional[int], optional): number of symmetry branches (power of two preferred).
            If None, choose the largest K in {4,2,1} that leaves >=2 data qubits.
        delta (float, optional): small rotation angle (rad) for Givens blocks in W_k. Default 0.22.
        layers (Optional[int], optional): reuploading layers L. If None, set by coverage rule 2*Q*L >= 80*r.
        repetition (int, optional): target coverage multiplier r in coverage rule. Default 2.
        encode_scale_y (float, optional): RY scale before multiplying by π. Default 1.0.
        encode_scale_z (float, optional): RZ scale before multiplying by 2π. Default 1.0.
        entangler_angle (float, optional): ζ; ZZ ring uses phi=2ζ in IsingZZ. Default π/4.
        center_data (bool, optional): use x-0.5 to reduce DC bias. Default True.
        col_shift_v (int, optional): column roll for v-rows versus w-rows. Default 17.
    """

    FEATURE_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        K: Optional[int] = None,
        delta: float = 0.22,
        layers: Optional[int] = None,
        repetition: int = 2,
        encode_scale_y: float = 1.0,
        encode_scale_z: float = 1.0,
        entangler_angle: float = math.pi / 4,
        center_data: bool = True,
        col_shift_v: int = 17,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # Basic settings
        self.n_qubits: int = n_qubits
        self.delta: float = float(delta)
        self.repetition: int = max(1, int(repetition))
        self.encode_scale_y: float = float(encode_scale_y)
        self.encode_scale_z: float = float(encode_scale_z)
        self.entangler_angle: float = float(entangler_angle)
        self.center_data: bool = bool(center_data)
        self.col_shift_v: int = int(col_shift_v) % self.FEATURE_DIM

        # Choose K (power-of-two preference) subject to wire budget
        self.K, self.ancilla_qubits, self.data_qubits = self._choose_K(K_in=K, n_qubits=n_qubits)

        # Coverage-based layers: 2 * Q * L >= 80 * r (two projections per qubit per layer: RY and RZ)
        if layers is None:
            denom = max(1, 2 * self.data_qubits)
            self.layers: int = max(1, math.ceil(self.FEATURE_DIM * self.repetition / denom))
        else:
            self.layers: int = max(1, int(layers))

        # Precompute linear codebooks for projections (Hadamard-like rows)
        rows_needed = self.layers * max(1, self.data_qubits)
        self._rows_w: np.ndarray = self._build_codebook_rows(rows_needed=rows_needed, feature_dim=self.FEATURE_DIM)
        # v-rows are a column-rolled variant to diversify
        self._rows_v: np.ndarray = np.roll(self._rows_w, shift=self.col_shift_v, axis=1)

        # Precompute ZZ entangler parameter for IsingZZ
        self._phi_zz: float = 2.0 * self.entangler_angle

        # Define ancilla and data wire sets
        self._anc_wires: List[int] = list(range(self.data_qubits, self.data_qubits + self.ancilla_qubits))
        self._data_wires: List[int] = list(range(self.data_qubits))

        # Initialize ancilla superposition pattern bitstrings
        self._branch_bits: List[List[bool]] = self._build_branch_bits(self.K, self.ancilla_qubits)

        # Prepare symmetry transform descriptors for W_k (offset, sign)
        self._sym_transforms: List[Tuple[int, int]] = self._build_symmetry_transforms(self.K)

    # ----------------------------- helpers ---------------------------------
    def _choose_K(self, K_in: Optional[int], n_qubits: int) -> Tuple[int, int, int]:
        # Prefer powers of two for clean |+> superpositions
        preferred = [4, 2, 1]
        if K_in is not None:
            # snap to nearest power of two not exceeding K_in
            cand = 1 << int(math.floor(math.log2(max(1, K_in))))
            preferred = [cand] + [k for k in preferred if k != cand]
        for K in preferred:
            anc = 0 if K <= 1 else int(math.ceil(math.log2(K)))
            data = n_qubits - anc
            if data >= 2:
                return K, anc, data
        # Fallbacks for tiny devices
        for K in [2, 1]:
            anc = 0 if K <= 1 else int(math.ceil(math.log2(K)))
            data = n_qubits - anc
            if data >= 1:
                return K, anc, data
        # If even 1 data qubit not possible, collapse to K=1 and 0 data qubits (no-op encoding)
        return 1, 0, max(0, n_qubits)

    def _build_codebook_rows(self, rows_needed: int, feature_dim: int) -> np.ndarray:
        # Sylvester-Hadamard of order N >= feature_dim, truncate columns, normalize
        N = 1 << int(math.ceil(math.log2(max(1, feature_dim))))
        H = np.array([[1]], dtype=np.int8)
        while H.shape[0] < N:
            H = np.block([[H, H], [H, -H]])
        idx = np.arange(rows_needed) % N
        W = H[idx, :feature_dim].astype(np.float64)
        W /= math.sqrt(feature_dim)
        return W  # (rows_needed, feature_dim)

    def _build_branch_bits(self, K: int, anc_qubits: int) -> List[List[bool]]:
        bits = []
        for k in range(K):
            b = [(k >> i) & 1 for i in range(anc_qubits)]  # little-endian mapping to self._anc_wires order
            bits.append([bool(x) for x in b])
        return bits

    def _build_symmetry_transforms(self, K: int) -> List[Tuple[int, int]]:
        # Generate (offset, sign) pairs cycling through offsets in {0,1} and signs in {+1,-1}
        pairs: List[Tuple[int, int]] = []
        choices = [(0, +1), (0, -1), (1, +1), (1, -1)]
        for i in range(K):
            pairs.append(choices[i % len(choices)])
        return pairs

    def _apply_transform(self, x: np.ndarray, offset: int, sign: int) -> np.ndarray:
        # Apply block-diagonal Givens rotations to adjacent pairs with a given offset and sign
        if self.delta == 0.0 or sign == 0:
            return x.copy()
        y = x.copy()
        c = math.cos(sign * self.delta)
        s = math.sin(sign * self.delta)
        start = offset % 2  # ensure 0 or 1
        i = start
        while i + 1 < self.FEATURE_DIM:
            xi = y[i]
            xj = y[i + 1]
            # [yi, yj]^T = R * [xi, xj]^T with R=[[c,-s],[s,c]]
            yi = c * xi - s * xj
            yj = s * xi + c * xj
            y[i] = yi
            y[i + 1] = yj
            i += 2
        return y

    def _entangle_ring(self) -> None:
        if self.data_qubits < 2:
            return
        for q in range(self.data_qubits):
            i = q
            j = (q + 1) % self.data_qubits
            qml.IsingZZ(phi=self._phi_zz, wires=[i, j])

    # --------------------------- main circuit -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the SAASK feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input length 80
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] < self.FEATURE_DIM:
            x = np.pad(x, (0, self.FEATURE_DIM - x.shape[0]), mode="constant", constant_values=0.0)
        elif x.shape[0] > self.FEATURE_DIM:
            x = x[: self.FEATURE_DIM]
        x_eff = x - 0.5 if self.center_data else x

        # Ancilla superposition over K branches (if any ancilla wires)
        if self.ancilla_qubits > 0:
            for w in self._anc_wires:
                qml.Hadamard(wires=w)

        # Precompute indices helpers
        Q = self.data_qubits
        if Q == 0:
            return  # nothing to encode on data wires

        # For each symmetry branch, compute angles and apply controlled encoding
        for k in range(self.K):
            offset, sign = self._sym_transforms[k]
            yk = self._apply_transform(x_eff, offset=offset, sign=sign)

            # Collect angles per layer and qubit
            thetas_y = []  # RY
            thetas_z = []  # RZ
            for l in range(self.layers):
                row_base = l * Q
                # vectors of length Q
                v_rows = self._rows_v[row_base : row_base + Q]
                w_rows = self._rows_w[row_base : row_base + Q]
                # projections
                ry_layer = math.pi * self.encode_scale_y * (v_rows @ yk)
                rz_layer = 2.0 * math.pi * self.encode_scale_z * (w_rows @ yk)
                thetas_y.append(ry_layer)
                thetas_z.append(rz_layer)

            def branch_block() -> None:
                for l in range(self.layers):
                    # Per-qubit encoders
                    for q in range(Q):
                        qml.RY(phi=float(thetas_y[l][q]), wires=q)
                        qml.RZ(phi=float(thetas_z[l][q]), wires=q)
                    # Fixed entangler
                    self._entangle_ring()

            if self.ancilla_qubits > 0 and self.K > 1:
                ctrl_vals = self._branch_bits[k]
                qml.ctrl(op=branch_block, control=self._anc_wires, control_values=ctrl_vals)()
            else:
                branch_block()
