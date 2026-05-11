import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import Optional, List, Tuple


class OWINFeatureMap(BaseFeatureMap):
    """OWIN: Orthogonal Window Interference Network (Fixing Window-Mean Compression)

    Windowed, overlapping, orthogonal local projections per qubit with alternating
    XY (iSWAP-style) and ZZ ring entanglers. Angles are strictly linear in the input.

    Args:
        n_qubits (int): number of qubits.
        window_size (int, optional): local window size s. Defaults to 8.
        redundancy (int, optional): target coverage repetitions r; layers are set to
            ceil(80 * r / (n_qubits * window_size)) if layers is None. Defaults to 2.
        layers (Optional[int], optional): number of encoding-entangling layers L. If None,
            computed from redundancy. Defaults to None.
        center_input (bool, optional): subtract 0.5 from inputs to reduce DC bias. Defaults to True.
        phi_xy (float, optional): strength of XY entangler (qml.IsingXY). Defaults to np.pi/2.
        phi_zz (float, optional): strength of ZZ entangler (qml.IsingZZ). Defaults to np.pi/6.
    """

    _INPUT_DIM: int = 80

    def __init__(
        self,
        n_qubits: int,
        window_size: int = 8,
        redundancy: int = 2,
        layers: Optional[int] = None,
        center_input: bool = True,
        phi_xy: float = float(np.pi / 2.0),
        phi_zz: float = float(np.pi / 6.0),
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.input_dim: int = OWINFeatureMap._INPUT_DIM
        self.window_size: int = int(window_size)
        self.redundancy: int = int(redundancy)
        self.center_input: bool = bool(center_input)
        self.phi_xy: float = float(phi_xy)
        self.phi_zz: float = float(phi_zz)

        # number of layers
        if layers is None:
            denom = max(1, self.n_qubits * max(1, self.window_size))
            self.layers: int = int(math.ceil(self.input_dim * self.redundancy / denom))
        else:
            self.layers: int = int(layers)

        # internal scheduling: circulant tiling parameters (fixed, not exposed)
        # choose overlapping strides; odd step_layer to avoid alignment, half-overlap per qubit
        self._step_qubit: int = max(1, self.window_size // 2)
        self._step_layer: int = max(1, self.window_size // 2 - 1)
        if self._step_layer % 2 == 0:
            self._step_layer += 1

        # precompute Hadamard patterns for local windows and the window schedule
        self._prepare_local_patterns()
        self._prepare_entangler_pairs()

    # --------------------- helpers ---------------------
    @staticmethod
    def _next_power_of_two(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]], dtype=float)
        if n & (n - 1) != 0:
            raise ValueError("Hadamard size must be a power of two.")
        H = np.array([[1.0]], dtype=float)
        m = 1
        while m < n:
            H = np.block([[H, H], [H, -H]])
            m <<= 1
        return H

    def _prepare_local_patterns(self) -> None:
        """Precompute window indices and local ±1 patterns for all (layer, qubit).
        We use rows from a Sylvester-Hadamard matrix of size nH >= window_size.
        Two distinct mid-frequency rows are selected and varied across (l, q).
        """
        D = self.input_dim
        Q = self.n_qubits
        L = self.layers
        s = self.window_size

        nH = OWINFeatureMap._next_power_of_two(max(2, s))
        H = OWINFeatureMap._hadamard(nH)  # shape (nH, nH)
        # candidates exclude DC row 0
        nonzero_rows = list(range(1, nH))
        base_p = max(1, nH // 2 - 1)
        base_q = max(1, (nH // 2 + 1) % nH)
        if base_q == 0:
            base_q = 1

        # allocate
        self._win_indices: List[List[List[int]]] = [[[] for _ in range(Q)] for _ in range(L)]
        self._p_signs: List[List[np.ndarray]] = [[None for _ in range(Q)] for _ in range(L)]  # type: ignore
        self._q_signs: List[List[np.ndarray]] = [[None for _ in range(Q)] for _ in range(L)]  # type: ignore

        for l in range(L):
            for q in range(Q):
                start = (l * self._step_layer + q * self._step_qubit) % D
                idxs = [(start + j) % D for j in range(s)]

                # choose row indices varying with (l, q), avoid collisions and DC row
                rp = nonzero_rows[(base_p + l + 2 * q) % (nH - 1)]
                rq = nonzero_rows[(base_q + 2 * l + q) % (nH - 1)]
                if rq == rp:
                    rq = nonzero_rows[(rq % (nH - 1))]

                # take first s entries of the chosen rows as local patterns
                p_row = H[rp, :s]
                q_row = H[rq, :s]
                # convert to ±1 signs; cast to int8 for compactness
                p_sign = np.where(p_row >= 0.0, 1.0, -1.0).astype(np.float64)
                q_sign = np.where(q_row >= 0.0, 1.0, -1.0).astype(np.float64)

                self._win_indices[l][q] = idxs
                self._p_signs[l][q] = p_sign
                self._q_signs[l][q] = q_sign

    def _prepare_entangler_pairs(self) -> None:
        Q = self.n_qubits
        if Q < 2:
            self._ring_pairs: List[Tuple[int, int]] = []
            return
        pairs = []
        for q in range(Q):
            a, b = q, (q + 1) % Q
            if a < b:
                pairs.append((a, b))
            else:
                pairs.append((b, a))
        # remove accidental duplicates
        self._ring_pairs = sorted(list(set(pairs)))

    # ---------------------- circuit ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create OWIN feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        D = self.input_dim
        Q = self.n_qubits
        L = self.layers
        s = self.window_size

        # preprocess input
        if self.center_input:
            x_proc = (x[:D] - 0.5).astype(float)
        else:
            x_proc = x[:D].astype(float)

        # layers: encode then entangle (alternating XY/ZZ)
        for l in range(L):
            # per-qubit encodings from local orthogonal window projections
            for q in range(Q):
                idxs = self._win_indices[l][q]
                p_sign = self._p_signs[l][q]
                q_sign = self._q_signs[l][q]

                # windowed signed sums
                xw = x_proc[idxs]
                sum_p = float(np.dot(p_sign, xw))
                sum_q = float(np.dot(q_sign, xw))

                theta_y = np.pi * (sum_p / float(s))
                theta_z = 2.0 * np.pi * (sum_q / float(s))

                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # alternating entanglers across depth
            if (l % 2) == 0:
                # even layers: ZZ ring
                phi = self.phi_zz
                for (a, b) in self._ring_pairs:
                    qml.IsingZZ(phi=phi, wires=[a, b])
            else:
                # odd layers: XY ring (iSWAP-style)
                phi = self.phi_xy
                for (a, b) in self._ring_pairs:
                    qml.IsingXY(phi=phi, wires=[a, b])
