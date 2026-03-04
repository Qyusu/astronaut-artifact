import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
# New import for DCT transformation
from scipy.fftpack import dct


class EnhancedDCTFullConnectivityMapV2(BaseFeatureMap):
    """
    Enhanced DCT Full Connectivity Map v2 feature map.

    This feature map first applies a fixed 80×80 Discrete Cosine Transform (DCT) to the 80-dimensional input,
    and then normalizes the resulting frequency coefficients using a fixed normalization constant. The normalized
    coefficients are partitioned into disjoint groups, with each group assigned exclusively to one qubit.
    For each coefficient in a group, the encoding is achieved by sequentially applying an R_y rotation with an
    angle equal to (π/2) times the normalized coefficient, followed by an R_z rotation with an angle equal to
    (π/3) times the same normalized coefficient.

    After the data embedding, a local entanglement layer is applied using controlled‑Z (CZ) gates arranged in a
    cyclic ring (with the last qubit connected back to the first), followed by a global entanglement layer where
    every pair of qubits is coupled by a ControlledPhaseShift gate with a fixed phase of π/8. Finally, a Hadamard
    gate is applied to each qubit to mix the amplitudes and generate a balanced superposition.

    The overall circuit is given by:
      Φ(x) = ( ⊗_{j=1}^{n} H ) · U_all · U_ring · ( ⊗_{j=1}^{n} ∏_{k=1}^{group_size} [ R_y((π/2)*N*(DCT(x))_{index})
             followed by R_z((π/3)*N*(DCT(x))_{index}) ] ) |0⟩^{⊗n},
    where n is the number of qubits (ideally 10), group_size = 80/n, U_ring represents the local CZ entanglement, and
    U_all represents the global all-to-all entanglement with phase π/8.
    """

    def __init__(self, n_qubits: int, normalization_constant: float = 1.0, global_phase: float = np.pi/8) -> None:
        """Initialize the Enhanced DCT Full Connectivity Map v2 feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should ideally divide 80 (e.g., 10).
            normalization_constant (float, optional): A fixed normalization constant (e.g., the reciprocal of the maximum
                                                      DCT coefficient from training data) to stabilize rotation angles.
                                                      Defaults to 1.0.
            global_phase (float, optional): Fixed phase for the global, all-to-all entanglement layer using ControlledPhaseShift.
                                            Defaults to π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.normalization_constant: float = normalization_constant
        self.global_phase: float = global_phase
        self.total_features: int = 80
        
        # Compute the number of coefficients per qubit; must evenly divide total_features
        if self.total_features % self.n_qubits != 0:
            raise ValueError(f"Total features ({self.total_features}) is not divisible by the number of qubits ({self.n_qubits}).")
        self.group_size: int = self.total_features // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Enhanced DCT Full Connectivity Map v2 feature map.

        The circuit executes the following steps:
          1. Applies a fixed DCT transformation to the 80-dimensional input to extract frequency coefficients.
          2. Normalizes the DCT coefficients using a fixed normalization constant.
          3. Partitions the normalized coefficients into disjoint groups, each assigned to a distinct qubit.
          4. On each qubit, sequentially applies an R_y rotation with angle (π/2) · normalized_coefficient and an R_z rotation with angle (π/3) · normalized_coefficient.
          5. Applies a local entanglement layer using CZ gates in a cyclic ring (neighboring qubits are entangled).
          6. Applies a global entanglement layer using all-to-all ControlledPhaseShift gates with a fixed phase of π/8.
          7. Applies a Hadamard gate to every qubit for additional amplitude mixing.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values normalized to [0, 1].
        """
        # Validate input dimensions
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must have {self.total_features} dimensions.")

        # Step 1: Transform the input vector using the DCT
        dct_coefficients = dct(x, type=2, norm='ortho')

        # Step 2: Normalize the DCT coefficients
        normalized_coeff = self.normalization_constant * dct_coefficients

        # Step 3: Embed the features on each qubit
        # Divide the 80 coefficients into n_qubits groups, each of size group_size
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                coeff = normalized_coeff[idx]
                # Apply the R_y rotation with angle (π/2)*coeff
                qml.RY(phi=(np.pi/2) * coeff, wires=[qubit])
                # Immediately follow with an R_z rotation with angle (π/3)*coeff
                qml.RZ(phi=(np.pi/3) * coeff, wires=[qubit])

        # Step 4: Local entanglement layer - Apply CZ gates in a cyclic ring
        for qubit in range(self.n_qubits):
            qml.CZ(wires=[qubit, (qubit + 1) % self.n_qubits])

        # Step 5: Global entanglement layer - Apply all-to-all ControlledPhaseShift gates with fixed phase π/8
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, j])

        # Step 6: Final mixing layer - Apply a Hadamard gate on every qubit
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
