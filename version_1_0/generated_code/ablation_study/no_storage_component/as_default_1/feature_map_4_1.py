import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

class OverlappingAxisAlternatingFeatureMap(BaseFeatureMap):
    """
    Overlapping Axis Alternating Feature Map.

    This feature map starts by applying Hadamard gates to all qubits to prepare an unbiased superposition.
    The input is assumed to be a pre-normalized PCA-reduced vector. It is encoded in a sliding window fashion
    across multiple layers with overlap. Specifically, the input features are mapped to layers using the
    function:
        f(j, i) = (j-1) * 8 + i
    where j (1-indexed) denotes the layer number and i (1-indexed) the qubit index within the layer.
    For example, the first layer (j = 1) uses features 1 to 10, the second layer (j = 2) uses features 9 to 18,
    thereby creating an overlap of 2 features between consecutive layers. The number of layers is set to 10 by
    default, which requires an input vector of length (10 - 1) * 8 + 10 = 82.

    In each layer, the rotation axis alternates based on the layer number:
      - Odd-numbered layers (j odd) perform R_y rotations.
      - Even-numbered layers (j even) perform R_x rotations.
    Each rotation is scaled by a fixed multiplier (default 2π) to fully exploit the period of the rotation gate.
    After applying the layer-specific rotations, full pairwise entanglement is introduced via controlled-Z (CZ) gates
    between every pair of qubits.

    Formula (using 1-indexed notation):
      U(x) = (⊗₍q=1₎¹⁰ H_q) ∏₍j=1₎¹⁰ \Big( (∏₍i=1₎¹⁰ R_(axis(j))(2π * x_{(j-1)*8+i})) · (∏₍q<r₎ CZ_{q,r}) \Big)
    where
      axis(j) = { y if j is odd,
                  x if j is even }.

    Note:
      With the default parameters (10 qubits and 10 layers), the input vector must have length 82.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 10, rotation_multiplier: float = 2 * np.pi) -> None:
        """
        Initialize the Overlapping Axis Alternating Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Defaults to 10.
            rotation_multiplier (float, optional): Scaling factor for the rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Overlapping Axis Alternating Feature Map.

        The input vector x is expected to be pre-normalized and arranged as a sliding window of features
        across layers. The mapping function f(j, i) = (j-1)*8 + i determines the index in x for the i-th
        qubit in the j-th layer (with 1-indexing). For a circuit with n_qubits qubits and a given number of layers,
        the expected length of x is: expected_length = (layers - 1) * 8 + n_qubits.

        For each layer, the rotation axis used alternates:
          - If the layer number is odd (j odd), apply an R_y rotation.
          - If the layer number is even (j even), apply an R_x rotation.
        After applying the rotations for the layer, full pairwise entanglement is introduced by applying CZ gates
        between every pair of qubits.

        Args:
            x (np.ndarray): Input data array. Its length must equal (layers - 1) * 8 + n_qubits.
        """
        expected_length: int = (self.layers - 1) * 8 + self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data must be of length {expected_length}, but got {x.shape[0]}.")

        # Step 1: Apply Hadamard gates to all qubits to create an unbiased superposition
        for wire in range(self.n_qubits):
            qml.Hadamard(wires=wire)

        # Step 2: Process each layer using a sliding window with overlap
        # In our implementation, we use 0-indexing. For layer j (0-indexed), the corresponding 1-indexed layer is (j+1).
        # The mapping function becomes: index = j * 8 + i, where i = 0, ..., n_qubits-1
        for j in range(self.layers):
            for i in range(self.n_qubits):
                idx = j * 8 + i
                if idx >= len(x):
                    continue
                angle: float = self.rotation_multiplier * x[idx]
                # Determine the rotation axis based on layer number (1-indexed): odd -> R_y, even -> R_x
                if (j + 1) % 2 == 1:
                    qml.RY(angle, wires=i)
                else:
                    qml.RX(angle, wires=i)

            # Apply full pairwise entanglement using CZ gates between every pair of qubits
            for q in range(self.n_qubits - 1):
                for r in range(q + 1, self.n_qubits):
                    qml.CZ(wires=[q, r])