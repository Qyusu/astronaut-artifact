import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Mixed Axis Terminal Feature Map.

    This feature map encodes an 80-dimensional normalized input (obtained via PCA) into a quantum state for a 10-qubit system.
    The encoding is performed in 8 sequential layers (blocks of 10 features each):
      - Layers 1, 2, 3, 5, 6, and 7: Each qubit undergoes an R_y rotation with an angle of π * x, followed by a chain of CNOT gates
        (connecting qubit 0→1, 1→2, …, 8→9) to enforce global entanglement.
      - Layer 4: Each qubit undergoes an R_x rotation with an angle of (π/2) * x, followed by the same chain of CNOT gates.
      - Layer 8: Each qubit undergoes an R_z rotation with an angle of (π/3) * x as a terminal orthogonal transformation, followed by
        the CNOT chain.

    The overall unitary operation is given by:
        |Φ(x)⟩ = (∏_{j=1}^{8} U^(j)) |0⟩^(⊗10),
    where for layers j ∈ {1,2,3,5,6,7}:
        U^(j) = (∏_{i=1}^{10} R_y(π · x_[10*(j-1)+i])) (∏_{i=1}^{9} CNOT(i, i+1)),
    for layer j = 4:
        U^(4) = (∏_{i=1}^{10} R_x((π/2) · x_[10*(4-1)+i])) (∏_{i=1}^{9} CNOT(i, i+1)),
    and for layer j = 8:
        U^(8) = (∏_{i=1}^{10} R_z((π/3) · x_[10*(8-1)+i])) (∏_{i=1}^{9} CNOT(i, i+1)).

    Note:
      - This implementation uses fixed, linear encodings with non-trainable parameters, ideal for quantum kernel methods on NISQ devices.
      - Although the design can be generalized to any number of qubits, the current configuration is tailored to a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, num_layers: int = 8,
                 rotation_scale_Ry: float = np.pi,
                 rotation_scale_Rx: float = np.pi / 2,
                 rotation_scale_Rz: float = np.pi / 3) -> None:
        """Initialize the Mixed Axis Terminal Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input and 8 layers, n_qubits should be 10.
            num_layers (int, optional): Total number of layers. Default is 8.
            rotation_scale_Ry (float, optional): Scaling factor for R_y rotations (default: π).
            rotation_scale_Rx (float, optional): Scaling factor for R_x rotations (default: π/2).
            rotation_scale_Rz (float, optional): Scaling factor for R_z rotations (default: π/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.rotation_scale_Ry: float = rotation_scale_Ry
        self.rotation_scale_Rx: float = rotation_scale_Rx
        self.rotation_scale_Rz: float = rotation_scale_Rz
        # Total number of features is n_qubits per layer times the number of layers
        self.total_features: int = self.n_qubits * self.num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Mixed Axis Terminal Feature Map.

        The circuit is constructed by dividing the input vector into 8 blocks of 10 features each (for a 10-qubit system).
        The rotations and entanglement operations per block are as follows:
          - Blocks 1, 2, 3, 5, 6, and 7: Apply an R_y rotation on each qubit with angle = π * feature_value, then a chain of CNOT gates.
          - Block 4: Apply an R_x rotation on each qubit with angle = (π/2) * feature_value, then a chain of CNOT gates.
          - Block 8: Apply an R_z rotation on each qubit with angle = (π/3) * feature_value, then a chain of CNOT gates.

        Args:
            x (np.ndarray): Input feature vector with shape (total_features,), where total_features = num_layers * n_qubits.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)}.")

        for layer in range(self.num_layers):
            # Determine the start and end indices for this layer's features
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]

            # Determine which rotation to use based on the layer number (1-indexed):
            # Layers 1,2,3,5,6,7 use R_y; Layer 4 uses R_x; Layer 8 uses R_z
            if (layer + 1) == 4:
                # Use R_x rotations with scaling factor π/2
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Rx * feature_block[qubit]
                    qml.RX(phi=angle, wires=qubit)
            elif (layer + 1) == 8:
                # Use R_z rotations with scaling factor π/3
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Rz * feature_block[qubit]
                    qml.RZ(phi=angle, wires=qubit)
            else:
                # Use R_y rotations with scaling factor π
                for qubit in range(self.n_qubits):
                    angle = self.rotation_scale_Ry * feature_block[qubit]
                    qml.RY(phi=angle, wires=qubit)

            # Apply a chain of CNOT gates for entanglement: from qubit 0 to 1, 1 to 2, ..., (n_qubits-2) to (n_qubits-1)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
