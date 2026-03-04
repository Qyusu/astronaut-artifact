import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OptimizedCalibrationAlternatingFeatureMap(BaseFeatureMap):
    """Optimized Calibration Alternating Feature Map class.

    This feature map divides an 80-dimensional PCA-reduced MNIST input into 10 disjoint groups (each with 8 features).
    For each qubit, the aggregated sum of its assigned features is normalized using a pre‐calibrated factor to ensure that
    the resulting rotation angles fall within the device's ideal range. Fixed R_y and R_z rotations are then applied
    with angles computed as:
        θ^(l)_(q,α) = a^(l)_(q,α) * ( (sum of features in group G_q) / c_q ),   α ∈ {y, z},
    where c_q is the calibration normalization factor for qubit q. Following the rotations, an entanglement operation
    is applied which alternates its structure between layers: a ring topology is used in odd-numbered layers,
    and a balanced binary tree is used in even-numbered layers.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of layers in the feature map.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        calibration (np.ndarray): Calibration normalization factors for each qubit with shape (n_qubits,).
    """
    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 calibration: np.ndarray = None) -> None:
        """Initialize the Optimized Calibration Alternating Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the feature map. Defaults to 2.
            weight_y (np.ndarray, optional): Coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            calibration (np.ndarray, optional): Calibration normalization factors (c_q) for each qubit with shape (n_qubits,).
                                                Defaults to an array of ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers

        # Ensure the 80-dimensional input can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size: int = 80 // self.n_qubits  # Each group contains 8 features

        # Set default fixed coefficients if not provided
        if weight_y is None:
            self.weight_y: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_y.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z: np.ndarray = np.ones((self.layers, self.n_qubits))
        else:
            if weight_z.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z

        # Set default calibration normalization factors if not provided
        if calibration is None:
            self.calibration: np.ndarray = np.ones(self.n_qubits)
        else:
            if calibration.shape != (self.n_qubits,):
                raise ValueError("calibration must have shape (n_qubits,)")
            self.calibration = calibration

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Optimized Calibration Alternating Feature Map.
        
        The 80-dimensional input is split into 10 disjoint groups (each of size 8). For each layer:
          1. For each qubit, a normalized sum of the features in its group is computed by dividing by the calibration
             factor c_q.
          2. Fixed R_y and R_z rotations are applied to each qubit with rotation angles given by:
                 θ^(l)_(q,α) = a^(l)_(q,α) * (sum_{i in G_q} x_i / c_q),   α ∈ {y, z}.
          3. An entanglement block is applied:
             - Odd-numbered layers use a ring topology of CNOT gates.
             - Even-numbered layers use a balanced binary tree structure with CNOT gates.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Process each layer
        for layer in range(self.layers):
            # Apply local encoding via fixed rotations for each qubit
            for qubit in range(self.n_qubits):
                start_index: int = qubit * self.group_size
                end_index: int = (qubit + 1) * self.group_size
                group_sum: float = float(np.sum(x[start_index:end_index]))
                # Normalize the group sum using the calibration factor for qubit q
                normalized_sum: float = group_sum / self.calibration[qubit]

                # Compute rotation angles for R_y and R_z
                theta_y: float = float(self.weight_y[layer, qubit] * normalized_sum)
                theta_z: float = float(self.weight_z[layer, qubit] * normalized_sum)

                qml.RY(phi=theta_y, wires=[qubit])
                qml.RZ(phi=theta_z, wires=[qubit])
            
            # Apply entanglement based on the layer's parity
            effective_layer: int = layer + 1  # Convert to 1-indexed layer
            if effective_layer % 2 == 1:
                # Odd layer: ring topology entanglement
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Even layer: balanced binary tree entanglement
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    for i in range(0, len(leaves) - 1, 2):
                        control: int = leaves[i]
                        target: int = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves
