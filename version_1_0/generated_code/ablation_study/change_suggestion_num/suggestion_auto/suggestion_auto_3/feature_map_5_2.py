import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Streamlined Fully-Connected Overlap Map feature map.
    
    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit by assigning each qubit an
    overlapping window of features using a robust median-based statistic. The qubits are uniformly initialized via
    Hadamard gates. For each of L layers, every qubit applies a rotation block with a cyclic rotation order and fixed
    scaling factors (π/4 for RX, π for RY, and π/2 for RZ). Following the rotation block, a fully-connected
    entanglement layer is applied using CZ gates between every pair of qubits.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16) -> None:
        """
        Initialize the Streamlined Fully-Connected Overlap Map feature map.
        
        Args:
            n_qubits (int): Number of qubits (typically 10 for the simulator).
            reps (int, optional): Number of rotation/entanglement layers. Default is 3.
            window_size (int, optional): Size of the overlapping feature window. Default is 16.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Streamlined Fully-Connected Overlap Map.
        
        The circuit performs the following steps:
          1. Apply Hadamard gates to all qubits to prepare a uniform superposition.
          2. For each of the L layers:
             a. For each qubit, assign an overlapping window of features from the input vector based on a robust median.
             b. Select a cyclic rotation order. For example:
                - Layer 0: [RX, RY, RZ]
                - Layer 1: [RY, RZ, RX]
                - Layer 2: [RZ, RX, RY]
                (The pattern cycles if more than 3 layers are used.)
             c. Apply a rotation block on each qubit with rotations scaled as follows:
                - RX: (π/4) * median
                - RY: π * median
                - RZ: (π/2) * median
             d. Apply a fully-connected entanglement layer using CZ gates between every distinct pair of qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Step 1: Initialize qubits with Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Calculate stride for overlapping feature windows
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        # Define fixed scaling factors for the rotation gates
        scaling_factors = {'RX': np.pi / 4, 'RY': np.pi, 'RZ': np.pi / 2}

        # Define cyclic rotation orders for each layer
        rotation_orders = [
            [qml.RX, qml.RY, qml.RZ],  # Layer 0
            [qml.RY, qml.RZ, qml.RX],  # Layer 1
            [qml.RZ, qml.RX, qml.RY]   # Layer 2
        ]

        # Step 2: Apply L layers of rotation blocks and fully-connected entanglement
        for layer in range(self.reps):
            # Select rotation order for this layer (cycle through predefined orders)
            order = rotation_orders[layer % len(rotation_orders)]
            
            # For each qubit, compute a robust representative value from its overlapping feature window
            for qubit in range(self.n_qubits):
                start_idx = int(min(qubit * stride, self.feature_dim - self.window_size))
                end_idx = start_idx + self.window_size
                window = x[start_idx:end_idx]
                robust_val: float = float(np.median(window))
                
                # Apply the rotation block in the chosen order
                for gate in order:
                    if gate == qml.RX:
                        angle = scaling_factors['RX'] * robust_val
                    elif gate == qml.RY:
                        angle = scaling_factors['RY'] * robust_val
                    elif gate == qml.RZ:
                        angle = scaling_factors['RZ'] * robust_val
                    else:
                        angle = 0.0
                    gate(phi=angle, wires=[qubit])
            
            # Fully-connected entanglement: apply CZ gate between every distinct pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

        # Note: No measurement operations are included in this feature map circuit.
