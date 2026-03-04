import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Adaptive Covariance-Guided Reoriented Map feature map.

    This feature map processes an 80-dimensional input using robust, median-based covariance analysis to define overlapping
    feature windows for qubit assignment. The circuit starts by uniformly initializing all qubits via Hadamard gates, and
    then applies a fixed PCA-derived reorientation unitary to align the quantum state with the principal directions of the
    classical feature space.

    In each of L layers (default L=3), the following operations are performed:
      - A rotation block: For every qubit, an overlapping window of input features is selected, and a median value is computed
        as a robust representative of that window. This value is then encoded via non-trainable single-qubit rotations with fixed
        scaling factors: π/3 for RX, π for RY, and π/2 for RZ. The rotation order cycles across layers (e.g., [RX, RY, RZ] in even
        layers and [RZ, RY, RX] in odd layers) to counteract systematic biases.
      - A hybrid entanglement layer: Implements nearest-neighbor controlled-Z (CZ) gates across contiguous qubits, supplemented by a
        selective long-range CZ coupling (between the first and last qubits) to capture global correlations.

    The overall circuit implements the transformation:
      Φ(x) = (∏ₗ₌₁ᴸ U_Hybrid^(ℓ) [ ⨂_{j=1}^{10} ∏_{k∈O_j} R_{π^(ℓ)}(scaling * x_k) ]) U_PCA H^(⊗10)|0⟩^(⊗10),
    where U_PCA is the fixed PCA-derived reorientation unitary and U_Hybrid^(ℓ) denotes the hybrid entanglement at layer ℓ.
    """
    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16, pca_unitary: np.ndarray = None) -> None:
        """
        Initialize the Adaptive Covariance-Guided Reoriented Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            reps (int, optional): Number of layers (L) in the feature map. Default is 3.
            window_size (int, optional): Size of the overlapping feature window assigned to each qubit. Default is 16.
            pca_unitary (np.ndarray, optional): A fixed PCA-derived reorientation unitary. 
                If None, defaults to the identity matrix of dimension 2^(n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80

        # Use provided PCA unitary or default to identity
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Covariance-Guided Reoriented Map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Step 1: Initialize all qubits in a uniform superposition using Hadamard gates
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Apply the fixed PCA-derived reorientation unitary to align the quantum state with classical principal directions
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))
        
        # Calculate the stride for overlapping window assignment
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0
        
        # Fixed scaling factors for the rotation gates
        scaling_factors = {
            'RX': np.pi / 3,
            'RY': np.pi,
            'RZ': np.pi / 2
        }
        
        # Loop over L layers
        for layer in range(self.reps):
            # Determine the rotation order: alternate between layers to mitigate biases
            if layer % 2 == 0:
                rotation_order = [qml.RX, qml.RY, qml.RZ]
            else:
                rotation_order = [qml.RZ, qml.RY, qml.RX]
            
            # Rotation block: apply rotations to each qubit based on its overlapping feature window
            for qubit in range(self.n_qubits):
                # Compute the window indices with a layer-dependent offset to vary selection
                start_idx = min(qubit * stride + layer, self.feature_dim - self.window_size)
                end_idx = start_idx + self.window_size
                window = x[start_idx:end_idx]
                
                # Robust median-based selection from the window
                median_val = float(np.median(window))
                
                # Apply the rotations in the selected cyclic order
                for gate in rotation_order:
                    if gate == qml.RX:
                        angle = scaling_factors['RX'] * median_val
                    elif gate == qml.RY:
                        angle = scaling_factors['RY'] * median_val
                    elif gate == qml.RZ:
                        angle = scaling_factors['RZ'] * median_val
                    else:
                        angle = 0.0
                    gate(phi=angle, wires=[qubit])
            
            # Hybrid entanglement layer
            # (i) Nearest-neighbor entanglement using controlled-Z gates
            for i in range(self.n_qubits - 1):
                qml.CZ(wires=[i, i + 1])
            
            # (ii) Selective long-range coupling to capture global correlations (e.g., between first and last qubits)
            qml.CZ(wires=[0, self.n_qubits - 1])
        
        # End of feature map circuit (no measurement operations are included).