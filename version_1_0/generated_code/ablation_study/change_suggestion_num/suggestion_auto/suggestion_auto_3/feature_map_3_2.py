import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Adaptive Fourier-Interleaved Fully-Connected Map Feature Map.

    This feature map first applies a fixed global Quantum Fourier Transform (QFT) to the initialized qubit state, 
    ensuring a uniformly mixed starting state. The 80-dimensional classical input is partitioned into overlapping windows 
    that are uniformly mapped to each of the qubits. In each of L layers (default L = 3), each qubit undergoes a rotation 
    block. The order of rotational gates alternates between layers, using the sequence {RY, RZ, RX} in even layers and 
    {RX, RY, RZ} in odd layers. In each rotation block the rotation angles are fixed (pi/4, pi, and pi/2 for the 
    first, second, and third rotations, respectively) and are scaled by a summary statistic (the mean) of the 
    corresponding overlapping window of the classical input. Interleaved with these local rotations are fully-connected 
    entanglement layers implemented via controlled-Z (CZ) gates connecting every pair of qubits. After all layers, a final 
    non-adaptive fully-connected entanglement operation is applied. 

    This construction yields a robust and reproducible feature map ideal for QSVM classification on NISQ devices.
    """

    def __init__(self, n_qubits: int, reps: int = 3, window_size: int = 16) -> None:
        """Initialize the Adaptive Fourier-Interleaved Fully-Connected Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            reps (int, optional): Number of circuit layers. Default is 3.
            window_size (int, optional): Size of the overlapping feature window for each qubit. Default is 16.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        
        # The classical input dimension (PCA-reduced to 80 features)
        self.feature_dim: int = 80
        
        # Compute the stride to uniformly partition the features into overlapping windows
        if self.n_qubits > 1:
            self.stride: int = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            self.stride = 0

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Fourier-Interleaved Fully-Connected Map feature map.
        
        The circuit applies the following sequence:
          1. A fixed global Quantum Fourier Transform (QFT) on all qubits.
          2. For each layer l in {1,...,L}:
               a. Each qubit j encodes an overlapping window of the 80-dimensional input, summarized here via its mean.
               b. A rotation block is applied to qubit j with an order that alternates between layers:
                  - Even layers: {RY, RZ, RX} with fixed rotation factors [pi/4, pi, pi/2].
                  - Odd layers:  {RX, RY, RZ} with the same fixed rotation factors in order.
               c. A fully-connected entanglement layer is then applied via CZ gates between every pair of qubits.
          3. A final fully-connected non-adaptive entanglement operation (U_FC) using CZ gates on every qubit pair.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Step 1: Apply the global Quantum Fourier Transform (QFT) to the initialized state
        qml.templates.QFT(wires=list(range(self.n_qubits)))
        
        # Fixed rotation angle factors for the rotation blocks
        fixed_factors = [np.pi / 4, np.pi, np.pi / 2]  
        
        # Step 2: Apply L layers of rotation blocks interleaved with fully-connected entanglement layers
        for layer in range(self.reps):
            # Determine the rotation order based on the layer index
            # Even layers: use order {RY, RZ, RX}
            # Odd  layers: use order {RX, RY, RZ}
            if layer % 2 == 0:
                rotation_order = ['ry', 'rz', 'rx']
            else:
                rotation_order = ['rx', 'ry', 'rz']
            
            # Process each qubit
            for qubit in range(self.n_qubits):
                # Determine the overlapping window indices for qubit 'j' based on the layer parity
                if layer % 2 == 0:
                    start = qubit * self.stride
                else:
                    # Interleaved offset for odd layers to enhance feature mixing
                    start = min(qubit * self.stride + self.window_size // 2, self.feature_dim - self.window_size)
                end = start + self.window_size
                
                # Compute a summary statistic for the window (using the mean of the features in the window)
                window_mean: float = float(np.mean(x[start:end]))
                
                # Apply the fixed rotation block for this qubit
                for idx, gate in enumerate(rotation_order):
                    angle: float = fixed_factors[idx] * window_mean
                    if gate == 'rx':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'ry':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'rz':
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Step 2.c: Fully-connected entanglement layer within this circuit layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
        
        # Step 3: Final non-adaptive fully-connected operation (U_FC)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])