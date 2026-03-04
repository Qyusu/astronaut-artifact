import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Multi-Layer Disjoint Block Encoding with Enhanced Granular Calibration and Repeated Cyclic Entanglement Feature Map.

    This feature map divides an 80-dimensional input into 10 non-overlapping blocks (each of size 8 features), so that each qubit
    receives a dedicated block of features. For each qubit, the features are encoded sequentially using a fixed gate order:
    first an RY rotation (with angle scaled by a per-qubit factor α) followed by an RZ rotation (with angle scaled by a per-qubit factor β).
    These scaling factors are determined offline using robust statistical measures. After the local encoding,
    a cyclic ring entanglement layer is applied via a series of CNOT gates connecting neighboring qubits in a closed loop.
    This entire sequence is repeated for multiple layers to facilitate hierarchical feature refinement.
    
    The overall circuit implements:

        |Φ(x)⟩ = (∏_{l=1}^{L} U_ring ⨂_{i=1}^{10} ∏_{j=1}^{8} [ RY(α_i * x_{8(i-1)+j}) RZ(β_i * x_{8(i-1)+j}) ]) |0⟩^{⊗10},

    where U_ring represents the cyclic ring entanglement operator applied after encoding each layer.
    """

    def __init__(self, n_qubits: int, n_layers: int = 2, alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Multi-Layer Disjoint Block Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should evenly divide 80 (e.g., 10).
            n_layers (int, optional): Number of layers of encoding and entanglement. Defaults to 2.
            alpha_vals (list, optional): List of scaling factors for RY rotations per qubit. Defaults to [1.0]*n_qubits.
            beta_vals (list, optional): List of scaling factors for RZ rotations per qubit. Defaults to [1.0]*n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        
        if alpha_vals is None:
            self.alpha_vals = [1.0] * n_qubits
        else:
            if len(alpha_vals) != n_qubits:
                raise ValueError(f"alpha_vals must have length {n_qubits}")
            self.alpha_vals = alpha_vals
        
        if beta_vals is None:
            self.beta_vals = [1.0] * n_qubits
        else:
            if len(beta_vals) != n_qubits:
                raise ValueError(f"beta_vals must have length {n_qubits}")
            self.beta_vals = beta_vals

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Multi-Layer Disjoint Block Encoding feature map.

        The circuit partitions the 80-dimensional input into n_qubits disjoint blocks (each of size 80/n_qubits).
        For each qubit, and for every feature in its block, the following operations are applied sequentially:
            1. An RY rotation with angle = α_i * feature_value
            2. An RZ rotation with angle = β_i * feature_value
        After encoding all qubits, a cyclic ring entanglement layer is applied using CNOT gates:
            - CNOT between qubits 0 and 1, 1 and 2, ..., (n_qubits-2) and (n_qubits-1), and finally between (n_qubits-1) and 0.
        This entire process is repeated for each of the n_layers layers.

        Args:
            x (np.ndarray): Input data sample, expected shape (80,).

        Raises:
            ValueError: If the dimension of x is not divisible by the number of qubits.
        """
        input_dim = x.shape[0]
        if input_dim % self.n_qubits != 0:
            raise ValueError(f"Input dimension {input_dim} is not divisible by the number of qubits {self.n_qubits}.")
        block_size = input_dim // self.n_qubits
        
        for layer in range(self.n_layers):
            # Local disjoint block encoding for each qubit
            for qubit in range(self.n_qubits):
                start_idx = qubit * block_size
                for j in range(block_size):
                    index = start_idx + j
                    # Apply RY rotation (first) with angle scaled by the per-qubit factor α
                    angle_ry = self.alpha_vals[qubit] * x[index]
                    qml.RY(phi=angle_ry, wires=[qubit])
                    # Follow with RZ rotation with angle scaled by the per-qubit factor β
                    angle_rz = self.beta_vals[qubit] * x[index]
                    qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Apply cyclic ring entanglement using CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Close the cyclic ring by connecting the last qubit to the first
            qml.CNOT(wires=[self.n_qubits - 1, 0])
