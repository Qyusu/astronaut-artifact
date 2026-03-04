import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Variance-Aware Qubit Reordering with Hybrid Dynamic Entanglement Map.

    This feature map re-uploads an 80-dimensional input (obtained via PCA) onto 10 qubits using an overlapping
    sliding window with a fixed window size of 10 and a step size of 3. Between layers, a fixed qubit reordering
    is applied based on a permutation derived from descending PCA variance values computed on the first sliding window.
    In each layer, the rotation encoding is as follows:
        - Even layers: apply RX and then RY rotations with angles given by (alpha * v * x) and (beta * v * x).
        - Odd layers: apply RX and then RZ rotations with angles given by (alpha * v * x) and (gamma * v * x).

    The entanglement operation is dynamic:
        - For layers l where (l < 9 and l % 3 == 0) or (l >= 9 and l % 4 == 0), a full all-to-all entanglement
          is performed (CNOT between every pair of distinct qubits).
        - Otherwise, a composite entanglement block is applied consisting of three parts:
              1. A nearest-neighbor ring of CNOT gates with periodic boundary conditions
              2. Long-range CNOT connections between qubits separated by n_qubits//2
              3. A star entanglement pattern with a hub qubit determined by (l mod n_qubits)
    
    The mapping from the 80-dimensional input to the qubits in each layer is performed by a sliding window
    defined as s(l, j) = (3*l + j) mod 80. However, before being used in the rotations the index j is
    reordered via a fixed permutation pi: {0,...,9} -> {0,...,9}, where the permutation is determined by
    the descending order of the PCA variance factors for the first 10 features.
    """

    def __init__(self,
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None,
                 step_size: int = 3) -> None:
        """Initialize the Variance-Aware Qubit Reordering with Hybrid Dynamic Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (applied on even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (applied on odd layers). Defaults to 1.0.
            num_layers (int, optional): Total number of layers to apply. Defaults to 10.
            variance_factors (np.ndarray, optional): PCA variance factors for the 80 features. If None, an array
                                                     of ones (length 80) is used. Defaults to None.
            step_size (int, optional): Step size for the sliding window. Defaults to 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.num_layers: int = num_layers
        
        # The input dimension is fixed at 80 (after PCA reduction)
        self.input_dim: int = 80
        
        # Fixed sliding window parameters
        self.window_size: int = n_qubits  # always 10
        self.step_size: int = step_size   # fixed at 3
        
        # Set PCA variance factors; if not provided, default to ones
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors
        
        # Compute the fixed qubit permutation based on descending PCA variance of the first sliding window
        # We take the variance factors for the features in the first window: indices 0 to n_qubits-1
        first_window_variances = self.variance_factors[:self.n_qubits]
        # np.argsort sorts in ascending order, so reverse to get descending order
        self.permutation: np.ndarray = np.argsort(-first_window_variances)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Variance-Aware Qubit Reordering with Hybrid Dynamic Entanglement Map.

        For each layer l in 0, ..., num_layers-1:
          - For each qubit position j (0-indexed), first determine the reordered index using the fixed permutation,
            then calculate the feature index as s(l, permuted_j) = (3*l + permuted_j) mod 80.
          - Apply a RX rotation on qubit j with angle = alpha * v * x, where v and x are from the selected feature.
          - In even layers, also apply a RY rotation with angle = beta * v * x; in odd layers, apply a RZ rotation
            with angle = gamma * v * x.

        The entanglement stage for each layer is defined dynamically:
          - If (l < 9 and l % 3 == 0) or (l >= 9 and l % 4 == 0), apply full all-to-all entanglement by applying a CNOT
            gate between every pair of distinct qubits.
          - Otherwise, apply a composite entanglement block composed of:
              1. A nearest-neighbor ring of CNOT gates (with periodic boundary conditions).
              2. Long-range CNOT connections between qubits separated by n_qubits//2.
              3. A star entanglement pattern with a hub qubit determined by (l mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        for layer in range(self.num_layers):
            # Data Encoding Stage: re-upload features using sliding window and fixed qubit reordering
            for qubit in range(self.n_qubits):
                # Determine the reordered index for the current qubit
                permuted_index: int = int(self.permutation[qubit])
                # Compute feature index using the sliding window: s(l, permuted_index) = (step_size * layer + permuted_index) mod 80
                idx: int = (self.step_size * layer + permuted_index) % self.input_dim
                
                # Retrieve the input feature value and corresponding PCA variance
                feature_value: float = x[idx]
                variance: float = self.variance_factors[idx]
                
                # Apply the RX rotation on qubit 'qubit'
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[qubit])
                
                # For even layers, apply RY; for odd layers, apply RZ
                if layer % 2 == 0:
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[qubit])
                else:
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[qubit])
            
            # Entanglement Stage: apply either full all-to-all or a composite entanglement block
            if (layer < 9 and (layer % 3 == 0)) or (layer >= 9 and (layer % 4 == 0)):
                # Full all-to-all entanglement: apply CNOT between every pair of distinct qubits
                for i in range(self.n_qubits):
                    for j in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, j])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring (with periodic boundary conditions)
                for i in range(self.n_qubits):
                    next_wire: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_wire])
                
                # 2. Long-range connections: connect qubits i and i + n_qubits//2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target_wire: int = i + half
                    qml.CNOT(wires=[i, target_wire])
                
                # 3. Star entanglement: choose a hub qubit based on the current layer index
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
