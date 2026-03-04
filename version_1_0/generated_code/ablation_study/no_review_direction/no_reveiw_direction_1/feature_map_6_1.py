import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptivePrimeOffsetWithInterleavedRingZigzagFeatureMapV6(BaseFeatureMap):
    """Adaptive Prime Offset with Interleaved Ring-Zigzag Feature Map v6.

    This feature map partitions an 80-dimensional input vector (obtained via PCA) into 8 sequential layers, each handling 10 features.
    For each layer l:
      - The variance v_l of the 10 features assigned to that layer is computed.
      - This variance is normalized with respect to [V_min, V_max] and discretized via an adaptive mapping function f to select a prime offset δ_l from {2, 3, 5, 7, 11}.
      - Each qubit in the layer undergoes three fixed rotations with angle = lambda_scaling * 2π * x[ index ], where the index is computed as
            ((l-1)*10 + q + δ_l) mod 80,
        and the rotation order is chosen cyclically based on l mod 3:
            l mod 3 == 1: (R_z, R_x, R_y)
            l mod 3 == 2: (R_x, R_y, R_z)
            l mod 3 == 0: (R_y, R_z, R_x)
      - The entanglement operator U_E^(l) is chosen based on the layer index:
            l mod 3 == 1: U_ring (ring topology)
            l mod 3 == 2: U_zigzag (zigzag topology)
            l mod 3 == 0: U_ladder (ladder topology)

    The overall unitary is constructed as the sequential application of these layer unitaries, and the QSVM kernel is given by the squared inner product between
the resulting quantum states.
    """
    def __init__(
        self,
        n_qubits: int,
        reps: int = 8,
        lambda_scaling: float = 1.0,
        V_min: float = 0.0,
        V_max: float = 0.0833
    ) -> None:
        """Initialize the Adaptive Prime Offset with Interleaved Ring-Zigzag Feature Map v6.

        Args:
            n_qubits (int): Number of qubits (for an 80-dimensional input split into 'reps' layers, each layer uses n_qubits features).
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling factor for rotation angles. Defaults to 1.0.
            V_min (float, optional): Minimum variance for normalization. Defaults to 0.0.
            V_max (float, optional): Maximum variance for normalization. Defaults to 0.0833.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling
        self.V_min: float = V_min
        self.V_max: float = V_max

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit with adaptive prime offsets and interleaved entanglement.

        The 80-dimensional input vector x is divided into 8 layers of 10 features each. For each layer l (1-indexed):
          1. Compute the variance v_l of the 10 features assigned to the layer.
          2. Normalize v_l with respect to [V_min, V_max] and discretize it to select a prime offset δ_l from {2,3,5,7,11}.
          3. For each qubit q in the layer, compute the rotation angle as:
                angle = lambda_scaling * 2π * x[((l-1)*10 + q + δ_l) mod 80]
             and apply three rotations in a fixed order based on l mod 3:
                - If l mod 3 == 1: (R_z, R_x, R_y)
                - If l mod 3 == 2: (R_x, R_y, R_z)
                - If l mod 3 == 0: (R_y, R_z, R_x)
          4. Apply the entanglement operator U_E^(l) chosen as follows:
                - If l mod 3 == 1: use a ring entangler (U_ring).
                - If l mod 3 == 2: use a zigzag entangler (U_zigzag).
                - If l mod 3 == 0: use a ladder entangler (U_ladder).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps  # Expected to be 80
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Loop through each layer (1-indexed for clarity)
        for layer in range(self.reps):
            layer_index = layer + 1
            # Determine indices for features assigned to this layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            x_layer = x[start_idx:end_idx]
            
            # Compute the variance of the features in this layer
            v_l = np.var(x_layer)
            
            # Normalize the variance and clip to [0, 1]
            normalized_v = (v_l - self.V_min) / (self.V_max - self.V_min)
            normalized_v = np.clip(normalized_v, 0.0, 1.0)
            
            # Adaptive mapping function f: discretize the normalized variance to select a prime offset
            if normalized_v < 0.2:
                delta = 2
            elif normalized_v < 0.4:
                delta = 3
            elif normalized_v < 0.6:
                delta = 5
            elif normalized_v < 0.8:
                delta = 7
            else:
                delta = 11
            
            # Determine the rotation order based on layer index modulo 3
            # Note: layer_index mod 3 == 1, 2, 0 corresponding to 1,2,0
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']
            
            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute feature index with adaptive offset
                feature_index = ((layer * self.n_qubits) + qubit + delta) % total_features
                angle = self.lambda_scaling * 2 * np.pi * x[feature_index]
                
                # Apply three rotations in the specified order
                for gate in rotation_order:
                    if gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
            
            # Apply the entanglement block for the current layer based on layer index modulo 3
            if layer_index % 3 == 1:
                # U_ring: Ring entangler
                # Connect each qubit to its next neighbor in a ring structure
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            elif layer_index % 3 == 2:
                # U_zigzag: Zigzag entangler
                # Connect qubits in a staggered, next-nearest neighbor fashion
                for q in range(0, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
                for q in range(1, self.n_qubits - 2, 2):
                    qml.CNOT(wires=[q, q + 2])
            else:
                # U_ladder: Ladder entangler
                # Connect consecutive pairs in two interleaved sets
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
