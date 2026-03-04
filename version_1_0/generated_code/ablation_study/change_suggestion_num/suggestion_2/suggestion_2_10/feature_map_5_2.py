import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Dynamic Periodicity with Rotated Qubit Routing Map.

    This feature map re-uploads an 80-dimensional PCA-reduced input onto a 10-qubit device using an overlapping
    sliding window with a window size of 10 and a step size of 3. For each layer l, a rotated qubit routing is performed
    using the cyclic permutation p(l, j) = ((j + l) mod 10) (adjusted for 0-indexed wires), ensuring a dynamic qubit assignment
    across layers. 

    In each layer, the feature encoding is achieved through rotations that depend on the PCA variance factors:
      - Even layers: apply an RX rotation followed by an RY rotation on each qubit.
      - Odd layers: apply an RX rotation followed by an RZ rotation on each qubit.
      The rotation angles are linear functions of the feature value (from the PCA-reduced 80-dimensional input) and the corresponding
      variance factor.

    The entanglement strategy alternates between layers:
      - When l mod 5 == 0, a full all-to-all entanglement is performed by applying CNOT gates between every pair of distinct qubits.
      - Otherwise, a composite entanglement block is applied that includes:
            1. A nearest-neighbor ring of CNOT gates (with periodic boundary conditions),
            2. Long-range CNOT connections between qubits separated by n_qubits//2,
            3. A star entanglement pattern with a hub qubit chosen as (l mod n_qubits).

    The mapping from the input vector x (of dimension 80) to rotations on the qubits is given by:
      s(l, j) = (3*l + j) mod 80, and the rotated routing selects the feature index as s(l, p(l, j))
      with p(l, j) = ((j + l) mod 10).
    """

    def __init__(self,
                 n_qubits: int,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 num_layers: int = 10,
                 variance_factors: np.ndarray = None,
                 step_size: int = 3) -> None:
        """Initialize the Dynamic Periodicity with Rotated Qubit Routing Map feature map.

        Args:
            n_qubits (int): Number of qubits; for an 80-dimensional input, n_qubits should be 10.
            alpha (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RY rotation (applied on even layers). Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RZ rotation (applied on odd layers). Defaults to 1.0.
            num_layers (int, optional): Total number of layers in the circuit. Defaults to 10.
            variance_factors (np.ndarray, optional): An 80-dimensional array of PCA variance factors; if None, defaults to ones.
            step_size (int, optional): Step size for the sliding window re-upload. Defaults to 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.num_layers: int = num_layers
        self.step_size: int = step_size
        
        # Fixed input dimensionality after PCA reduction
        self.input_dim: int = 80
        
        # Set PCA variance factors; if not provided, use an array of ones
        if variance_factors is None:
            self.variance_factors: np.ndarray = np.ones(self.input_dim)
        else:
            self.variance_factors = variance_factors

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dynamic Periodicity with Rotated Qubit Routing Map feature map.

        For each layer l = 0, ..., num_layers-1:
          - For each qubit index j (0-indexed), compute the routed qubit assignment using the cyclic permutation:
                p(l, j) = ((j + l) mod n_qubits).
          - Compute the feature index using the sliding window: s(l, p(l,j)) = (3*l + p(l, j)) mod 80.
          - Retrieve the feature value and its PCA variance factor, and apply rotations on the routed qubit:
                * Always apply an RX rotation with angle = alpha * v * x.
                * For even layers, follow with an RY rotation with angle = beta * v * x.
                * For odd layers, follow with an RZ rotation with angle = gamma * v * x.

        After the rotations, an entanglement block is applied:
          - If l mod 5 == 0, perform full all-to-all entanglement (apply CNOTs between every pair of qubits).
          - Otherwise, perform a composite entanglement block consisting of a ring, long-range, and star connectivity.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        for layer in range(self.num_layers):
            # Data encoding: for each qubit, compute the rotated routing and apply rotations
            for j in range(self.n_qubits):
                # Compute routed qubit index p(l, j) = ((j + layer) mod n_qubits)
                routed_qubit: int = (j + layer) % self.n_qubits
                
                # Compute feature index: s(l, p(l, j)) = (3*layer + routed_qubit) mod input_dim
                feature_idx: int = (3 * layer + routed_qubit) % self.input_dim
                
                # Retrieve the feature value and corresponding PCA variance factor
                feature_value: float = x[feature_idx]
                variance: float = self.variance_factors[feature_idx]
                
                # Apply RX rotation on the routed qubit
                rx_angle: float = self.alpha * variance * feature_value
                qml.RX(phi=rx_angle, wires=[routed_qubit])
                
                # Apply the second rotation based on layer parity
                if layer % 2 == 0:
                    # Even layers: RX followed by RY
                    ry_angle: float = self.beta * variance * feature_value
                    qml.RY(phi=ry_angle, wires=[routed_qubit])
                else:
                    # Odd layers: RX followed by RZ
                    rz_angle: float = self.gamma * variance * feature_value
                    qml.RZ(phi=rz_angle, wires=[routed_qubit])
            
            # Entanglement stage
            if layer % 5 == 0:
                # Full all-to-all entanglement: apply CNOT gates between every pair of distinct qubits
                for i in range(self.n_qubits):
                    for k in range(i + 1, self.n_qubits):
                        qml.CNOT(wires=[i, k])
            else:
                # Composite entanglement block
                # 1. Nearest-neighbor ring with periodic boundary conditions
                for i in range(self.n_qubits):
                    next_qubit: int = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, next_qubit])
                
                # 2. Long-range connections between qubits separated by n_qubits//2
                half: int = self.n_qubits // 2
                for i in range(half):
                    target: int = i + half
                    qml.CNOT(wires=[i, target])
                
                # 3. Star entanglement: select a hub qubit based on the current layer
                hub: int = layer % self.n_qubits
                for i in range(self.n_qubits):
                    if i != hub:
                        qml.CNOT(wires=[hub, i])
