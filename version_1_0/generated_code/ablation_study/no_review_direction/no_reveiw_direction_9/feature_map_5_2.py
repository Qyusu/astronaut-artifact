import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Dual-Channel Interleaved Encoder with Extended Metric Refinement feature map.

    This feature map employs a dual-channel encoding strategy. For each qubit, two channels are used:
      1. Local Channel: The qubit is encoded using an adaptively determined overlapping group of features.
         For each feature j in the adaptive group G_adap_i assigned to qubit i:
           - If j is odd (j % 2 == 1): apply an R_y rotation with angle β * x[j] followed by an R_z rotation with angle α * x[j].
           - If j is even (j % 2 == 0): apply an R_z rotation with angle α * x[j] followed by an R_y rotation with angle β * x[j].
      2. Global Channel: A global rotation is computed for each qubit by taking an inner product between the full 80-dimensional
         input x and a fixed weight vector W[i] (i.e. sum(W[i,k] * x[k]) for k = 0,...,79), and then applying an R_z rotation
         with the resulting angle.

    After the encoding, a two-tier entanglement strategy is applied:
        - Ladder Entanglement Layer: Sequentially couples neighboring qubits using CNOT gates.
        - Direct Coupling Layer: Selectively entangles qubits that share a sufficient number of common adaptive features.

    Note: Bit Flip Tolerance (BFT) error mitigation is assumed to be performed as fixed post-processing outside the circuit.
    """
    
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 1,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 weight_matrix: np.ndarray = None,
                 adaptive_group_size: int = 10,
                 adaptive_group_overlap: int = 2,
                 similarity_threshold: int = 2
                ) -> None:
        """
        Initialize the Dual-Channel Interleaved Encoder with Extended Metric Refinement feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            n_layers (int): Number of encoding layers.
            alpha (float): Scaling constant for R_z rotations.
            beta (float): Scaling constant for R_y rotations.
            weight_matrix (np.ndarray): Fixed weight matrix of shape (n_qubits, 80) used for computing global rotations.
                                        If None, a default matrix with ones is used.
            adaptive_group_size (int): Size of the adaptive local feature group for each qubit.
            adaptive_group_overlap (int): Overlap between consecutive adaptive groups.
            similarity_threshold (int): Minimum number of overlapping features between adaptive groups to trigger direct coupling.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.similarity_threshold: int = similarity_threshold
        
        # Initialize the fixed weight matrix for the global channel
        if weight_matrix is None:
            self.weight_matrix: np.ndarray = np.ones((n_qubits, 80))
        else:
            self.weight_matrix: np.ndarray = weight_matrix
        
        # Generate adaptive local feature groups for each qubit
        # Each group is determined by a sliding window of features over the 80-dimensional input
        self.adaptive_groups = []
        step = adaptive_group_size - adaptive_group_overlap  # effective step size between groups
        for i in range(n_qubits):
            start = i * step
            end = start + adaptive_group_size
            if end > 80:
                end = 80
            group = list(range(start, end))
            self.adaptive_groups.append(group)

    def feature_map(self, x: np.ndarray) -> None:
        """
        Constructs the quantum circuit for the Dual-Channel Interleaved Encoder with Extended Metric Refinement.

        For each layer, the following steps are performed:
          1. Local Encoding: For each qubit i, iterate over its adaptive group G_adap_i and apply an interleaved
             rotation sequence based on the feature index j:
                - If j is odd: apply R_y(β * x[j]) followed by R_z(α * x[j]).
                - If j is even: apply R_z(α * x[j]) followed by R_y(β * x[j]).
          2. Global Encoding: For each qubit i, compute the global rotation angle as the inner product of x with W[i]
             and apply an R_z gate with that angle.
          3. Ladder Entanglement: Sequentially couple neighboring qubits via CNOT gates.
          4. Direct Coupling: For each pair of qubits (i, j), if the number of common features in their adaptive groups
             is at least the similarity threshold, apply a CNOT to entangle them.

        Args:
            x (np.ndarray): Input data array with shape (80,), with values normalized to [0, 1].
        """
        for layer in range(self.n_layers):
            # Local and Global Encoding per qubit
            for i in range(self.n_qubits):
                # Local channel: apply interleaved rotations for features in the adaptive group of qubit i
                for j in self.adaptive_groups[i]:
                    if j % 2 == 1:
                        # Odd-indexed feature: apply R_y then R_z
                        qml.RY(phi=self.beta * x[j], wires=[i])
                        qml.RZ(phi=self.alpha * x[j], wires=[i])
                    else:
                        # Even-indexed feature: apply R_z then R_y
                        qml.RZ(phi=self.alpha * x[j], wires=[i])
                        qml.RY(phi=self.beta * x[j], wires=[i])
                
                # Global channel: compute inner product of x with fixed weight vector for qubit i and apply an R_z rotation
                global_angle = np.dot(self.weight_matrix[i], x)
                qml.RZ(phi=global_angle, wires=[i])
            
            # Ladder Entanglement Layer: sequentially couple neighboring qubits
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Direct Coupling Layer: entangle qubits with similar adaptive profiles
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    overlap = len(set(self.adaptive_groups[i]).intersection(set(self.adaptive_groups[j])))
                    if overlap >= self.similarity_threshold:
                        qml.CNOT(wires=[i, j])
