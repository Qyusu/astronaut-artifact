import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformAlternatingHybridFeatureMapWithDistributedCyclicConnections(BaseFeatureMap):
    """Uniform Alternating Hybrid Feature Map with Distributed Cyclic Connections.

    This feature map partitions an 80-dimensional PCA-reduced input into 8 sequential blocks (layers) of 10 features each.
    A uniform scaling factor α is applied so that for odd-numbered blocks each qubit is rotated via an R_y gate and for even-
    numbered blocks via an R_z gate. The rotation angle is computed as (α * π * x) for each feature. 

    Immediately after the local encoding in each block, a chain entanglement is performed using sequential CNOT gates
    connecting adjacent qubits (from qubit 0 to qubit 9). Additionally, fixed cyclic connections (a CNOT from qubit 9 to qubit 0)
    are inserted in blocks 3, 6, and 8 to further propagate global correlations.

    Finally, a hybrid global entanglement stage is applied, which first performs a chain entanglement and then a star topology
    where the hub qubit (qubit 0, corresponding to qubit 1 in 1-indexed notation) is connected to all other qubits.

    Overall, the quantum state is prepared as follows:

        |Φ(x)⟩ = U_global^(hybrid) × ∏(j=1 to 8)[ (∏(i=1 to 9) CNOT(i,i+1) × γ_j) × (∏(i=1 to 10) R^(j)(α π x_(10(j-1)+i)) ) ] |0⟩^(⊗10)

    where:
      - R^(j) = R_y if j is odd, R_z if j is even;
      - γ_j = CNOT from qubit 10 to qubit 1 (i.e. from qubit 9 to qubit 0 in 0-indexed notation) if j ∈ {3,6,8}, otherwise the identity;
      - U_global^(hybrid) = (chain entanglement: CNOTs from qubit 0 to 1, …, 8 to 9) followed by (star entanglement: CNOTs from qubit 0 to qubits 1,...,9).

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8.
      - alpha (float): Uniform scaling factor for the rotations. Default is 1.0.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha: float = 1.0) -> None:
        """Initialize the Uniform Alternating Hybrid Feature Map with Distributed Cyclic Connections.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (blocks) of the input. For an 80-dimensional input, default is 8.
            alpha (float): Uniform scaling factor to compute the rotation angles as (alpha * π * x). Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.alpha = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Alternating Hybrid Feature Map with Distributed Cyclic Connections.
        
        The input x should be a normalized 80-dimensional vector (n_layers * n_qubits features).
        For each block j (with j from 0 to n_layers-1):
          - Compute the block start index as 10 * j.
          - For each qubit q (0 to 9), compute the rotation angle = alpha * π * x[10*j + q].
            If the block (j+1) is odd, apply R_y; if even, apply R_z.
          - Apply a chain entanglement using sequential CNOT gates over qubits 0 to 9.
          - If (j+1) is in {3, 6, 8}, apply an additional cyclic connection via a CNOT from qubit 9 to qubit 0.
        After processing all blocks, apply a final global entanglement stage that consists of:
          (a) a chain entanglement (CNOTs from qubit 0 to 1, 1 to 2, ..., 8 to 9) and
          (b) a star topology where the hub qubit (qubit 0) is connected to all other qubits.
        
        Args:
            x (np.ndarray): Input vector of shape (n_layers * n_qubits,), expected to be of length 80.
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Process each block (layer)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Apply rotations on each qubit in the block
            for q in range(self.n_qubits):
                feature_index = block_start + q
                angle = self.alpha * np.pi * x[feature_index]
                # Use R_y for odd-numbered blocks (1-indexed), R_z for even-numbered blocks
                if (layer + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=q)
                else:
                    qml.RZ(phi=angle, wires=q)
            
            # Apply chain entanglement: sequential CNOT gates connecting qubits 0→1, 1→2, ..., 8→9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply fixed cyclic connection in blocks 3, 6, and 8 (1-indexed)
            if (layer + 1) in {3, 6, 8}:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final global entanglement stage
        # First, apply a chain entanglement across all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        # Then, apply a star topology connecting the hub qubit (qubit 0) to all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
