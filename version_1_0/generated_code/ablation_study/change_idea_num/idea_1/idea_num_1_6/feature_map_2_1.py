import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class PermutationEnhancedAdaptiveEntanglementFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Adaptive Entanglement Feature Map.

    This feature map applies a fixed cyclic permutation to the 80-dimensional input vector before encoding.
    Instead of grouping sequential features, the permutation assigns the feature for the j-th qubit in layer l by
    the mapping: x[π(l, j)] = x[ (j * n_layers + l) ] (using 0-indexing), where n_layers=8 and n_qubits=10 by default.
    Each qubit then undergoes an RZ followed by an RX rotation with an adaptive scaling factor γ applied to the feature.
    After the rotations, the circuit first applies a standard ring entanglement through CNOT gates connecting adjacent qubits
    (with the last qubit connected back to the first) and further augments the entanglement by adding next-nearest
    neighbor CNOTs to promote global feature mixing. 

    The overall circuit structure for an input x is given by:

        Φ(x) = ∏_{l=0}^{7} [ ( ⨂_{j=1}^{10} RZ(γ · x_{ ( (j-1)*8 + l ) }) RX(γ · x_{ ( (j-1)*8 + l ) }) ) · (Ent_ring · Ent_nn) ] |0⟩,

    where Ent_ring applies CNOT(q_i, q_{i+1}) for i=1,...,9 and CNOT(q_10, q_1), and
    Ent_nn applies CNOT from the first 8 qubits to their next-nearest neighbors, along with CNOT(q_9, q_1) and CNOT(q_10, q_2).

    The default settings assume 10 qubits and 8 layers (total 80 features) but can be adapted if needed.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, gamma: float = 1.0) -> None:
        """Initialize the Permutation-Enhanced Adaptive Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers. The input length should equal n_qubits * n_layers. Default is 8.
            gamma (float, optional): Adaptive scaling factor for the rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.gamma: float = gamma if gamma is not None else 1.0

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the permutation-enhanced adaptive entanglement feature map.
        
        The 80-dimensional input vector is first permuted using the cyclic rule so that for each layer l and qubit j,
        the encoded feature is taken from index: (j * n_layers + l). Each qubit then undergoes an RZ followed by an RX
        rotation with angle = gamma * (permuted feature). Finally, a two-step entanglement is applied: a ring of
        CNOT gates connecting adjacent qubits (with wrap-around) and additional next-nearest neighbor CNOTs.

        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")
        
        # Process each layer
        for layer in range(self.n_layers):
            # Apply parameterized rotations on each qubit using the cyclic permutation of features
            for qubit in range(self.n_qubits):
                # Compute the permuted feature index: for j-th qubit in layer l, use index = (j * n_layers + layer)
                perm_index: int = (qubit * self.n_layers + layer) % expected_length
                angle: float = self.gamma * x[perm_index]
                # First apply an RZ rotation then an RX rotation
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply ring entanglement: sequential CNOTs between adjacent qubits, with wrap-around
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Apply next-nearest neighbor entanglement
            # For qubits 0 to (n_qubits - 3), connect each to the qubit two positions ahead
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])
            # Additional wrap-around connections for next-nearest neighbor entanglement
            qml.CNOT(wires=[8, 0])
            qml.CNOT(wires=[9, 1])
