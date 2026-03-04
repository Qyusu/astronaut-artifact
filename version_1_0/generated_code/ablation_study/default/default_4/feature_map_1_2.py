import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ReuploadingGlobalEntanglementFeatureMap(BaseFeatureMap):
    """Reuploading Global Entanglement Feature Map class.

    This feature map progressively embeds an 80-dimensional input vector into a 10-qubit quantum state
    using multiple layers. The 80 features are divided into 8 sequential blocks of 10 features each,
    corresponding to 8 layers. In each layer:
      - Every qubit i (0-indexed) receives an RY rotation with angle computed as π multiplied by the
        feature value assigned to that qubit (i.e., feature x[10*j + i] for layer j).
      - A global entanglement operation is applied using a chain of CNOT gates arranged in a ring
        topology (CNOT from qubit 0 to 1, 1 to 2, ..., 8 to 9, and finally from qubit 9 back to 0).

    The overall quantum state is given by:

      |Φ(x)⟩ = ∏(j=1 to 8) [ U_ent · ∏(i=1 to 10) RY(π · x[10*(j-1) + i]) ] |0⟩^(⊗10),

    where U_ent = (∏(i=1 to 9) CNOT(i, i+1)) followed by CNOT(10,1), thereby establishing a fully
    connected ring of qubits.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Reuploading Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of layers (each corresponding to a block of 10 features).
                            Default is 8, which matches an 80-dimensional input vector.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Reuploading Global Entanglement Feature Map.
        
        The input x must be an 80-dimensional vector (n_layers * n_qubits features).
        For each layer, the circuit applies an RY rotation on each qubit with an angle determined by
        π multiplied by its corresponding input feature. Then, a global entanglement operation is
        performed with a series of CNOT gates connecting the qubits in a ring topology.
        
        Args:
            x (np.ndarray): Input data sample with shape (n_layers * n_qubits,), expected to be (80,).
        """
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")
        
        # Iterate over each layer (each layer corresponds to a block of 10 features)
        for layer in range(self.n_layers):
            # Local encoding: apply RY rotations on each qubit with angle π * feature_value
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=qubit)

            # Global entanglement: apply CNOT gates to entangle qubits in a ring topology
            # Apply CNOT gates in chain from qubit 0 to qubit n_qubits-1
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            # Connect the last qubit back to the first to complete the ring
            qml.CNOT(wires=[self.n_qubits - 1, 0])
