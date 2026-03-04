import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Seed feature map class implementing the Alternating Topology Reuploading Feature Map.

    The circuit encodes an 80-dimensional input (split into 8 sequential blocks of 10 features) into a 10-qubit quantum state.
    In each layer, 10 features are encoded onto each qubit using an RY rotation with a scaling factor that depends on the layer index.

    For odd layers (layers 1, 3, ...), the rotation scaling factor is π and entanglement is applied via a chain of CNOT gates:
    qubit 0 → 1, 1 → 2, …, 8 → 9.

    For even layers (layers 2, 4, ...), the rotation scaling factor is π/2 and a star topology is used for entanglement: qubit 0 acts as the control
    for CNOT gates on all the other qubits. Additionally a fixed SWAP network is applied between layers to permute the qubit order and improve
    global mixing.
    
    Note: The input x is expected to be an 80-dimensional numpy array, and n_qubits is assumed to be 10 for proper layering.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8, rotation_odd: float = np.pi, rotation_even: float = np.pi/2) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): number of qubits (should be 10 for an 80-dimensional input)
            n_layers (int, optional): number of layers. Each layer encodes n_qubits features. Default is 8.
            rotation_odd (float, optional): Rotation scaling factor for odd layers (layers 1,3,...). Default is π.
            rotation_even (float, optional): Rotation scaling factor for even layers (layers 2,4,...). Default is π/2.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.rotation_odd: float = rotation_odd
        self.rotation_even: float = rotation_even

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Alternating Topology Reuploading Feature Map.

        The input x is split into n_layers blocks of n_qubits features each. In each layer, the feature block is encoded using RY rotations
        followed by an entanglement layer whose topology alternates between a chain (odd layers) and a star (even layers).
        A fixed SWAP network is applied between layers to enhance inter-layer mixing.

        Args:
            x (np.ndarray): input data with shape (80,), where 80 = n_layers * n_qubits.
        """
        expected_length = self.n_qubits * self.n_layers
        if len(x) != expected_length:
            raise ValueError(f"Input data length must be {expected_length}, but got {len(x)}.")

        # Loop over each layer
        for layer in range(self.n_layers):
            start_index = layer * self.n_qubits
            end_index = (layer + 1) * self.n_qubits
            # Get the block of features for this layer
            x_layer = x[start_index:end_index]

            # Select the rotation scaling factor based on the layer index
            # (layer index 0 corresponds to layer 1 which is odd, 1 -> even, etc.)
            if (layer % 2) == 0:
                rotation_factor = self.rotation_odd
            else:
                rotation_factor = self.rotation_even

            # Encode the 10 features onto the 10 qubits using RY rotations
            for qubit in range(self.n_qubits):
                qml.RY(phi=rotation_factor * x_layer[qubit], wires=qubit)

            # Apply the entanglement layer based on the alternating topology
            if (layer % 2) == 0:
                # Odd layers (layer 1, 3, ...) use a chain topology: CNOT(0,1), CNOT(1,2), ..., CNOT(8,9)
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            else:
                # Even layers use a star topology with qubit 0 as the central qubit: CNOT(0,1), CNOT(0,2), ..., CNOT(0,9)
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])

            # Apply a fixed SWAP network between layers to permute qubit assignments (except after the final layer)
            if layer < self.n_layers - 1:
                # Swap adjacent qubits in pairs: (0,1), (2,3), ..., ensuring fixed permutation between layers
                for qubit in range(0, self.n_qubits, 2):
                    if qubit + 1 < self.n_qubits:
                        qml.SWAP(wires=[qubit, qubit + 1])
