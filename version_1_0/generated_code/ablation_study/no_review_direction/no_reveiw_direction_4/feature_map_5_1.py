import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicStride6AlternatingEntanglementFeatureMap(BaseFeatureMap):
    """
    Dynamic Stride-6 Alternating-Entanglement Feature Map.

    This feature map encodes an 80-dimensional input vector using 8 layers with a cyclic overlapping index strategy using a stride of 6.
    For each layer l (l = 1, …, 8) and qubit i (i = 1, …, 10), the feature index is computed as:
        k(l, i) = (((l - 1) * 6 + (i - 1)) mod 80) + 1
    In the implementation below (using 0-indexing), the feature index is computed as:
        feature_index = ((layer * stride + qubit) mod 80)

    In odd layers (l odd, corresponding to layer indices 0, 2, 4, 6):
      - Rotation order: R_y(π * x[k]) then R_z((π/2) * x[k])
      - Entanglement block: Star entanglement followed by ring entanglement
          * Star entanglement: CZ gates between qubit 0 and qubits 1 through 9.
          * Ring entanglement: CZ gates connecting each qubit i to qubit ((i + 1) mod 10).

    In even layers (l even, corresponding to layer indices 1, 3, 5, 7):
      - Rotation order: R_z((π/2) * x[k]) then R_y(π * x[k])
      - Entanglement block: Ring entanglement followed by star entanglement
          * Ring entanglement: CZ gates connecting each qubit i to qubit ((i + 1) mod 10).
          * Star entanglement: CZ gates between qubit 0 and qubits 1 through 9.

    This alternating scheme is designed to enhance both local and global feature correlations while preserving a non-trainable linear encoding structure.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 6) -> None:
        """
        Initialize the Dynamic Stride-6 Alternating-Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. While the design is independent of the number of qubits,
                            it will be executed on a 10-qubit simulator.
            layers (int, optional): Number of layers to apply. Defaults to 8.
            stride (int, optional): Stride for cyclic overlapping feature index. Defaults to 6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Dynamic Stride-6 Alternating-Entanglement Feature Map.

        The 80-dimensional input vector is embedded using 8 layers. For each layer and each qubit, the feature index
        is determined by:
            feature_index = ((layer * stride + qubit) mod 80)
        In odd layers (layer index even, corresponding to l odd):
            - Rotation: R_y(π * x[feature_index]) then R_z((π/2) * x[feature_index])
            - Entanglement: star entanglement (CZ between qubit 0 and qubits 1...n_qubits-1) followed by ring entanglement
        In even layers (layer index odd, corresponding to l even):
            - Rotation: R_z((π/2) * x[feature_index]) then R_y(π * x[feature_index])
            - Entanglement: ring entanglement followed by star entanglement

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Ensure the input feature vector has 80 elements
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Iterate over each layer
        for layer in range(self.layers):
            # Apply the rotation gate for each qubit in the current layer
            for qubit in range(self.n_qubits):
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]
                
                if layer % 2 == 0:
                    # Odd layer (l odd, layer index 0,2,4,6): R_y then R_z
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    # Even layer (l even, layer index 1,3,5,7): R_z then R_y
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply the entanglement block for the current layer
            if layer % 2 == 0:
                # Odd layer: star entanglement then ring entanglement
                # Star entanglement: entangle qubit 0 with all other qubits
                for target in range(1, self.n_qubits):
                    qml.CZ(wires=[0, target])
                # Ring entanglement: entangle each qubit with its neighbor (cyclic connection)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            else:
                # Even layer: ring entanglement then star entanglement
                # Ring entanglement: entangle each qubit with its neighbor (cyclic connection)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
                # Star entanglement: entangle qubit 0 with all other qubits
                for target in range(1, self.n_qubits):
                    qml.CZ(wires=[0, target])
