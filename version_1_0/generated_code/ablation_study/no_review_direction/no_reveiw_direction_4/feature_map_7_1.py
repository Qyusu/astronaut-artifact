import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveStride8LayerAdaptiveRotationDeterministicEntanglementFeatureMap(BaseFeatureMap):
    """
    Adaptive Stride-8 with Layer-Adaptive Rotation and Deterministic Entanglement Feature Map.

    This feature map embeds an 80-dimensional input feature vector into a quantum state using 8 reuploading layers on a quantum device.
    For each layer l (l = 1,...,8) and each qubit i (i = 1,...,N), the feature index is computed as:
        k(l,i) = (((l-1) * 8 + (i-1)) mod 80) + 1
    In this implementation (using 0-indexing), the feature index is given by:
        feature_index = ((layer * stride) + qubit) mod 80
    where stride = 8.

    The single-qubit rotation applied to qubit i in layer l is determined in a layer-adaptive manner:
      - If (l mod 3 == 0) (using 1-indexing, i.e. layers 3 and 6), the rotation order is R_y(π*x[k]) followed by R_z((π/2)*x[k]).
      - Otherwise, the rotation order is reversed: R_z((π/2)*x[k]) then R_y(π*x[k]).

    The entanglement block in each layer is applied deterministically based on the layer number (using 1-indexing):
      - For odd-numbered layers, star entanglement (applying CZ between qubit 1 and qubits 2 to N) is applied first,
        followed by ring entanglement (applying CZ gates connecting each qubit i to qubit ((i mod N) + 1)).
      - For even-numbered layers, the order is reversed: ring entanglement is applied first, followed by star entanglement.

    The overall circuit is built as:
      |Φ(x)⟩ = ∏(l=1 to 8) [ U_ent^(l) ∏(i=1 to N) U_rot^(l,i)(x) ] |0⟩^(⊗N)
    This design is independent of the number of qubits, though it will be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, layers: int = 8, stride: int = 8) -> None:
        """
        Initialize the Adaptive Stride-8 with Layer-Adaptive Rotation and Deterministic Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. Although the design is independent of n_qubits, the simulator will use 10 qubits.
            layers (int, optional): Number of reuploading layers. Defaults to 8.
            stride (int, optional): Stride for cyclic feature reuploading. Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.stride: int = stride

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the adaptive feature map.

        For each layer l (0-indexed, corresponding to 1-indexed layers 1 to 8) and qubit i (0-indexed):
          - Compute: feature_index = ((layer * stride) + i) mod 80
          - Determine the rotation order:
              If (layer+1) mod 3 == 0 (i.e., for layers 3 and 6), apply R_y followed by R_z.
              Otherwise, apply R_z followed by R_y.
          
        After applying single-qubit rotations for all qubits in the layer, the entanglement block is applied:
          - For odd-numbered layers (1-indexed):
                * Star entanglement: Apply CZ between qubit 0 and every other qubit (1 to n_qubits-1).
                * Ring entanglement: Apply CZ between each qubit i and qubit ((i+1) mod n_qubits).
          - For even-numbered layers (1-indexed):
                * Ring entanglement is applied first, followed by star entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with values normalized to [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, got {x.shape[0]}")

        # Loop over each layer
        for layer in range(self.layers):
            # Apply layer-adaptive single-qubit rotations
            for qubit in range(self.n_qubits):
                # Compute the corresponding feature index (0-indexed)
                feature_index = ((layer * self.stride) + qubit) % 80
                feature_value = x[feature_index]
                
                # Determine the rotation order based on the layer (1-indexed):
                # If (layer+1) mod 3 == 0, apply R_y then R_z, else apply R_z then R_y.
                if ((layer + 1) % 3) == 0:
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                else:
                    qml.RZ(phi=(np.pi / 2) * feature_value, wires=[qubit])
                    qml.RY(phi=np.pi * feature_value, wires=[qubit])
            
            # Apply the deterministic entanglement block
            # For odd-numbered layers (1-indexed): star entanglement then ring entanglement
            # For even-numbered layers (1-indexed): ring entanglement then star entanglement
            if ((layer + 1) % 2) == 1:  # odd-numbered layer
                # Star entanglement: apply CZ between qubit 0 and qubits 1 to (n_qubits-1)
                for target in range(1, self.n_qubits):
                    qml.CZ(wires=[0, target])
                # Ring entanglement: connect each qubit i to qubit ((i+1) mod n_qubits)
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
            else:  # even-numbered layer
                # Ring entanglement first
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
                # Then star entanglement
                for target in range(1, self.n_qubits):
                    qml.CZ(wires=[0, target])
