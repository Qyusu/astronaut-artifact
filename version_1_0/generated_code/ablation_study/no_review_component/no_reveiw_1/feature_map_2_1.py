import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed


class EnhancedLayeredDataReuploadingCrossEntanglementFeatureMap(BaseFeatureMap):
    """Enhanced Layered Data Reuploading with Cross-Entanglement Feature Map.

    This feature map embeds an 80-dimensional classical input into a 10-qubit quantum circuit by splitting
    the input into 8 layers (each layer uses 10 features). In each layer, data is encoded via fixed rotations
    with angles given by 2π times the corresponding normalized feature. The rotation order alternates across
    layers (even layers: RX -> RY -> RZ, odd layers: RY -> RZ -> RX), providing diversified encoding.
    After the rotations, a dual entanglement stage is introduced: a ring of CNOT gates entangles adjacent qubits,
    followed by a cross-entanglement stage that couples qubit i with qubit (i + n_qubits/2) (i.e., using qubit (i+5) 
    on a 10-qubit device) to capture global interactions.
    """

    def __init__(self, n_qubits: int, n_layers: int = 8) -> None:
        """Initialize the Enhanced Layered Data Reuploading with Cross-Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits used in each layer (expected to be 10).
            n_layers (int, optional): Number of data reuploading layers. Defaults to 8 (for 80 features total).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        The 80-dimensional input is divided into layers, where each layer performs the following operations on all qubits:
          1. Data encoding via fixed rotations with angles = 2π * x_value. The rotation order alternates between layers:
             - Even layers (layer % 2 == 0): RX -> RY -> RZ
             - Odd layers (layer % 2 != 0):  RY -> RZ -> RX
          2. Ring entanglement: A CNOT gate applied between each qubit and its adjacent qubit (modular indexing).
          3. Cross entanglement: A CNOT gate applied between each qubit and its partner qubit, defined as (i + n_qubits/2).

        Args:
            x (np.ndarray): Input data of shape (80,), normalized to the range [0.0, 1.0].
        """
        expected_features = self.n_qubits * self.n_layers
        assert x.shape[0] == expected_features, f"Input data must have dimension {expected_features}, got {x.shape[0]}"

        two_pi = 2 * np.pi
        
        # Loop over each layer
        for layer in range(self.n_layers):
            # Data reuploading: apply fixed rotations to each qubit based on corresponding feature
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = two_pi * x[feature_index]
                
                # Alternate rotation order between layers
                if layer % 2 == 0:
                    # Even layers: Apply RX, then RY, then RZ
                    qml.RX(phi=angle, wires=qubit)
                    qml.RY(phi=angle, wires=qubit)
                    qml.RZ(phi=angle, wires=qubit)
                else:
                    # Odd layers: Apply RY, then RZ, then RX
                    qml.RY(phi=angle, wires=qubit)
                    qml.RZ(phi=angle, wires=qubit)
                    qml.RX(phi=angle, wires=qubit)

            # Ring entanglement: entangle adjacent qubits in a ring configuration
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Cross entanglement: entangle qubit i with qubit (i + n_qubits/2)
            half = self.n_qubits // 2
            for i in range(half):
                target = i + half
                qml.CNOT(wires=[i, target])
