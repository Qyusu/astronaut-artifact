import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class UniformLayeredDataReuploadingMap(BaseFeatureMap):
    """Uniform Layered Data Reuploading Map feature map class.

    This feature map fully utilizes an 80-dimensional input by dividing it into 8 layers, each mapped
    to a 10-qubit circuit. In every layer, each qubit undergoes three sequential rotations: RX,
    followed by RY and then RZ. Each rotation is parameterized with an angle equal to 2π times the
    corresponding normalized feature value. This fixed and uniform rotation order minimizes destructive
    interference, preserving coherent feature representation. Following the rotations, a fixed entangler
    implemented as a ring of CNOT gates is applied to induce non-local quantum correlations among the qubits.

    The overall kernel is defined as:
        K(x,x') = |⟨0| ∏_{l=1}^{8} [ U_E^(l) ⊗_{j=1}^{10} (R_x(2πx_{10(l-1)+j})R_y(2πx_{10(l-1)+j})R_z(2πx_{10(l-1)+j}) ) ] |0⟩|².

    Note: The circuit structure is designed to be robust on NISQ devices, and additional noise mitigation
          strategies such as Bit Flip Tolerance (BFT) protocols can be integrated if needed.

    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Uniform Layered Data Reuploading Map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            n_layers (int, optional): Number of layers. With 10 qubits per layer, the total input dimension
                                      is n_qubits * n_layers (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = self.n_qubits * self.n_layers
        self.scaling: float = 2 * np.pi  # Scaling factor to convert normalized input values to rotation angles

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Layered Data Reuploading Map.
        
        The 80-dimensional input vector is partitioned into n_layers blocks of n_qubits features each.
        In each layer, for each qubit, three sequential rotations are applied:
              RX -> RY -> RZ, using angles scaled by 2π from the corresponding input feature.
        After processing the rotations for a layer, a fixed entangler is applied using a ring of CNOT gates
        to correlate the qubits.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Loop over each layer
        for layer in range(self.n_layers):
            # For each qubit in the current layer, apply three sequential rotations
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit  # map the layer and qubit to the input feature index
                angle = self.scaling * x[feature_index]
                qml.RX(phi=angle, wires=[qubit])
                qml.RY(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])
            
            # Fixed entangling layer: a ring of CNOT gates among the qubits
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
