import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class GlobalEnhancedLayeredDataReuploadingFeatureMap(BaseFeatureMap):
    """Global Enhanced Layered Data Reuploading Feature Map.

    This feature map divides an 80-dimensional input (from PCA-reduced MNIST) into 8 layers,
    each containing 10 features. In each layer, every qubit encodes its corresponding feature
    by applying three rotations (RZ, RX, RY) with angles computed as 2π times the input value.
    Afterwards, a dual entanglement operation is applied: first, local entanglement by a ring of
    CNOT gates, and then cross-entanglement connecting qubits at a fixed offset.
    After processing all layers, a final global entanglement operator (an all-to-all pattern of
    controlled-phase gates) is applied to mix information across the entire qubit register.

    The overall unitary is given by:
      U(x) = U_G \prod_{l=1}^{8} \Bigl( U_E^{(l, cross)} \; U_E^{(l, ring)} \; U_R^{(l)}(x^{(l)}) \Bigr)
    where
      U_R^{(l)}(x^{(l)}) = \bigotimes_{j=1}^{10} [ R_z(2π x_{10(l-1)+j}) R_x(2π x_{10(l-1)+j}) R_y(2π x_{10(l-1)+j}) ].

    Note: The circuit is designed to run on a fixed number of qubits (default 10), and the design
    is independent of the number of qubits provided the input features match the required dimension.
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, cross_offset: int = 2, global_phase: float = np.pi/4) -> None:
        """Initialize the Global Enhanced Layered Data Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            num_layers (int, optional): Number of layers (segments) to encode the 80-dimensional input. Default is 8.
            cross_offset (int, optional): Fixed offset for the cross-entanglement CNOT connections. Default is 2.
            global_phase (float, optional): Phase angle used in the global entanglement controlled-phase gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.cross_offset: int = cross_offset
        self.global_phase: float = global_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using layered data reuploading with global entanglement.

        The 80-dimensional input is divided into 8 layers, each with 10 features. In each layer:
          1. U_R^{(l)}: Each qubit undergoes three rotations, R_z, R_x, and R_y, with angles computed as 2π * feature.
          2. U_E^{(l, ring)}: A ring of CNOT gates is applied for local entanglement between neighboring qubits.
          3. U_E^{(l, cross)}: A cross-entanglement layer applies CNOT gates between qubits separated by a fixed offset.
        After all layers, a global entanglement operator U_G is applied using an all-to-all 
        pattern of controlled-phase gates.

        Args:
            x (np.ndarray): Input data of shape (n_qubits * num_layers,) i.e., 80-dimensional (normalized in [0, 1]).
        """
        expected_features = self.n_qubits * self.num_layers
        assert x.shape[0] == expected_features, f"Input data must be {expected_features}-dimensional, got {x.shape[0]}"

        two_pi = 2 * np.pi

        # Process each layer
        for layer in range(self.num_layers):
            # U_R^{(l)}: Data encoding rotation for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = two_pi * x[feature_index]
                qml.RZ(phi=angle, wires=qubit)
                qml.RX(phi=angle, wires=qubit)
                qml.RY(phi=angle, wires=qubit)

            # U_E^{(l, ring)}: Local entanglement - apply a ring of CNOT gates
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

            # U_E^{(l, cross)}: Cross entanglement - connect qubits using a fixed offset
            for qubit in range(self.n_qubits):
                target = (qubit + self.cross_offset) % self.n_qubits
                qml.CNOT(wires=[qubit, target])

        # U_G: Global entanglement operator - apply all-to-all controlled-phase shifts
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, j])
