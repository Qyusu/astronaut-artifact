import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LayeredDataReuploadingFeatureMap(BaseFeatureMap):
    """Layered Data Reuploading Feature Map class.

    This feature map implements a layered data reuploading scheme, which divides an 80-dimensional input
    into 8 layers for a 10-qubit circuit. In each layer, each qubit independently encodes part of the input
    via a series of rotations. The rotation order alternates between layers, and each layer is followed by
    a fixed entangling layer implemented as a ring of CNOT gates.

    The quantum kernel is defined as:
        K(x,x') = |⟨0| U†(x') U(x) |0⟩|²,
    with
        U(x) = ∏[l=1 to 8] ( U_E^(l) U_R^(l)(x^(l)) ),
    where
        U_R^(l)(x^(l)) = ⊗[j=1 to 10] ( Rotation_1(2π·x_i) Rotation_2(2π·x_i) Rotation_3(2π·x_i) )
    and U_E^(l) represents the fixed entangling layer (a ring of CNOT gates).
    
    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Layered Data Reuploading Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            n_layers (int, optional): Number of layers. Each layer encodes n_qubits features, so the total
                                      number of features is n_layers * n_qubits (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # Hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.scaling: float = 2 * np.pi  # scaling factor to convert normalized input to angle

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Layered Data Reuploading Feature Map.

        The 80-dimensional input is divided into n_layers parts (each of size n_qubits), and each part is encoded
        in a dedicated layer. In each layer, every qubit undergoes a series of rotations with an order that
        alternates between layers to break symmetry, followed by an entangling ring of CNOT gates.

        Args:
            x (np.ndarray): Input data with shape (n_layers * n_qubits,), typically (80,).
        """
        expected_dim = self.n_layers * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must have {expected_dim} features, but got {x.shape[0]}.")

        # Loop over each layer
        for layer in range(self.n_layers):
            # Alternate rotation order between layers
            if layer % 2 == 0:
                # Even layers: use RX -> RY -> RZ
                rotations = ['RX', 'RY', 'RZ']
            else:
                # Odd layers: use RY -> RZ -> RX
                rotations = ['RY', 'RZ', 'RX']

            # Apply rotation gates for each qubit in the layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.scaling * x[feature_index]
                for rot in rotations:
                    if rot == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif rot == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif rot == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])

            # Entangling layer: apply a ring of CNOT gates across the qubits
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
