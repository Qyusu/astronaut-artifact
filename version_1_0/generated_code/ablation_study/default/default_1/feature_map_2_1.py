import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class AlternatingLayeredDataReuploadingMap(BaseFeatureMap):
    """Alternating Layered Data Reuploading Map feature map class.
    
    This feature map distributes an 80-dimensional PCA-reduced input over eight layers in a 10-qubit circuit.
    In each layer, 10 input features (each scaled by 2π) are used to parameterize a sequence of three single-qubit rotations.
    The order of rotations alternates with the layer index to break symmetry, following a three-step cycle:
      - If (layer + 1) % 3 == 1: apply RX, then RY, then RZ
      - If (layer + 1) % 3 == 2: apply RY, then RZ, then RX
      - If (layer + 1) % 3 == 0: apply RZ, then RX, then RY
    After the rotation block in each layer, a fixed entangling layer in the form of a ring of CNOT gates is applied
    to mix local quantum information across qubits.
    
    The kernel is defined as:
        K(x,x') = |⟨0| [∏_{l=1}^{8} (U_E^(l) U_R^(l)(x^(l)))]† ∏_{l=1}^{8} (U_E^(l) U_R^(l)(x^(l))) |0⟩|²
    where
        U_R^(l)(x^(l)) = ⨂_{j=1}^{10} R_{σ(l)}(2π · x_{10(l-1)+j}),
    and U_E^(l) is the entangling layer realized as a ring of CNOT gates.
    
    Args:
        BaseFeatureMap: Base feature map class
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8) -> None:
        """Initialize the Alternating Layered Data Reuploading Map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            n_layers (int, optional): Number of layers. With 10 qubits per layer, the input dimension is n_layers * n_qubits (default 80).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = self.n_qubits * self.n_layers  # expected input dimension
        self.scaling: float = 2 * np.pi  # scaling factor to convert normalized input to rotation angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Alternating Layered Data Reuploading Map.
        
        The 80-dimensional input vector is partitioned into n_layers blocks of n_qubits features each.
        For each layer, a rotation sequence is chosen according to the layer index (modulo 3):
          - (layer + 1) % 3 == 1: [RX, RY, RZ]
          - (layer + 1) % 3 == 2: [RY, RZ, RX]
          - (layer + 1) % 3 == 0: [RZ, RX, RY]
        Each qubit in the layer undergoes the three rotations using the same angle (scaled from the input feature).
        After processing all qubits in a layer, an entangling layer is applied using a ring of CNOT gates.
        
        Args:
            x (np.ndarray): Input data with shape (total_features,), typically (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")
        
        # Loop over each layer
        for layer in range(self.n_layers):
            # Determine the rotation sequence based on (layer + 1) modulo 3
            mod_val = (layer + 1) % 3
            if mod_val == 1:
                # Layer pattern: RX, then RY, then RZ
                rotations = ['RX', 'RY', 'RZ']
            elif mod_val == 2:
                # Layer pattern: RY, then RZ, then RX
                rotations = ['RY', 'RZ', 'RX']
            else:  # mod_val == 0
                # Layer pattern: RZ, then RX, then RY
                rotations = ['RZ', 'RX', 'RY']

            # Apply rotation gates for each qubit in the layer with the same angle parameter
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

            # Entangling layer: apply a ring of CNOT gates to couple the qubits
            for qubit in range(self.n_qubits):
                target = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
