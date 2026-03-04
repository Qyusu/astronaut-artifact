import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicRotationalFeatureMap(BaseFeatureMap):
    """Cyclic Rotational Feature Map with Ring Entanglement.

    This feature map embeds an 80-dimensional input into a quantum circuit using a cyclic assignment of features
    to qubits across multiple layers. In each layer, every qubit is rotated about the Z axis by an angle computed
    as (scaling_factor * feature), where the feature is taken from the input vector. After these rotations, a ring
    entanglement layer is applied using CNOT gates arranged in a circular topology, which couples the qubits and
    allows inter-feature correlations to be captured.

    The overall circuit has the form:
        U(x) = ∏ₗ [E_ring · ( ⊗ⱼ RZ(scaling_factor * x_{n_qubits*l+j}) )],
    where E_ring represents the ring entanglement layer and scaling_factor is a hyperparameter (default π).

    Attributes:
        n_qubits (int): Number of qubits (default is 10).
        scaling_factor (float): Factor to scale the input features for rotation angles (default is π).
        num_layers (int): Number of layers in the feature map (default is 8, corresponding to 80 features with 10 qubits).
    """

    def __init__(self, n_qubits: int = 10, scaling_factor: float = np.pi, num_layers: int = 8) -> None:
        """Initialize the Cyclic Rotational Feature Map.

        Args:
            n_qubits (int): Number of qubits (default 10).
            scaling_factor (float): Scale factor for the input features (default π).
            num_layers (int): Number of layers in the feature map (default 8, for 80 features when n_qubits=10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.scaling_factor = scaling_factor
        self.num_layers = num_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit representing the feature map.

        The 80-dimensional input feature vector is partitioned into layers. In each layer, each qubit is rotated via
        an RZ gate with an angle set by a corresponding feature (using a linear function with a scaling factor).
        Following the rotations in each layer, a ring entanglement layer is applied using CNOT gates in a circular topology.

        Args:
            x (np.ndarray): Input feature array of shape (80,).
        """
        input_length = len(x)
        if input_length < self.n_qubits:
            raise ValueError(f"Input x must have at least {self.n_qubits} features, but got {input_length}.")

        # The circuit is built layer by layer. If the total number of features is not an exact multiple of n_qubits,
        # the feature index wraps around using modulo arithmetic.
        for layer in range(self.num_layers):
            # Apply RZ rotations on each qubit with a feature-dependent angle
            for qubit in range(self.n_qubits):
                feature_idx = layer * self.n_qubits + qubit
                angle = self.scaling_factor * x[feature_idx % input_length]  
                qml.RZ(phi=angle, wires=[qubit])
            
            # Apply ring entanglement: each qubit is entangled with its immediate neighbor in a circular topology
            for qubit in range(self.n_qubits):
                next_wire = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_wire])
