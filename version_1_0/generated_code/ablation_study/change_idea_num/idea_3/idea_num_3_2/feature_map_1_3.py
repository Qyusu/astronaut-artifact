import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added if necessary


class SequentialCompositeFeatureMap(BaseFeatureMap):
    """Sequential Composite Feature Map.

    This feature map partitions the 80-dimensional input vector into 8 sequential segments (rounds) of 10 features each.
    In each round, every qubit is rotated by a pair of single-qubit gates with angles determined by the input feature values scaled by π.
    The order of rotations alternates by round: in odd-numbered rounds (1, 3, 5, 7), an RZ gate is applied first followed by an RX gate;
    in even-numbered rounds (2, 4, 6, 8), the order is reversed (RX then RZ). After the rotations, a fixed entanglement layer is applied
    using a ring of CNOT gates to mix the quantum information across the qubits.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10).
        n_layers (int): Number of rounds/layers (default: 8).
        feature_scale (float): Scaling factor for rotation angles (default: π).
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, feature_scale: float = np.pi) -> None:
        """Initialize the Sequential Composite Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_layers (int): Number of rounds/layers. Default is 8.
            feature_scale (float): Scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.feature_scale = feature_scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sequential Composite Feature Map.

        The input vector x (of length 80) is partitioned into n_layers segments. In round r (1-indexed), for each qubit q, the corresponding
        feature value x_{(r-1)*n_qubits + q} is scaled by the feature_scale (π by default) to obtain the rotation angle. The order of
        applying the rotations alternates:
            - Odd-numbered rounds: apply RZ followed by RX.
            - Even-numbered rounds: apply RX followed by RZ.
        After processing all qubits in the round, an entangling layer is applied using a ring of CNOT gates.

        Args:
            x (np.ndarray): Input data vector with shape (n_layers * n_qubits,), which should be (80,).
        """
        expected_length = self.n_layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have {expected_length} elements, but got {x.shape[0]}.")

        # Process each round/layer
        for r in range(self.n_layers):
            # For each qubit in the current layer
            for q in range(self.n_qubits):
                feature_index = r * self.n_qubits + q
                angle = self.feature_scale * x[feature_index]
                # Determine the order of rotations based on the round number (r+1)
                if (r + 1) % 2 == 1:
                    # Odd-numbered round: apply RZ then RX
                    qml.RZ(phi=angle, wires=q)
                    qml.RX(phi=angle, wires=q)
                else:
                    # Even-numbered round: apply RX then RZ
                    qml.RX(phi=angle, wires=q)
                    qml.RZ(phi=angle, wires=q)
            
            # Apply a fixed entanglement layer: CNOT gate in a ring topology
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
