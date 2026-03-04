import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualAxisAllToAllFeatureMap(BaseFeatureMap):
    """Dual-Axis All-to-All Feature Map class.

    This feature map uses a two-layer, 10-qubit circuit. In each layer, every qubit is first rotated via an RZ gate
    with an angle equal to 2π times a designated feature, followed by an RX rotation with an angle equal to 2π times
    another distinct feature. In this way, each layer encodes 20 features (split into two sets of 10) into the qubits.
    After the rotations in each layer, an all-to-all controlled-phase (CP) entanglement step is applied among the qubits,
    creating robust inter-qubit correlations. 
    
    Note: Although typical input samples are 80-dimensional, this feature map expects a feature vector of length
    (layers * 20), which by default is 40. For example, for a 40-dimensional input:
      - Layer 0 uses features [0-9] for RZ and [10-19] for RX.
      - Layer 1 uses features [20-29] for RZ and [30-39] for RX.
    Any additional features in a larger input vector will be ignored.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 2, rotation_multiplier: float = 2 * np.pi, cp_phase: float = np.pi / 4) -> None:
        """Initialize the Dual-Axis All-to-All feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers in the circuit. Defaults to 2.
            rotation_multiplier (float, optional): Multiplier to scale the rotation angles (applied to both RZ and RX rotations).
                                                   Defaults to 2π.
            cp_phase (float, optional): Fixed phase angle for the controlled-phase (CP) entangling gates. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.rotation_multiplier: float = rotation_multiplier
        self.cp_phase: float = cp_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Dual-Axis All-to-All feature map.
        
        The input x is expected to be a feature vector whose length is at least (layers * 20).
        In each layer l (l = 0, 1, ...), for each qubit i (i = 0, ..., 9):
          - Apply an RZ rotation with angle = 2π * x[l*20 + i].
          - Apply an RX rotation with angle = 2π * x[l*20 + 10 + i].
        After the rotations, an all-to-all CP entangling step is applied among the qubits in that layer.
        
        Args:
            x (np.ndarray): Input feature vector. Only the first (layers * 20) features are used.
        """
        expected_length = self.layers * 20
        if len(x) < expected_length:
            raise ValueError(f"Input feature array must have at least {expected_length} elements, got {len(x)}.")

        # Process each layer in the circuit
        for layer in range(self.layers):
            # Apply dual-axis rotations on each qubit
            for qubit in range(self.n_qubits):
                # RZ rotation with feature from the first half of the current layer
                index_rz = layer * 20 + qubit
                angle_rz = self.rotation_multiplier * x[index_rz]
                qml.RZ(phi=angle_rz, wires=[qubit])
                
                # RX rotation with feature from the second half of the current layer
                index_rx = layer * 20 + self.n_qubits + qubit
                angle_rx = self.rotation_multiplier * x[index_rx]
                qml.RX(phi=angle_rx, wires=[qubit])
            
            # Apply all-to-all CP entanglement for the current layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
