import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple


class SeedFeatureMap(BaseFeatureMap):
    """
    Correlation-Guided Targeted Entanglement Map

    This feature map encodes an 80-dimensional, normalized input into a 10-qubit circuit via 8 sequential layers.
    In each layer, a distinct group of 10 features (from the 80-dimensional input) is used to rotate the 10 qubits.
    Even-indexed layers apply RY rotations, while odd-indexed layers apply RX rotations, with the rotation angle
    given by (lambda_scaling * π * feature_value).

    Each layer embeds local feature correlations by applying cyclic entanglement via CZ gates between adjacent qubits.
    After layers 2, 4, and 6, an intermediate global entanglement stage is inserted using ControlledPhaseShift gates
    among selected (even-indexed) qubits, helping to merge local embeddings.
    Finally, a targeted entanglement stage applies extra ControlledPhaseShift gates between qubit pairs (determined
    via a thresholded PCA correlation analysis) to further strengthen the encoding of strong feature correlations.

    Note: Although the design is conceptually independent of the number of qubits, this implementation is tailored
    for execution on a 10-qubit simulator.
    """

    def __init__(self,
                 n_qubits: int,
                 lambda_scaling: float = 1.0,
                 global_cp_phase: float = np.pi/4,
                 targeted_entanglement_pairs: List[Tuple[int, int]] = None,
                 targeted_cp_phase: float = np.pi/6) -> None:
        """
        Initialize the Correlation-Guided Targeted Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits; intended to be 10 for this feature map.
            lambda_scaling (float, optional): Scaling factor for the rotation angles. Default is 1.0.
            global_cp_phase (float, optional): The phase angle for intermediate global entanglement stages. Default is π/4.
            targeted_entanglement_pairs (List[Tuple[int, int]], optional): List of qubit pairs for the final targeted entanglement stage.
                If not provided, a default set of pairs is used.
            targeted_cp_phase (float, optional): Phase angle for the final targeted entanglement stage. Default is π/6.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.global_cp_phase: float = global_cp_phase
        self.targeted_cp_phase: float = targeted_cp_phase
        
        # Set the number of layers. With 80 features divided into groups of 10, we have 8 layers.
        self.num_layers: int = 8
        
        # Default targeted entanglement pairs determined via thresholded PCA correlation analysis
        if targeted_entanglement_pairs is None:
            self.targeted_entanglement_pairs: List[Tuple[int, int]] = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        else:
            self.targeted_entanglement_pairs = targeted_entanglement_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Correlation-Guided Targeted Entanglement Map.

        The 80-dimensional normalized input x is split into 8 groups of 10 features. Each group is assigned to a distinct
        layer of the circuit. In each layer, every qubit is rotated by an angle of lambda_scaling * π * (feature value).
        Even layers use RY rotations while odd layers use RX rotations. A local cyclic entanglement via CZ gates is
        applied within each layer. Intermediate global entanglement stages are inserted after layers 2, 4, and 6, and a
        final targeted entanglement stage applies additional ControlledPhaseShift gates based on strong PCA correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (80,), with each value normalized to [0, 1].
        """
        # Check that the input dimension is correct
        if len(x) != 80:
            raise ValueError("Input feature vector must have 80 dimensions.")
        
        # Process each of the 8 layers
        for layer in range(self.num_layers):
            # Extract the group of features corresponding to the current layer
            start = layer * 10
            group = x[start:start + self.n_qubits]  # each group has 10 features
            
            # Apply single-qubit rotations for each qubit in the layer
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * group[qubit]
                if layer % 2 == 0:
                    # Even-indexed layer: use RY rotation
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # Odd-indexed layer: use RX rotation
                    qml.RX(phi=angle, wires=[qubit])

            # Apply local cyclic entanglement: CZ between each qubit and its neighbor (with wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Insert intermediate global entanglement stages after layers 2, 4, and 6
            if layer in [2, 4, 6]:
                # For global entanglement, select even-indexed qubits (e.g., [0, 2, 4, 6, 8])
                global_qubits = [q for q in range(self.n_qubits) if q % 2 == 0]
                for i in range(len(global_qubits)):
                    current_wire = global_qubits[i]
                    next_wire = global_qubits[(i + 1) % len(global_qubits)]
                    qml.ControlledPhaseShift(phi=self.global_cp_phase, wires=[current_wire, next_wire])
        
        # Final targeted entanglement stage based on thresholded PCA correlation pairs
        for (wire_a, wire_b) in self.targeted_entanglement_pairs:
            qml.ControlledPhaseShift(phi=self.targeted_cp_phase, wires=[wire_a, wire_b])
