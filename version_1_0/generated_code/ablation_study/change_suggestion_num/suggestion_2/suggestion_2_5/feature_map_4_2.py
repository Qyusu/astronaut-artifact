import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Staggered Overlap with Frequent Global Coupling Map.

    This feature map encodes an 80-dimensional PCA-reduced feature vector into a multi-layer quantum circuit.
    The circuit is constructed using a sliding-window approach to form 10 overlapping groups of features with a stride of 8.
    For each layer l (l = 0,...,9), features are selected from the indices [8*l, 8*l+10].
    (If there are insufficient features for a full group, the last 10 features are used.)
    Even-indexed layers apply RY rotations to all qubits, while odd-indexed layers apply RX rotations.
    The rotation angle for each qubit is computed as (lambda_scaling * π * feature_value).
    Following the rotations in each layer, local cyclic entanglement is implemented via CZ gates between neighboring qubits.
    Additionally, after layers 2, 4, 6, and 8, an intermediate global entanglement stage is applied using controlled‑phase
    gates that cyclically couple a set of representative qubits (default: [0, 2, 4, 6, 8]).

    Note: Although the mapping is defined independent of the number of qubits, it is designed to run on a 10‑qubit simulator.
    """

    def __init__(self, n_qubits: int, lambda_scaling: float = 1.0, cp_phase: float = np.pi/4, rep_wires_global: list = None) -> None:
        """Initialize the Staggered Overlap with Frequent Global Coupling Map.

        Args:
            n_qubits (int): Number of qubits (ideally 10).
            lambda_scaling (float, optional): Scaling factor for rotation angles. Default is 1.0.
            cp_phase (float, optional): Controlled‑phase shift angle for global entanglement stages. Default is π/4.
            rep_wires_global (list, optional): Representative wires for global coupling. Default is [0, 2, 4, 6, 8].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_scaling: float = lambda_scaling
        self.cp_phase: float = cp_phase
        self.n_layers: int = 10  # Total layers corresponding to the sliding-window segmentation

        if rep_wires_global is None:
            self.rep_wires_global = [0, 2, 4, 6, 8]
        else:
            self.rep_wires_global = rep_wires_global

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Staggered Overlap with Frequent Global Coupling Map.
        
        The 80-dimensional input vector x is segmented into 10 overlapping groups using a sliding window with stride 8.
        For layer l (0 to 9), the features are taken from indices [8*l, 8*l + 10] (with the final layer adjusted if needed).
        Even-indexed layers apply RY rotations on each qubit, while odd-indexed layers apply RX rotations. The rotation
        angles are computed as lambda_scaling * π * feature_value, ensuring optimal encoding of the data.
        After rotations in each layer, a local cyclic entanglement pattern is established via CZ gates between neighboring
        qubits, and intermediate global entanglement stages (using controlled‑phase gates) are inserted after layers
        2, 4, 6, and 8 among representative qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        for layer in range(self.n_layers):
            # Determine the sliding window boundaries for the current layer
            start_index = 8 * layer
            if start_index + 10 > len(x):
                # Adjust the final layer to use the last 10 features if there are not enough remaining
                group = x[-10:]
            else:
                group = x[start_index: start_index + 10]
            
            # Apply rotation operations on each qubit according to the layer's parity
            for qubit in range(self.n_qubits):
                angle = self.lambda_scaling * np.pi * group[qubit]
                if layer % 2 == 0:
                    # Even-indexed layer: use RY rotation
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # Odd-indexed layer: use RX rotation
                    qml.RX(phi=angle, wires=[qubit])
            
            # Local cyclic entanglement: apply CZ gates between each qubit and its immediate neighbor (with wrap-around)
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Insert intermediate global entanglement stages after layers 2, 4, 6, and 8
            if layer in [2, 4, 6, 8]:
                for idx in range(len(self.rep_wires_global)):
                    current_wire = self.rep_wires_global[idx]
                    next_wire = self.rep_wires_global[(idx + 1) % len(self.rep_wires_global)]
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[current_wire, next_wire])
