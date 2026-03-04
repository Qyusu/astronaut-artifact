import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformCyclicOverlapFeatureMap(BaseFeatureMap):
    """
    Uniform Cyclic Overlap Feature Map

    In this feature map, an 80-dimensional PCA feature vector is encoded into an 8-layer quantum circuit
    on a 10-qubit system. The features are assigned to layers in a cyclic overlapping manner using the rule:
      feature index = (((l - 1) * 8 + (i + 1)) mod 80)
    for layer l (1 to 8) and qubit i (0 to 9). On odd-numbered layers, an RY rotation with angle π * x[feature_index]
    is applied to the qubit, while on even-numbered layers, an RZ rotation with angle 2π * x[feature_index] is used.

    After the rotations in each layer, a cyclic CNOT chain is applied in a ring structure (each qubit entangles with its
    neighbor and the last qubit entangles with the first) to reinforce local correlations.

    Global all-to-all ControlledPhaseShift (CP) entanglement layers are applied at the beginning and at the end
    of the circuit to consolidate the overlapping representations.

    Args:
        n_qubits (int): number of qubits (expected to be 10 on the simulator)
        cp_phase (float): phase angle for the ControlledPhaseShift gates (default: π/4)
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8  # There are 8 layers in the circuit

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the Uniform Cyclic Overlap Feature Map quantum circuit.

        The circuit structure is as follows:
          1. Apply a global all-to-all CP entanglement layer over all qubits.
          2. For each of the 8 layers:
             a. For each qubit, compute a feature index using a cyclic rule:
                f_index = (((l - 1) * 8 + (i + 1)) % 80)
                where l is the layer index (1-indexed) and i is the qubit index (0-indexed).
             b. Apply an RY rotation with angle π * x[f_index] if the layer is odd,
                or an RZ rotation with angle 2π * x[f_index] if the layer is even.
             c. Apply a cyclic CNOT chain in a ring structure, entangling qubit i with qubit (i+1) mod n_qubits.
          3. Apply a final global all-to-all CP entanglement layer over all qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). The features should be pre-normalized (e.g., scaled to [0, 1]).

        Raises:
            ValueError: If the input data is not 80-dimensional.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input data must be 80-dimensional, but got {x.shape[0]}")

        # Apply initial global all-to-all ControlledPhaseShift entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

        # Loop over each of the 8 layers
        for l in range(1, self.n_layers + 1):
            # For each qubit, determine the corresponding feature and apply the appropriate rotation
            for i in range(self.n_qubits):
                # Compute cyclic feature index using the rule:
                # feature index = (((l - 1) * 8 + (i + 1)) mod 80)
                f_index = (((l - 1) * 8 + (i + 1)) % 80)
                if l % 2 == 1:  # Odd layer: apply RY rotation
                    angle = np.pi * x[f_index]
                    qml.RY(phi=angle, wires=[i])
                else:  # Even layer: apply RZ rotation
                    angle = 2 * np.pi * x[f_index]
                    qml.RZ(phi=angle, wires=[i])

            # Apply cyclic CNOT chain in a ring structure
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

        # Apply final global all-to-all CP entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
