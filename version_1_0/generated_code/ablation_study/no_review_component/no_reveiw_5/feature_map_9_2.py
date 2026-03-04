import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicPermutationOverlapFeatureMap(BaseFeatureMap):
    """
    Cyclic Permutation Overlap Feature Map
    
    This feature map rethinks feature segmentation by mapping an 80-dimensional input vector
    onto a 10-qubit circuit arranged in 8 layers through a cyclic permutation scheme.
    For each layer l (1 to 8) and qubit i (1 to 10), the feature index is computed as:
        index = ((10*(l-1) + i + 3*l) mod 80) + 1
    In this implementation, we adjust for 0-indexing by using:
        feature_index = ((10*(l-1) + (i+1) + 3*l) mod 80)
    In odd-numbered layers, RY rotations with angle π * x are applied, and in even-numbered layers,
    RZ rotations with angle 2π * x are used to encode the classical data.
    Each layer is followed by a cyclic CNOT chain that connects each qubit to its neighbor in a ring topology,
    thus enhancing local correlations.
    Finally, a global entanglement layer using all-to-all ControlledPhaseShift (CP) gates integrates the overlapping
    contexts across the circuit.
    
    Note:
        The input x is expected to be an 80-dimensional NumPy array (8 layers x 10 features per layer).
        Although the design does not inherently depend on the number of qubits, this implementation is executed
        on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """
        Initialize the Cyclic Permutation Overlap Feature Map.

        Args:
            n_qubits (int): Number of qubits. For this design, it is expected to be 10.
            cp_phase (float, optional): The phase angle for the ControlledPhaseShift gates in the global entanglement layer.
                                          Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8  # Fixed number of layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Cyclic Permutation Overlap Feature Map.

        The circuit applies 8 layers, where each layer encodes data on 10 qubits using either RY or RZ rotations
        (depending on whether the layer number is odd or even, respectively). Each layer is followed by a cyclic
        CNOT chain connecting each qubit to the next in a ring topology. Finally, a global entanglement layer
        using all-to-all ControlledPhaseShift gates is applied.

        Args:
            x (np.ndarray): Input data vector with shape (80,).

        Raises:
            ValueError: If the input data is not 80-dimensional.
        """
        expected_dim: int = self.n_layers * 10  # 8 layers * 10 qubits = 80 features
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Loop over each of the 8 layers (1-indexed for clarity)
        for l in range(1, self.n_layers + 1):
            # Apply rotations on each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute the feature index using cyclic permutation (adjusting for 0-indexing):
                # Original formula (1-indexed): ((10*(l-1) + i + 3*l) mod 80) + 1, where i = 1,...,10
                # Adjusted to 0-index: feature_index = ((10*(l-1) + (qubit+1) + 3*l) mod 80)
                feature_index: int = (10 * (l - 1) + (qubit + 1) + 3 * l) % expected_dim
                feat_val: float = x[feature_index]
                
                # Apply rotation: RY for odd layers, RZ for even layers
                if l % 2 == 1:
                    # Odd layer: use RY rotation with angle = π * x
                    angle: float = np.pi * feat_val
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # Even layer: use RZ rotation with angle = 2π * x
                    angle: float = 2 * np.pi * feat_val
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Apply a cyclic CNOT chain in a ring topology
            # For each qubit, connect it to its neighbor, with the last qubit connecting back to the first
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
        
        # Apply global entanglement layer using all-to-all ControlledPhaseShift (CP) gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
