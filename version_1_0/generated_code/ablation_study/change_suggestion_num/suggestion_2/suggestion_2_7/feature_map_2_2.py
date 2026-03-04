import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Parallel Overlapping Segment Map with Alternating Entanglement.

    This feature map divides the 80-dimensional input data into 10 overlapping segments, one for each qubit.
    For each qubit, a segment of features is selected using a predetermined overlapping scheme. The rotation
    angle for each qubit is computed as 2π times the sum of the features in its segment. A Hadamard gate
    is applied to all qubits to prepare them into an equal superposition state. Finally, two entanglement
    layers are applied in an alternating fashion: first a CNOT ladder to capture local (nearest-neighbor)
    correlations, followed by a Controlled-Z (CZ) ring topology to capture cyclic/global correlations.

    The overall circuit prepares the state:
      Φ(x) = E_alt ( ⊗₍q=1₎^(10) RY(2π ∑₍i ∈ S₍q₎₎ x_i) ) (H^(⊗10)) |0⟩^(⊗10),
    where S₍q₎ is the set of feature indices associated with qubit q.

    Note: This implementation assumes the input x is an 80-dimensional numpy array with values in [0, 1].
    It is designed to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, segment_length: int = 10, scaling: float = 2 * np.pi) -> None:
        """Initialize the Parallel Overlapping Segment Map with Alternating Entanglement.

        Args:
            n_qubits (int): Number of qubits. For this feature map it is expected to be 10.
            segment_length (int, optional): The length of the feature segment for each qubit. Defaults to 10.
            scaling (float, optional): Scaling factor for rotation angles. Defaults to 2π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.segment_length: int = segment_length
        self.scaling: float = scaling
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map.
        
        The input 80-dimensional vector is divided into n_qubits overlapping segments. The q-th qubit
        uses a segment S_q defined by a start index computed as:
            start = int(q * (total_features - segment_length) / (n_qubits - 1))
        and ending at start + segment_length. Its rotation angle is then computed as:
            angle = scaling * sum(x[start:start + segment_length])
        
        After applying the RY rotations to each qubit in parallel, a Hadamard layer is applied
        to all qubits to create an equal superposition state. Finally, two alternating entanglement
        layers are applied: a CNOT ladder for local correlations followed by a Controlled-Z ring for
        global cyclic interactions.
        
        Args:
            x (np.ndarray): Input data of shape (80,), with each value normalized in [0, 1].
        """
        total_features = x.shape[0]  # Expected to be 80
        
        # Step 1: Apply Hadamard layer to all qubits to prepare the superposition state
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 2: Rotation layer - each qubit rotates by an angle computed from its corresponding segment
        # Define overlapping segments based on the qubit index
        for qubit in range(self.n_qubits):
            if self.n_qubits > 1:
                start_idx = int(qubit * (total_features - self.segment_length) / (self.n_qubits - 1))
            else:
                start_idx = 0
            segment = x[start_idx : start_idx + self.segment_length]
            angle = self.scaling * np.sum(segment)
            qml.RY(phi=angle, wires=[qubit])
        
        # Step 3: Entanglement stage
        # First entanglement layer: CNOT ladder (local, nearest-neighbor correlations)
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # Second entanglement layer: Controlled-Z ring topology (cyclic, global interactions)
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        # Close the ring by entangling the last qubit with the first
        qml.CZ(wires=[self.n_qubits - 1, 0])
