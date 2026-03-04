import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicDistributedFeatureMap(BaseFeatureMap):
    """Cyclic Distributed Feature Map.

    This feature map encodes an 80-dimensional PCA-reduced input into a quantum circuit using a cyclic
    distribution strategy. Each feature is assigned to a qubit based on the rule: 
    qubit index = (feature index mod number of qubits). For each feature, a rotation gate is applied
    with an angle equal to π times the feature value. The rotation axis is chosen from a fixed cyclic
    sequence of rotation gates, e.g., [RZ, RX, RY]. After a block of rotations is applied (where the block size
    is determined by the entanglement frequency), a ring of CNOT gates is inserted to entangle the qubits.

    The circuit is built in cycles, where each cycle consists of a block of rotation gates followed by an
    entanglement layer.

    Attributes:
        n_qubits (int): Number of qubits. Default is 10.
        entangle_frequency (int): Frequency (in number of rotation gates) at which to insert an entanglement layer.
            By default, it is set to n_qubits so that one rotation is applied per qubit per cycle.
        theta_scale (float): Scaling factor for the rotation angles. Default is π.
    """

    def __init__(self, n_qubits: int = 10, entangle_frequency: int = None, theta_scale: float = np.pi) -> None:
        """Initialize the Cyclic Distributed Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            entangle_frequency (int, optional): Number of features processed before inserting an entanglement layer.
                If None, it defaults to the number of qubits.
            theta_scale (float, optional): Scaling factor for computing the rotation angles (θ = theta_scale * x_i).
                Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.theta_scale: float = theta_scale
        
        # Set entanglement frequency: number of rotation gates after which the entanglement layer is applied
        if entangle_frequency is None:
            self.entangle_frequency: int = n_qubits
        else:
            self.entangle_frequency = entangle_frequency
        
        # Define the cyclic sequence of rotation gates
        self.axes = [qml.RZ, qml.RX, qml.RY]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cyclic Distributed Feature Map.

        The input data is assumed to be an 80-dimensional PCA-reduced vector (or generally a vector whose length
        is determined by the experimental design). Each feature x_i is encoded using a rotation gate with an angle
        θ_i = theta_scale * x_i, where theta_scale defaults to π. The rotation gate is chosen in a cyclic manner
        from the sequence [RZ, RX, RY]. The qubit on which the rotation is applied is determined by (feature index mod n_qubits).
        After processing a block of features (of size 'entangle_frequency'), an entanglement layer is applied
        in the form of a ring of CNOT gates.

        Args:
            x (np.ndarray): Input feature vector. Typically of shape (80,).
        """
        total_features = x.shape[0]

        # Process the input in blocks; each block triggers an entanglement layer after rotation gates
        block_size = self.entangle_frequency
        num_full_blocks = total_features // block_size
        remainder = total_features % block_size

        # Process each full block
        for block in range(num_full_blocks):
            start = block * block_size
            end = (block + 1) * block_size
            for i in range(start, end):
                # Determine the qubit assignment based on the mod rule
                qubit = i % self.n_qubits
                # Select rotation axis from the cyclic sequence
                axis_index = i % len(self.axes)
                rotation_op = self.axes[axis_index]
                angle = self.theta_scale * x[i]
                # Apply the chosen rotation with the computed angle
                rotation_op(phi=angle, wires=[qubit])
            
            # Entanglement layer: apply a ring of CNOT gates across all qubits
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
        
        # Process any remaining features that don't form a full block
        if remainder > 0:
            start = num_full_blocks * block_size
            for i in range(start, total_features):
                qubit = i % self.n_qubits
                axis_index = i % len(self.axes)
                rotation_op = self.axes[axis_index]
                angle = self.theta_scale * x[i]
                rotation_op(phi=angle, wires=[qubit])
            
            # Apply an entanglement layer after the final (possibly incomplete) block
            for q in range(self.n_qubits):
                target = (q + 1) % self.n_qubits
                qml.CNOT(wires=[q, target])
