import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CyclicBlockRotationFixedScalingFeatureMap(BaseFeatureMap):
    """
    Cyclic Block Rotation with Fixed Scaling Feature Map.

    In this feature map, the 80-dimensional input is partitioned into non-overlapping blocks, each
    corresponding to one qubit. Each block (of 8 features if 10 qubits are used) is processed by applying
    an alternating series of rotation gates: an RY gate followed by an RZ gate for each feature.
    Each rotation angle is computed by multiplying the input feature by a fixed scaling constant (default π).
    After encoding all qubits locally, a cyclic ring entanglement layer is applied by using CNOT gates
    to connect each qubit to its subsequent neighbor in a cyclic fashion.

    The overall unitary is given by:
        |Φ(x)⟩ = (U_ring ⨉ (⊗_{i=1}^{n_qubits} ∏_{j=1}^{group_size} RZ(π*x_{group_index}) RY(π*x_{group_index})))|0⟩^{⊗ n_qubits}
    where group_size = 80/n_qubits. The circuit design is independent of the number of qubits provided that
    the input feature dimension is divisible by n_qubits. For this implementation, the simulator is executed on 10 qubits
    (yielding a group_size of 8) by default.
    
    Optional repetition of the entire block can be done by setting the 'reps' hyperparameter, which will
    concatenate the encoding and entanglement layers sequentially.
    """

    def __init__(self, n_qubits: int, scaling_constant: float = np.pi, reps: int = 1) -> None:
        """Initialize the Cyclic Block Rotation with Fixed Scaling Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, a common choice is 10.
            scaling_constant (float, optional): The fixed scaling constant used to compute rotation angles (default π).
            reps (int, optional): Number of repetitions (layers) of the encoding and entanglement blocks (default 1).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_constant: float = scaling_constant
        self.reps: int = reps

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Cyclic Block Rotation with Fixed Scaling feature map.

        The 80 input features are partitioned into non-overlapping groups, one for each qubit. For each group, 
        an alternating pattern of RY and RZ rotations is applied, with angles computed as scaling_constant * x_feature.
        After encoding all qubits, a cyclic ring entanglement layer is applied by connecting qubit i to qubit (i+1 mod n_qubits)
        using CNOT gates.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Determine the number of features per qubit
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        group_size: int = 80 // self.n_qubits

        # Repeat the encoding and entanglement layers 'reps' times if specified
        for _ in range(self.reps):
            # Local encoding: for each qubit, process its designated block of features
            for qubit in range(self.n_qubits):
                # Extract the block of features for this qubit
                start_index = qubit * group_size
                end_index = (qubit + 1) * group_size
                block = x[start_index:end_index]

                # Apply alternating rotation gates using the fixed scaling constant
                for feature in block:
                    # Apply RY rotation with the scaled feature angle
                    qml.RY(phi=self.scaling_constant * feature, wires=[qubit])
                    # Apply RZ rotation with the scaled feature angle
                    qml.RZ(phi=self.scaling_constant * feature, wires=[qubit])

            # Cyclic ring entanglement: connect each qubit to its next neighbor in a cyclic manner
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, next_qubit])
