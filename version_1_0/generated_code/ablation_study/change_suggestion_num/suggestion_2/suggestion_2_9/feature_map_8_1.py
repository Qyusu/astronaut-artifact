import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformDualCycleEntanglementWithInterCyclePermutationFeatureMap(BaseFeatureMap):
    """
    Uniform Dual-Cycle Entanglement with Inter-Cycle Permutation Feature Map.

    This feature map encodes an 80-dimensional input (divided into 10 groups of 8 features each) into a quantum state
    across multiple qubits. For each qubit, the corresponding group of 8 features is encoded by applying a sequence
    of alternating RZ and RY rotations. The rotation angle for each feature is determined by the formula:

        angle = (α * π + β * δ) * feature_value,

    where α and β are fixed constants (provided as hyperparameters) and δ is the normalized variance computed from
    the group’s features. The encoding layer is applied twice: first to prepare the state and then to reinforce the
    encoding after partial entanglement.

    Between the two encoding layers, a cyclic ring entanglement layer is applied using CNOT gates to couple neighboring
    qubits. Afterwards, a mild inter-cycle permutation operator is implemented (via SWAP gates) to redistribute the
    qubits, followed by a reversed cyclic ring entanglement layer (using CNOT gates with reversed control-target roles) to
    fuse the globally redistributed information.

    Note: This implementation assumes that the number of features (80) can be evenly divided among the qubits.
    For non-10-qubit systems, a fallback mild permutation (cyclic adjacent SWAPs) is applied.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0, beta: float = 0.5) -> None:
        """Initialize the Uniform Dual-Cycle Entanglement with Inter-Cycle Permutation feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, typically 10 qubits are used.
            alpha (float, optional): Fixed constant multiplying π in the rotation angle. Default is 1.0.
            beta (float, optional): Fixed constant scaling the normalized variance in the rotation angle. Default is 0.5.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Dual-Cycle Entanglement with Inter-Cycle Permutation feature map.
        
        The circuit is constructed as follows:
          1. Apply the first encoding block: split the 80-dimensional input into groups (one per qubit) and for each
             feature in the group, compute an angle = (alpha * π + beta * normalized_variance) * feature_value and
             apply RZ and RY rotations on the corresponding qubit.
          2. Apply a cyclic ring entanglement layer using CNOT gates connecting each qubit to its neighbor (with wrap-around).
          3. Apply a second encoding block (same as the first) to reinforce the embedding.
          4. Apply an inter-cycle permutation operator (U_perm) via SWAP gates to mildly reorder the qubits.
          5. Apply a reversed cyclic ring entanglement layer (U_ring^(rev)) using CNOT gates with reversed connectivity.
        
        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        # Check that the input vector has 80 features
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Ensure that the features can be evenly divided among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"The number of qubits ({self.n_qubits}) does not evenly divide 80 features.")
        
        group_size: int = 80 // self.n_qubits
        
        # Helper function to apply an encoding block on all qubits
        def apply_encoding_block(data: np.ndarray) -> None:
            for qubit in range(self.n_qubits):
                # Extract the group of features for the current qubit
                group_features: np.ndarray = data[qubit * group_size : (qubit + 1) * group_size]
                
                # Compute normalized variance for the group. Since input features are in [0,1], the maximum variance is 0.25.
                # Normalized variance δ = (variance / 0.25), which lies in [0, 1].
                normalized_variance: float = np.var(group_features) / 0.25
                
                # Apply the sequence of alternating RZ and RY rotations for each feature in the group
                for feature in group_features:
                    angle: float = (self.alpha * np.pi + self.beta * normalized_variance) * feature
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
        
        # First encoding block
        apply_encoding_block(x)
        
        # U_ring: Cyclic ring entanglement layer using CNOT gates (each qubit controls the next in a cyclic manner)
        for qubit in range(self.n_qubits):
            next_qubit: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, next_qubit])
        
        # Second encoding block
        apply_encoding_block(x)
        
        # U_perm: Mild permutation operator to reorder qubits
        if self.n_qubits == 10:
            # For a 10-qubit system, perform specific SWAPs to mix non-adjacent qubits
            qml.SWAP(wires=[1, 6])
            qml.SWAP(wires=[2, 7])
            qml.SWAP(wires=[3, 8])
            qml.SWAP(wires=[4, 9])
        else:
            # Fallback: perform a simple cyclic permutation via adjacent SWAP gates
            for i in range(self.n_qubits - 1):
                qml.SWAP(wires=[i, i + 1])
        
        # U_ring^(rev): Reversed cyclic ring entanglement layer using CNOT gates with reversed roles
        for qubit in range(self.n_qubits):
            prev_qubit: int = (qubit - 1) % self.n_qubits
            qml.CNOT(wires=[qubit, prev_qubit])
