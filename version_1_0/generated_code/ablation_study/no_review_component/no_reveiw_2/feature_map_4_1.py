import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class MirroredDualRoundInterleavedReflectiveEntanglementFeatureMap(BaseFeatureMap):
    """Mirrored Dual-Round Interleaved with Reflective Entanglement feature map.
    
    This feature map encodes 80 classical features by dividing them into two groups of 40 features each.
    In the first round, each qubit (in a 10-qubit system) sequentially encodes 4 features from the first group
    via cyclic Pauli rotations. In the second round, each qubit encodes 4 features from the second group in
    reverse order relative to the qubit index, providing a complementary representation.
    
    The rotation gates are chosen in a cyclic manner from the set {RX, RY, RZ} over the 8 rotations per qubit.
    Specifically, for a given qubit:
      - First round: for j = 0,1,...,3, the j-th rotation is chosen as rotation_funcs[j % 3]
      - Second round: for j = 0,1,...,3, the rotation is chosen as rotation_funcs[(j + 4) % 3]
    with the rotation angle given by π multiplied by the feature value.
    
    After encoding, a global Hadamard layer is applied to all qubits to create a uniform superposition.
    Entanglement is then incorporated in two stages:
      1. A cyclic ring of CNOT gates coupling each qubit to its neighbor.
      2. A reflective entanglement layer that connects mirror qubit pairs via controlled-Z (CZ) gates.
    
    Note: The design can optionally incorporate an offline pre-calibration to adjust fixed rotation offsets; however,
    such calibration is not implemented here.
    
    Expected input:
      - x: A numpy array of shape (80,), with values normalized in [0.0, 1.0].
    
    Hyperparameters:
      n_qubits (int): Number of qubits in the circuit.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Mirrored Dual-Round Interleaved with Reflective Entanglement feature map.
        
        Args:
            n_qubits (int): Number of qubits (e.g., 10 for a 10-qubit simulator).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Mirrored Dual-Round Interleaved with Reflective Entanglement feature map.
        
        The procedure is as follows:
          1. Divide the 80-dimensional input into two groups of 40 features each.
             For each qubit, the first round encodes 4 features sequentially from the first group using cyclic Pauli rotations.
             The second round encodes 4 features from the second group in reverse qubit order, also using cyclic Pauli rotations.
          2. Apply a global Hadamard layer to all qubits to create a uniform superposition.
          3. Introduce entanglement in two stages:
             a. A cyclic ring of CNOT gates coupling adjacent qubits.
             b. A reflective entanglement stage connecting mirror qubit pairs via CZ gates.
        
        Args:
            x (np.ndarray): Input feature vector with shape (80,). In general, its length should be 8*n_qubits.
        """
        total_features: int = x.shape[0]
        required_features: int = 8 * self.n_qubits
        if total_features != required_features:
            raise ValueError(f"Expected input feature vector of length {required_features}, got {total_features}.")
        
        # Determine the number of features assigned per round for each qubit
        features_per_round: int = total_features // (2 * self.n_qubits)  # should be 4 for 80 features and 10 qubits
        
        # Define the cyclic order of rotation gates
        rotation_funcs = [qml.RX, qml.RY, qml.RZ]
        
        # ----------------------- First Round Encoding -----------------------
        # Each qubit encodes features from the first half (indices 0 to total_features/2 - 1) sequentially
        for qubit in range(self.n_qubits):
            start_idx = qubit * features_per_round
            for j in range(features_per_round):
                angle: float = np.pi * x[start_idx + j]
                # Select rotation gate in a cyclic manner: for j=0 -> RX, j=1 -> RY, j=2 -> RZ, j=3 -> RX, etc.
                rotation_gate = rotation_funcs[j % len(rotation_funcs)]
                rotation_gate(phi=angle, wires=[qubit])
        
        # ----------------------- Second Round Encoding (Mirrored) -----------------------
        # Second half of features (indices total_features/2 to total_features - 1) 
        # are divided among qubits in reversed order: the first qubit gets the last block, the last qubit gets the first block.
        second_half = total_features // 2  # starting index for the second group
        for qubit in range(self.n_qubits):
            # Determine the mirrored block index: qubit 0 gets the last block, qubit n_qubits-1 gets the first block
            mirrored_block_index = (self.n_qubits - 1) - qubit
            block_start = second_half + mirrored_block_index * features_per_round
            for j in range(features_per_round):
                angle: float = np.pi * x[block_start + j]
                # Continue the cyclic rotation sequence from the first round
                rotation_gate = rotation_funcs[(j + features_per_round) % len(rotation_funcs)]
                rotation_gate(phi=angle, wires=[qubit])
        
        # ----------------------- Global Hadamard Layer -----------------------
        # Apply Hadamard to every qubit to create uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # ----------------------- Entanglement Stages -----------------------
        # Stage 1: Cyclic ring of CNOT gates
        for qubit in range(self.n_qubits):
            target = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])
        
        # Stage 2: Reflective entanglement connecting mirror qubit pairs via CZ gates
        # For an even number of qubits, pair qubit i with qubit (n_qubits - 1 - i)
        for qubit in range(self.n_qubits // 2):
            mirror = self.n_qubits - 1 - qubit
            qml.CZ(wires=[qubit, mirror])
        
        # Optional: Insert pre-calibration rotation offsets based on device characterization as needed (not implemented).