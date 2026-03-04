import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Double Global Enhancer Cascaded Map feature map.

    This feature map is designed to capture both local and long-range correlations in an 80-dimensional
    feature space. The 80 input features (obtained via PCA) are divided into eight blocks of 10 features each.
    For each block:
      - Each feature is linearly scaled by 2π and encoded on a qubit using an RY rotation.
      - A fixed intra-block entanglement is created using a CNOT ladder over the 10 qubits.
    After processing every pair of blocks (i.e. in each cascade), an intermediate global entanglement layer
    is applied using CZ gates that couple qubits in the first half with those in the second half.
    Finally, a dedicated final global entanglement layer couples outer and inner qubits using pre-determined
    CZ gate pairs to link distant features.

    The overall operation is given by:
    Φ(x) = E_final [ ∏_(m=1)^4 ( E_global^(m) ∏_(l=1)^2 (E_CNOT^(2(m-1)+l) ⨂_(j=1)^10 RY(2π * x_[10(2(m-1)+l)+j]) ) ) ] |0>^(⊗10),
    with E_final = ∏_(i,j)∈M CZ(i,j) where M is the set of final qubit pairs.
    """
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Double Global Enhancer Cascaded Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 in the current simulator).
            lambda_val (float, optional): Scaling factor for the RY rotations (default: 2π).
            n_blocks (int, optional): Number of blocks for partitioning the input features (default: 8 for 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks
        # Each cascade processes two blocks
        self.n_cascades: int = n_blocks // 2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Double Global Enhancer Cascaded Map feature map.

        The procedure is as follows:
          1. Divide the 80-dimensional input into eight blocks (each containing n_qubits features).
          2. For each block:
             - Apply RY rotations on each qubit using angles scaled by (2π * feature).
             - Apply an intra-block entanglement layer using a fixed CNOT ladder.
          3. After every pair of blocks (i.e., per cascade), apply an intermediate global entanglement layer
             by pairing each qubit in the first half with the corresponding qubit in the second half using CZ gates.
          4. Finally, apply a final global entanglement layer that couples outer and inner qubits using
             a predetermined set of CZ gate pairs.

        Args:
            x (np.ndarray): Input feature vector of shape (n_blocks * n_qubits, ), expected to be 80-dimensional.

        Raises:
            ValueError: If the input feature vector does not have the expected number of features.
        """
        expected_features = self.n_blocks * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Process each cascade which consists of two blocks
        for cascade in range(self.n_cascades):
            # Process the two blocks in the current cascade
            for block_offset in range(2):
                block_index = 2 * cascade + block_offset
                start_idx = block_index * self.n_qubits
                # Encode the features onto the qubits using RY rotations
                for q in range(self.n_qubits):
                    angle = self.lambda_val * x[start_idx + q]
                    qml.RY(phi=angle, wires=[q])
                
                # Apply intra-block entanglement using a CNOT ladder
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
            
            # Intermediate global entanglement layer:
            # Pair each qubit in the first half with the corresponding qubit in the second half
            half = self.n_qubits // 2
            for i in range(half):
                qml.CZ(wires=[i, i + half])
        
        # Final global entanglement layer:
        # Couple outer and inner qubits using a predetermined set of CZ pairs.
        # Here, we choose pairs that link the outermost qubits with the innermost ones.
        final_pairs = [(0, 9), (1, 8), (2, 7), (3, 6), (4, 5)]
        for (i, j) in final_pairs:
            qml.CZ(wires=[i, j])
