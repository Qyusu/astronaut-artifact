import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Cascaded Map with Final Non-Adjacent Global Entanglement feature map.

    This feature map divides the 80-dimensional PCA-reduced data into eight blocks of 10 features each.
    For each block, the 10 features are linearly scaled by 2π and encoded onto the qubits via RY rotations.
    A fixed intra-block CNOT ladder is then applied to entangle adjacent qubits, capturing local correlations.
    After processing every two blocks, an intermediate global entanglement layer using predetermined CZ gates
    is applied to blend information between adjacent blocks. Finally, a final global non-adjacent entanglement
    layer couples qubits in a predetermined pattern (e.g. pairing block 1 with block 8 and block 2 with block 7)
    to capture long-range, inter-block correlations.

    The overall transformation is given by:

      Φ(x) = E_final ∏ₘ₌₁⁴ [ E_global^(m) ( ∏ₗ₌₁² ( E_CNOT^(2(m-1)+l) ⨂ⱼ₌₁¹⁰ RY(2π⋅x₍₁₀(2(m-1)+l)+j₎) ) ) ] |0⟩^⊗10

    where E_final = ∏_(p,q)∈N CZ(p,q), with N being a set of non-adjacent qubit pairs.
    """
    def __init__(self, n_qubits: int, lambda_val: float = 2 * np.pi, n_blocks: int = 8) -> None:
        """Initialize the Cascaded Map with Final Non-Adjacent Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (for this design, typically 10).
            lambda_val (float, optional): Scaling factor for the RY rotations (default 2π).
            n_blocks (int, optional): Number of blocks to partition the input features (default 8, corresponding to 80 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.lambda_val: float = lambda_val
        self.n_blocks: int = n_blocks
        # Each cascade processes two blocks
        self.n_cascades: int = n_blocks // 2

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The 80-dimensional input x is split into eight blocks (each with n_qubits features).
        For each block:
          - Apply RY rotations with angles 2π*x_j on qubits j (j=0,..,n_qubits-1).
          - Apply a fixed intra-block entanglement via a CNOT ladder over the qubits.
        After every two blocks, an intermediate global entanglement layer is applied using CZ gates
        that pair qubits from the first half with those in the second half. Finally, a final global
        entanglement layer couples non-adjacent qubit pairs (e.g., (0,8), (1,9), (2,5), (3,7), (4,6))
        to capture long-range correlations.

        Args:
            x (np.ndarray): Input feature vector of shape (n_blocks * n_qubits, ).

        Raises:
            ValueError: If the input feature vector does not have the expected number of features.
        """
        expected_features = self.n_blocks * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}")

        # Process cascades: each cascade comprises two blocks of encoding and intra-block entanglement
        for cascade in range(self.n_cascades):
            # Process two sequential blocks in the current cascade
            for block_offset in range(2):
                block_index = 2 * cascade + block_offset
                start_idx = block_index * self.n_qubits
                # Encode features from the current block onto qubits using RY rotations
                for q in range(self.n_qubits):
                    angle = self.lambda_val * x[start_idx + q]
                    qml.RY(phi=angle, wires=[q])
                
                # Apply an intra-block entanglement using a fixed CNOT ladder
                for ctrl in range(self.n_qubits - 1):
                    qml.CNOT(wires=[ctrl, ctrl + 1])
            
            # Intermediate global entanglement layer:
            # Pair each qubit in the first half with the corresponding qubit in the second half
            for i in range(self.n_qubits // 2):
                qml.CZ(wires=[i, i + self.n_qubits // 2])
        
        # Final non-adjacent global entanglement layer:
        # For example, for a 10-qubit circuit, use the following predetermined CZ pairs
        final_pairs = [(0, 8), (1, 9), (2, 5), (3, 7), (4, 6)]
        for (p, q) in final_pairs:
            qml.CZ(wires=[p, q])
