import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Standardized Disjoint Block Encoding with Star Entanglement Feature Map.

    In this design, the 80-dimensional input is divided into disjoint blocks, with each of the n_qubits
    (expected to be 10) receiving 8 unique features. For each qubit the encoding is performed in a fixed order,
    applying an R_y rotation followed by an R_z rotation for each feature, where the rotation angles are scaled
    by per-qubit factors (α_i for R_y and β_i for R_z) that are predetermined using robust statistical metrics.
    After encoding, a star entanglement layer is applied, where a designated central qubit (default qubit 0)
    is entangled via Controlled-Z gates with every other qubit, promoting global correlations across the circuit.
    These operations can be repeated over multiple layers to enhance the expressiveness of the quantum state.

    The circuit overall implements:

      |Φ(x)⟩ = (∏_{l=1}^{L} U_star ⨂_{i=1}^{n_qubits} [∏_{j=1}^{block_size} R_z(β_i * x_{8(i-1)+j}) R_y(α_i * x_{8(i-1)+j})]) |0⟩^(\otimes n_qubits),

    where U_star denotes the star entanglement operator that entangles the central qubit with all others.
    """
    
    def __init__(self, n_qubits: int, n_layers: int = 3, central_qubit: int = 0, 
                 alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Standardized Disjoint Block Encoding with Star Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. For 80 features, n_qubits must evenly divide 80 (e.g. 10 qubits).
            n_layers (int, optional): Number of encoding-entanglement layers to apply. Defaults to 3.
            central_qubit (int, optional): The designated central qubit for star entanglement. Defaults to 0.
            alpha_vals (list, optional): List of scaling factors (α) for R_y rotations (one per qubit). Defaults to ones.
            beta_vals (list, optional): List of scaling factors (β) for R_z rotations (one per qubit). Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.central_qubit: int = central_qubit

        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly distributed among {self.n_qubits} qubits.")
        self.block_size: int = total_features // self.n_qubits

        # Initialize scaling factors for each qubit if not provided
        if alpha_vals is None:
            self.alpha_vals = [1.0 for _ in range(self.n_qubits)]
        else:
            if len(alpha_vals) != self.n_qubits:
                raise ValueError(f"alpha_vals must be a list of length {self.n_qubits}.")
            self.alpha_vals = alpha_vals

        if beta_vals is None:
            self.beta_vals = [1.0 for _ in range(self.n_qubits)]
        else:
            if len(beta_vals) != self.n_qubits:
                raise ValueError(f"beta_vals must be a list of length {self.n_qubits}.")
            self.beta_vals = beta_vals

        # Validate the central qubit index
        if not (0 <= self.central_qubit < self.n_qubits):
            raise ValueError(f"central_qubit must be in the range [0, {self.n_qubits - 1}].")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Standardized Disjoint Block Encoding with Star Entanglement feature map.

        The 80-dimensional input vector is partitioned into n_qubits disjoint blocks. For each layer, the following steps are executed:
          1. Local encoding on each qubit: For each feature in its block, apply an R_y rotation (scaled by α_i) followed by an R_z rotation (scaled by β_i).
          2. Star entanglement: The designated central qubit is entangled with every other qubit via Controlled-Z gates.

        Args:
            x (np.ndarray): Input data, an 80-dimensional vector.

        Raises:
            ValueError: If the input vector does not have 80 dimensions.
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Repeat the encoding and entanglement layers
        for layer in range(self.n_layers):
            # Local encoding for each qubit
            for qubit in range(self.n_qubits):
                start_idx = qubit * self.block_size
                end_idx = start_idx + self.block_size
                block = x[start_idx:end_idx]
                
                # For each feature in the block, apply a fixed sequence: R_y then R_z
                for feature in block:
                    qml.RY(phi=self.alpha_vals[qubit] * feature, wires=[qubit])
                    qml.RZ(phi=self.beta_vals[qubit] * feature, wires=[qubit])
            
            # Star entanglement: Use the central qubit to control entanglement with all other qubits
            for qubit in range(self.n_qubits):
                if qubit != self.central_qubit:
                    qml.CZ(wires=[self.central_qubit, qubit])
