import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Adaptive Multi-Layer Disjoint Encoding with Fully-Connected Entanglement and Non-Uniform Rotation Scheduling Feature Map.

    This feature map evenly partitions an 80-dimensional PCA-reduced input into disjoint blocks, assigning each qubit a block of features.
    In the default setting with 10 qubits, each qubit encodes 8 features in their natural order.
    For each qubit and each encoding layer, an adaptive decision is made for the rotation ordering based on the dispersion
    (standard deviation) of the block's features. If the dispersion is high (greater than or equal to a threshold), the
    standard ordering (R_y followed by R_z) is used; otherwise, the ordering is reversed (R_z then R_y). After the local
    rotations, a fully-connected entanglement layer is applied by executing controlled-Z (CZ) gates between every pair
    of qubits.

    The circuit implements the following operation:

      |Φ(x)⟩ = (∏_{l=1}^{L} U_{FC}  ⨂_{i=1}^{n_qubits} ∏_{j=1}^{block_size} [
                        R_y(α_{i,j}·x_{block(i,j)}) R_z(β_{i,j}·x_{block(i,j)})  if dispersion high,
                        R_z(β_{i,j}·x_{block(i,j)}) R_y(α_{i,j}·x_{block(i,j)})  if dispersion low
                  ]) |0⟩^(⊗n_qubits),

    where U_{FC} = ∏_{i<j} CZ_{ij} is the fully-connected entanglement operator and block(i,j) returns the j-th feature
    in the i-th block of the 80-dimensional input.
    """

    def __init__(self, n_qubits: int, n_layers: int = 3, dispersion_threshold: float = 0.1, alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Adaptive Multi-Layer Disjoint Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. The input is expected to be evenly split among qubits (80 must be divisible by n_qubits).
            n_layers (int, optional): The number of encoding-entanglement layers. Defaults to 3.
            dispersion_threshold (float, optional): Threshold for dispersion to decide rotation ordering. Defaults to 0.1.
            alpha_vals (list, optional): Nested list of scaling factors for R_y rotations with shape (n_qubits, block_size).
                                         If None, defaults to ones.
            beta_vals (list, optional): Nested list of scaling factors for R_z rotations with shape (n_qubits, block_size).
                                        If None, defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.dispersion_threshold: float = dispersion_threshold

        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly distributed among {self.n_qubits} qubits.")

        self.block_size: int = total_features // self.n_qubits

        # Initialize rotation scaling factors for each qubit if not provided
        if alpha_vals is None:
            self.alpha_vals = [[1.0 for _ in range(self.block_size)] for _ in range(self.n_qubits)]
        else:
            if len(alpha_vals) != self.n_qubits:
                raise ValueError(f"alpha_vals must be a list of length {self.n_qubits}.")
            for i in range(self.n_qubits):
                if len(alpha_vals[i]) != self.block_size:
                    raise ValueError(f"For qubit {i+1}, alpha_vals must contain {self.block_size} scaling factors.")
            self.alpha_vals = alpha_vals

        if beta_vals is None:
            self.beta_vals = [[1.0 for _ in range(self.block_size)] for _ in range(self.n_qubits)]
        else:
            if len(beta_vals) != self.n_qubits:
                raise ValueError(f"beta_vals must be a list of length {self.n_qubits}.")
            for i in range(self.n_qubits):
                if len(beta_vals[i]) != self.block_size:
                    raise ValueError(f"For qubit {i+1}, beta_vals must contain {self.block_size} scaling factors.")
            self.beta_vals = beta_vals

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Multi-Layer Disjoint Encoding feature map.

        The 80-dimensional input vector is evenly divided into disjoint blocks (one per qubit). For each encoding layer and for each
        qubit, the dispersion of its block is computed. Based on this dispersion, the rotation ordering is selected adaptively:
           - If the block dispersion (standard deviation) is high (>= dispersion_threshold), apply R_y followed by R_z.
           - If it is low, apply R_z followed by R_y.
        Subsequently, a fully-connected entanglement is performed using controlled-Z gates between every pair of qubits.

        Args:
            x (np.ndarray): An 80-dimensional input vector.

        Raises:
            ValueError: If the input vector does not have 80 dimensions.
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        for layer in range(self.n_layers):
            # Apply local rotations for each qubit
            for qubit in range(self.n_qubits):
                start_idx = qubit * self.block_size
                end_idx = start_idx + self.block_size
                block = x[start_idx:end_idx]

                # Compute the dispersion (standard deviation) of the block
                dispersion = np.std(block)

                # Decide rotation ordering adaptively based on dispersion
                standard_order = dispersion >= self.dispersion_threshold

                # For each feature in the block, apply rotations with scaling factors
                for j in range(self.block_size):
                    angle = x[start_idx + j]
                    if standard_order:
                        # Standard ordering: R_y then R_z
                        qml.RY(phi=self.alpha_vals[qubit][j] * angle, wires=[qubit])
                        qml.RZ(phi=self.beta_vals[qubit][j] * angle, wires=[qubit])
                    else:
                        # Reversed ordering: R_z then R_y
                        qml.RZ(phi=self.beta_vals[qubit][j] * angle, wires=[qubit])
                        qml.RY(phi=self.alpha_vals[qubit][j] * angle, wires=[qubit])

            # Apply fully-connected entanglement: controlled-Z between every pair of qubits
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
