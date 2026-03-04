import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# New imports can be added below this line if needed


class SeedFeatureMap(BaseFeatureMap):
    """
    Deep Disjoint Block Encoding with Cyclic Ring Entanglement Feature Map.

    This feature map partitions an 80-dimensional input vector into disjoint blocks, assigning each qubit a unique set of features.
    In the default setting, with 10 qubits, each qubit encodes 8 features.

    For each qubit i, the encoding is performed by sequentially applying an R_y rotation followed by an R_z rotation for each feature
    in its block. The rotations are scaled by constant factors α_i and β_i (one per qubit), which are predetermined from robust statistics
    to balance the contributions from different blocks.

    Optionally, a block-level normalization operator (implemented here as a PhaseShift gate) can be applied to each qubit after the
    local rotations to mitigate hardware noise. This is followed by a cyclic ring entanglement layer implemented via CNOT gates
    connecting qubit i to qubit (i+1) mod n_qubits, thereby capturing local correlations. The encoding and entanglement
    layers are repeated for L layers to enhance feature extraction.

    The overall operation on the initial state |0>^(\otimes n_qubits) is given by:

      |Φ(x)⟩ = (∏_{l=1}^{L} U_{ring}  ⨂_{i=1}^{n_qubits} N_i [∏_{j=1}^{block_size} R_y(α_i·x_{i,j}) R_z(β_i·x_{i,j})]) |0>^(\otimes n_qubits),

    where U_{ring} denotes the cyclic ring entanglement operator and N_i is the optional normalization operator for qubit i.
    """

    def __init__(self, n_qubits: int, n_layers: int = 3, apply_normalization: bool = False, norm_angles: list = None,
                 alpha_vals: list = None, beta_vals: list = None) -> None:
        """
        Initialize the Deep Disjoint Block Encoding with Cyclic Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. The input must be evenly divisible by n_qubits (80 mod n_qubits == 0).
            n_layers (int, optional): Number of encoding-entanglement layers to apply. Defaults to 3.
            apply_normalization (bool, optional): Flag to apply a block-level normalization operator. Defaults to False.
            norm_angles (list, optional): List of phase angles (one per qubit) for normalization. If None and apply_normalization is True,
                                          defaults to a list of zeros.
            alpha_vals (list, optional): List of scaling factors α (one per qubit) for R_y rotations. Defaults to ones.
            beta_vals (list, optional): List of scaling factors β (one per qubit) for R_z rotations. Defaults to ones.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.apply_normalization: bool = apply_normalization

        total_features = 80
        if total_features % self.n_qubits != 0:
            raise ValueError(f"80 features cannot be evenly distributed among {self.n_qubits} qubits.")
        self.block_size: int = total_features // self.n_qubits

        # Set normalization angles if normalization is to be applied
        if self.apply_normalization:
            if norm_angles is None:
                # Default normalization: no phase shift
                self.norm_angles = [0.0 for _ in range(self.n_qubits)]
            else:
                if len(norm_angles) != self.n_qubits:
                    raise ValueError(f"norm_angles must be a list of length {self.n_qubits}.")
                self.norm_angles = norm_angles

        # Initialize scaling factors for rotations per qubit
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

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Deep Disjoint Block Encoding with Cyclic Ring Entanglement feature map.

        The 80-dimensional input vector is partitioned into n_qubits disjoint blocks. For each layer, the following operations are applied:
          1. Local encoding on each qubit: for each feature in its block, perform an R_y rotation (scaled by α) followed by an R_z
             rotation (scaled by β).
          2. Optionally, apply a block-level normalization operator (implemented as a PhaseShift gate) on each qubit.
          3. Apply cyclic ring entanglement: perform a CNOT gate from qubit i to qubit (i+1) mod n_qubits.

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
                
                # For each feature in the block, apply a fixed rotation order: R_y then R_z
                for feature in block:
                    # Apply R_y rotation scaled by α_i
                    qml.RY(phi=self.alpha_vals[qubit] * feature, wires=[qubit])
                    # Apply R_z rotation scaled by β_i
                    qml.RZ(phi=self.beta_vals[qubit] * feature, wires=[qubit])

                # Optionally apply block-level normalization as a PhaseShift gate
                if self.apply_normalization:
                    qml.PhaseShift(phi=self.norm_angles[qubit], wires=[qubit])

            # Apply cyclic ring entanglement: connect qubit i to qubit (i+1) mod n_qubits
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, next_qubit])
