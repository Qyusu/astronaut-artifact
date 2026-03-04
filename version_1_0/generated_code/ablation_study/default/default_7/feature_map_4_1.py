import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MultiSelectiveInterBlockEntanglementWithPiecewiseScalingFeatureMap(BaseFeatureMap):
    """
    Multi-Selective Inter-Block Entanglement with Piecewise Scaling feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into eight blocks of 10 features each.
    For each block, fixed min–max normalization is applied to each feature. A piecewise linear scaling function
    f(x) is then used to map the normalized feature to a rotation angle for an RY gate:

               f(x) = { 2π * x,    if x ≤ 0.7
                        1.5π * x,  if x > 0.7 }

    After the rotations in each block, an intra-block entanglement layer is applied using a CNOT ladder
    to capture local correlations. Additionally, selective inter-block entanglement layers are applied
    between specific blocks (namely, between blocks 2–3, 4–5, and 6–7) using CZ gates in a predetermined
    pattern to integrate global correlations.

    Optionally, an error mitigation layer (e.g., Bit Flip Tolerance) can be applied after state preparation.

    The overall circuit is given by:

      Φ(x) = ( ∏_{l∈{2,4,6}} E_{CZ}^{(l,l+1)} ) ( ∏_{l=1}^{8} [ E_{CNOT}^{(l)} ⋅ ( ⨂_{j=1}^{10} R_y(f(x_{10(l-1)+j}) ) ] ) |0⟩^(⊗10)

    where the piecewise function f(x) is defined as above and the input x is an 80-dimensional vector.
    """
    def __init__(self, 
                 n_qubits: int = 10, 
                 num_blocks: int = 8, 
                 normalization_min: float = 0.0, 
                 normalization_max: float = 1.0, 
                 apply_error_mitigation: bool = False) -> None:
        """
        Initialize the Multi-Selective Inter-Block Entanglement with Piecewise Scaling feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            num_blocks (int, optional): Number of blocks to partition the input. Default is 8 (implying 80 features total).
            normalization_min (float, optional): Minimum value for fixed min–max normalization. Default is 0.0.
            normalization_max (float, optional): Maximum value for fixed min–max normalization. Default is 1.0.
            apply_error_mitigation (bool, optional): Whether to apply an optional fixed error mitigation layer (BFT).
                                                     Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_blocks: int = num_blocks
        self.normalization_min: float = normalization_min
        self.normalization_max: float = normalization_max
        self.apply_error_mitigation: bool = apply_error_mitigation

        if self.normalization_max == self.normalization_min:
            raise ValueError("normalization_max and normalization_min must be different.")

        # Ensure that the total number of features is 80
        if self.n_qubits * self.num_blocks != 80:
            raise ValueError(f"Invalid configuration: n_qubits * num_blocks must equal 80. Received {self.n_qubits} * {self.num_blocks} != 80.")

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Multi-Selective Inter-Block Entanglement with Piecewise Scaling feature map.

        The circuit performs the following steps for each of the eight blocks:
          1. For each feature in the block, apply fixed min–max normalization:
                  normalized = (x - normalization_min) / (normalization_max - normalization_min)
          2. Compute the rotation angle using a piecewise linear scaling function f(x):
                  if normalized ≤ 0.7: theta = 2π * normalized
                  else:             theta = 1.5π * normalized
          3. Apply an RY rotation on the corresponding qubit with the computed angle.
          4. Apply an intra-block entanglement layer via a CNOT ladder across adjacent qubits.
          5. After blocks 2, 4, and 6 (i.e., block indices 1, 3, and 5), apply a selective inter-block entanglement
             layer using CZ gates in a fixed pattern to link the blocks.

        Optionally, if error mitigation is enabled, apply a fixed error mitigation layer after state preparation.

        Args:
            x (np.ndarray): An 80-dimensional input vector.
        """
        # Process each block sequentially
        for block in range(self.num_blocks):
            # Apply piecewise-scaled RY rotations for the current block
            for qubit in range(self.n_qubits):
                feature_index: int = block * self.n_qubits + qubit
                # Fixed min–max normalization
                normalized_value: float = (x[feature_index] - self.normalization_min) / (self.normalization_max - self.normalization_min)

                # Apply piecewise linear scaling
                if normalized_value <= 0.7:
                    theta: float = 2 * np.pi * normalized_value
                else:
                    theta: float = 1.5 * np.pi * normalized_value

                # Apply the RY rotation
                qml.RY(phi=theta, wires=[qubit])
            
            # Intra-block entanglement: apply a CNOT ladder across adjacent qubits
            for wire in range(self.n_qubits - 1):
                qml.CNOT(wires=[wire, wire + 1])
            
            # Selective inter-block entanglement is applied after blocks 2, 4, and 6 (0-indexed: 1, 3, 5)
            if block in {1, 3, 5}:
                # Example fixed pattern: connect qubits in two halves via CZ gates
                half: int = self.n_qubits // 2
                for j in range(half):
                    qml.CZ(wires=[j, j + half])
        
        # Optional error mitigation layer (e.g., Bit Flip Tolerance) applied after state preparation
        if self.apply_error_mitigation:
            for qubit in range(self.n_qubits):
                # Applying an identity gate as a placeholder for error mitigation
                qml.Identity(wires=[qubit])
