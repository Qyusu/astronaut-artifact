import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Quantum feature map implementing Nested Interleaved Pauli Encoding with Hybrid Entanglement Layers.

    In this design, the 80-dimensional input (for a 10-qubit system) is divided into four subsets of 20 features each.
    Each subset is further split into two mini-blocks of 10 features (mini-block size equals the number of qubits).
    For each mini-block, every qubit is rotated using a cyclic sequence of Pauli gates (RX, RY, and RZ) with rotation
    angles determined as lambda_scaling * π times the corresponding feature value. 

    After encoding the first mini-block (E^(1)) of a subset, a dedicated hybrid entanglement layer is applied, which
    combines local entanglement via nearest-neighbor CZ gates (forming a ring) with a global all-to-all CZ entangler.
    Following that, the second mini-block (E^(2)) is encoded. Once all four subsets have been processed, a final
    global entanglement layer is applied across all qubits to merge the encoded information.

    The overall circuit is given by:

      |Φ(x)⟩ = U_global [ ⨂_{l=1}^{4} ( E_l^(2) · U_ent^(l) · E_l^(1) ) ] |0⟩^(⊗n),

    where for each subset l:
      E_l^(1) = ∏_{j=1}^{10} R_{axis(l,j)}(lambda_scaling·π·x_{20(l-1)+j}),
      E_l^(2) = ∏_{j=11}^{20} R_{axis(l,j)}(lambda_scaling·π·x_{20(l-1)+j}),
      U_ent^(l) = U_local^(l) · U_global^(l),
    and the rotation axes follow a cyclic pattern: RX, RY, RZ, RX, ...

    Note: For a 10-qubit system, the input dimension must be 8*10 = 80.
    """

    def __init__(self, n_qubits: int, lambda_scaling: float = 1.0) -> None:
        """Initialize the Nested Interleaved Pauli Encoding feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input this should be 10.
            lambda_scaling (float, optional): Scaling parameter λ for rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_subsets: int = 4  # Four subsets of features
        self.mini_block_size: int = n_qubits  # Each mini-block contains as many features as there are qubits (e.g., 10)
        self.input_dim: int = 8 * n_qubits  # Total input dimension must equal 8*n_qubits (e.g., 80)
        self.lambda_scaling: float = lambda_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Nested Interleaved Pauli Encoding with Hybrid Entanglement Layers feature map.

        Args:
            x (np.ndarray): Input data with shape (8*n_qubits,), e.g., (80,) for a 10-qubit system.
        """
        # Verify the input dimensions
        if x.shape[0] != self.input_dim:
            raise ValueError(f"Input dimension mismatch: expected {self.input_dim} features, got {x.shape[0]}.")

        # Process each of the 4 subsets (each with 20 features: 2 mini-blocks of size mini_block_size)
        for subset in range(self.n_subsets):
            base_idx = subset * 2 * self.mini_block_size  # starting index for the current subset
            
            # First mini-block encoding: E^(1) using features [base_idx, base_idx + mini_block_size - 1]
            for qubit in range(self.n_qubits):
                feature_idx = base_idx + qubit
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                # Apply cyclic Pauli rotations: cycle through RX, RY, RZ
                if (qubit % 3) == 0:
                    qml.RX(phi=angle, wires=[qubit])
                elif (qubit % 3) == 1:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
            
            # Hybrid Entanglement Layer for the current subset: U_ent^(l)
            # Local entanglement: nearest-neighbor CZ gates in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            # Global entanglement: all-to-all CZ gates
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])
            
            # Second mini-block encoding: E^(2) using features [base_idx + mini_block_size, base_idx + 2*mini_block_size - 1]
            for qubit in range(self.n_qubits):
                feature_idx = base_idx + self.mini_block_size + qubit
                angle = self.lambda_scaling * np.pi * x[feature_idx]
                if (qubit % 3) == 0:
                    qml.RX(phi=angle, wires=[qubit])
                elif (qubit % 3) == 1:
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])

        # Final global entanglement layer: applied across all qubits to merge feature information
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
