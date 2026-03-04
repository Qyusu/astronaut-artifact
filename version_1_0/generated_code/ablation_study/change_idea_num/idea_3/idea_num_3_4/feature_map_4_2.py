import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualObjectivePermutationWithShallowRingEntanglementMap(BaseFeatureMap):
    """Dual-Objective Permutation with Shallow Ring Entanglement Map feature map.

    This feature map uses a dual-objective fixed permutation (π*) that orders the 80 PCA features by considering both
    explained variance and pairwise correlation metrics. The permuted data is segmented into four layers (each with
    20 features), which are mapped onto a 10-qubit circuit. For each layer ℓ (ℓ = 0, 1, 2, 3) and each qubit i (i = 0, …, 9),
    the qubit undergoes an R_y rotation with angle 2π * x_{π*(20ℓ + 2i + 1)} followed by an R_z rotation with angle 2π * x_{π*(20ℓ + 2i + 2)}.
    It is assumed that the input features are normalized to the [0,1] range, so that 2π*x yields a full rotation when appropriate.

    After the dual-axis rotation block, a global Hadamard transform (H^(⊗10)) is applied to create long-range mixing among the qubits.
    Then, a standard nearest-neighbor entanglement operator (U_ent) is enacted via sequential CNOT gates,
    followed by an extra shallow ring entanglement layer (U_ring) that couples the qubits in a closed-loop arrangement.

    The overall circuit implements the transformation:
      |Φ(x)⟩ = ∏ₗ₌₀³ [ U_ring · U_ent ( H^(⊗10) · ( ⨂₍i=0₎⁹ R_z(2π · x_{π*(20ℓ+2i+2)}) R_y(2π · x_{π*(20ℓ+2i+1)}) ) ) ] |0⟩^(⊗10)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector length must be 2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the dual-objective fixed permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None) -> None:
        """Initialize the Dual-Objective Permutation with Shallow Ring Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D array of length 80 representing the fixed dual-objective permutation.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.total_features = 2 * self.n_qubits * self.n_layers  # Should be 80 for 10 qubits and 4 layers

        # Initialize the dual-objective fixed permutation π*
        if base_permutation is None:
            # For reproducibility, generate a fixed permutation using a fixed seed
            np.random.seed(42)
            self.dual_permutation = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Objective Permutation with Shallow Ring Entanglement Map.

        The input x is expected to be a 1D numpy array of length 80 (for 10 qubits and 4 layers), with each element normalized
        to the [0,1] range. For each layer ℓ and each qubit i:
          - Apply an R_y rotation with angle 2π * x[π*(20ℓ + 2i + 1)]
          - Followed by an R_z rotation with angle 2π * x[π*(20ℓ + 2i + 2)]
        Then, apply a global Hadamard transform on all qubits, followed by:
          - U_ent: Nearest-neighbor entanglement via sequential CNOT gates between adjacent qubits (from qubit 0 to 8),
          - U_ring: An extra shallow ring entanglement that couples the last qubit to the first qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            block_start = 20 * ell  # Each layer uses 20 features
            for i in range(self.n_qubits):
                # Compute indices for rotations (using 0-index convention):
                # R_y rotation uses feature at position: 20ℓ + 2i
                # R_z rotation uses feature at position: 20ℓ + 2i + 1
                idx_ry = block_start + 2 * i
                idx_rz = block_start + 2 * i + 1

                # Map indices through the dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the dual-axis rotations on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])

            # Apply a global Hadamard transform (H^(⊗10)) on all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])

            # U_ent: Nearest-neighbor entanglement using sequential CNOT gates (chain from qubit 0 to qubit 8)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])

            # U_ring: Extra shallow ring entanglement connecting the last qubit to the first qubit
            qml.CNOT(wires=[self.n_qubits - 1, 0])
