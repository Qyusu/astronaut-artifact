import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class FixedQubitReorderingEnhancedMap(BaseFeatureMap):
    """Fixed Qubit Reordering Enhanced Map feature map.

    This feature map implements a fixed, non-trainable quantum feature mapping that reorders the input
    80 PCA features using a fixed permutation π (typically optimized via explained variance) and splits them
    into four non-overlapping segments (layers) of 20 features each. In each layer ℓ (ℓ = 0, 1, 2, 3), every qubit i (i = 0, …, n_qubits-1)
    undergoes sequential rotations: an R_y rotation with angle 2π · x_{π(20ℓ + 2i + 1)} followed by an R_z rotation with angle 2π · x_{π(20ℓ + 2i + 2)}.
    After the rotations, a global Hadamard transform is applied to mix the qubit states. Nearest-neighbor entanglement
    is then established via a block of CNOT gates, which is further enhanced by an inverse-nearest-neighbor entanglement
    layer. Finally, a fixed qubit reordering operator U_q is applied to permute the qubit registers before the next layer,
    ensuring that subsequent layers access novel interactions between features.

    The overall circuit transformation is given by:

      |Φ(x)⟩ = ∏ₗ₌₀³ [ U_q • U_inv • U_ent ( H^(⊗ n_qubits) • ( ⨂₍i=0₎^(n_qubits-1) R_z(2π · x_{π(20ℓ+2i+2)}) R_y(2π · x_{π(20ℓ+2i+1)}) ) ) ] |0⟩^(⊗ n_qubits)

    where:
      - U_ent implements nearest-neighbor entanglement via sequential CNOT gates,
      - U_inv implements a shallow inverse-nearest-neighbor entanglement layer,
      - U_q is a fixed qubit reordering operator implemented via SWAP gates.

    Args:
        n_qubits (int): Number of qubits in the circuit (default is 10).
        n_layers (int): Number of layers (default is 4), so that the input feature vector length must be 2 * n_qubits * n_layers (i.e., 80 for 10 qubits and 4 layers).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the fixed permutation ordering of PCA features.
                                       If None, a fixed permutation is generated for reproducibility.
        qubit_permutation (np.ndarray): A 1D numpy array of length n_qubits representing the fixed qubit reordering
                                          to be applied after each layer. If None, a default permutation is used.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, qubit_permutation: np.ndarray = None) -> None:
        """Initialize the Fixed Qubit Reordering Enhanced Map feature map.

        Args:
            n_qubits (int): Number of qubits (default: 10).
            n_layers (int): Number of layers (default: 4).
            base_permutation (np.ndarray): Optional 1D numpy array of length 80 representing the fixed permutation for features.
            qubit_permutation (np.ndarray): Optional 1D numpy array of length n_qubits representing the fixed qubit reordering.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Expected to be 80

        # Initialize fixed feature permutation π
        if base_permutation is None:
            # Generate a fixed permutation for reproducibility
            np.random.seed(42)
            self.base_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.base_permutation = base_permutation

        # Initialize fixed qubit reordering operator U_q
        if qubit_permutation is None:
            # Use a default reordering, e.g., swap adjacent pairs
            self.qubit_permutation = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8])
        else:
            self.qubit_permutation = np.array(qubit_permutation)
            if self.qubit_permutation.shape[0] != self.n_qubits:
                raise ValueError(f"Qubit permutation must be of length {self.n_qubits}.")

        # Pre-compute the list of SWAP operations to implement U_q
        self.qubit_swap_list = self._compute_swap_list(self.qubit_permutation)

    def _compute_swap_list(self, target_permutation: np.ndarray) -> list:
        """Compute a sequence of SWAP operations that will reorder qubits to the target permutation.

        Args:
            target_permutation (np.ndarray): An array of length n_qubits representing the desired qubit order.

        Returns:
            List of tuples, where each tuple (i, j) indicates a SWAP gate between qubits i and j.
        """
        current_order = list(range(self.n_qubits))
        swap_list = []
        for i in range(self.n_qubits):
            if current_order[i] != target_permutation[i]:
                # Find the index j such that current_order[j] is the desired qubit for position i
                j = current_order.index(target_permutation[i])
                swap_list.append((i, j))
                # Swap the entries in current_order to reflect the SWAP operation
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_list

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Fixed Qubit Reordering Enhanced Map.

        The input x must be a 1D numpy array of length 80 (for 10 qubits and 4 layers), with each element
        normalized to the range [0, 1].

        For each layer ℓ (0, 1, 2, 3):
          1. For each qubit i (0, …, n_qubits-1):
             - Apply an R_y rotation with angle 2π * x[π(20ℓ + 2i + 1)]
             - Followed by an R_z rotation with angle 2π * x[π(20ℓ + 2i + 2)]
          2. Apply a global Hadamard layer on all qubits.
          3. Apply nearest-neighbor entanglement (U_ent) via sequential CNOT gates.
          4. Apply an inverse-nearest-neighbor entanglement layer (U_inv) via sequential CNOTs in reverse order.
          5. Apply the fixed qubit reordering operator (U_q) via a sequence of SWAP gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Process each layer
        for ell in range(self.n_layers):
            block_start = 20 * ell  # Each layer uses 20 features
            # Apply sequential rotations on each qubit
            for i in range(self.n_qubits):
                # Compute indices for rotations (convert 1-indexed formula to 0-indexed):
                # R_y uses feature at position: 20ℓ + 2i + 1 -> index = block_start + 2*i (0-indexed)
                # R_z uses feature at position: 20ℓ + 2i + 2 -> index = block_start + 2*i + 1 (0-indexed)
                idx_ry = block_start + 2 * i
                idx_rz = block_start + 2 * i + 1

                # Map through the fixed feature permutation π
                feature_idx_ry = int(self.base_permutation[idx_ry])
                feature_idx_rz = int(self.base_permutation[idx_rz])

                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]

                # Apply the rotations: first R_y then R_z on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply a global Hadamard transform on all qubits
            for wire in range(self.n_qubits):
                qml.Hadamard(wires=[wire])
            
            # U_ent: Nearest-neighbor entanglement via sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # U_inv: Inverse-nearest-neighbor entanglement via sequential CNOT gates in reverse order
            for i in reversed(range(1, self.n_qubits)):
                qml.CNOT(wires=[i, i - 1])
            
            # U_q: Fixed qubit reordering implemented via a sequence of SWAP gates
            for (i, j) in self.qubit_swap_list:
                qml.SWAP(wires=[i, j])
