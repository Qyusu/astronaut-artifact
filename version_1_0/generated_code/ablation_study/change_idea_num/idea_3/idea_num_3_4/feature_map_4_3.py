import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class IntegratedReorderingAndDualPermutationEnhancedMap(BaseFeatureMap):
    """Integrated Reordering and Dual-Permutation Enhanced Map feature map.

    This feature map enhances expressiveness by combining a dual-objective fixed permutation with a fixed qubit reordering.
    The 80 PCA features (assumed normalized to [0,1]) are first ordered using a dual-objective permutation (π*) that is
    computed based on explained variance and correlation metrics. The ordered features are split into four non-overlapping
    layers (each containing 20 features). In each layer ℓ (ℓ = 0,...,3) and for each qubit i (i = 0,...,n_qubits-1),
    the qubit is rotated sequentially: an R_y rotation with angle 2π·x_{π*(20ℓ+2i+1)} (converted to 0-indexing) followed by
    an R_z rotation with angle 2π·x_{π*(20ℓ+2i+2)}. A global Hadamard transform (H^(⊗n_qubits)) is then applied to
    mix the qubit states, followed by standard nearest-neighbor entanglement (U_ent) via sequential CNOT gates and an extra
    shallow ring entanglement (U_ring) that connects the last qubit back to the first. Finally, a fixed qubit reordering
    operator (U_q), implemented via SWAP gates, is applied to permute the qubit registers between layers, ensuring that
    subsequent layers can exploit novel interactions in accordance with hardware connectivity.

    Overall, the circuit implements
        |Φ(x)⟩ = ∏ₗ₌₀³ [ U_q · U_ring · U_ent ( H^(⊗n_qubits) · ( ⨂ᵢ₌₀⁹ R_z(2π·x_{π*(20ℓ+2i+2)}) R_y(2π·x_{π*(20ℓ+2i+1)}) ) ) ] |0⟩^(⊗n_qubits)

    Args:
        n_qubits (int): Number of qubits in the circuit (default: 10).
        n_layers (int): Number of layers (default: 4). The input feature vector must have length 2 * n_qubits * n_layers (80 by default).
        base_permutation (np.ndarray): A 1D numpy array of length 80 representing the dual-objective fixed permutation π*.
                                       If None, a fixed permutation is generated for reproducibility.
        qubit_permutation (np.ndarray): A 1D numpy array of length n_qubits representing the fixed qubit reordering to be applied
                                          between layers. If None, a default permutation is used.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 4, base_permutation: np.ndarray = None, qubit_permutation: np.ndarray = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.total_features: int = 2 * self.n_qubits * self.n_layers  # Expected to be 80 for 10 qubits and 4 layers

        # Initialize the dual-objective fixed permutation π*
        if base_permutation is None:
            np.random.seed(42)
            self.dual_permutation: np.ndarray = np.random.permutation(self.total_features)
        else:
            base_permutation = np.array(base_permutation)
            if base_permutation.shape[0] != self.total_features:
                raise ValueError(f"Base permutation must be of length {self.total_features}.")
            self.dual_permutation = base_permutation

        # Initialize the fixed qubit reordering operator U_q
        if qubit_permutation is None:
            # Default fixed qubit reordering (example: swapping adjacent pairs)
            self.qubit_permutation = np.array([1, 0, 3, 2, 5, 4, 7, 6, 9, 8])
        else:
            self.qubit_permutation = np.array(qubit_permutation)
            if self.qubit_permutation.shape[0] != self.n_qubits:
                raise ValueError(f"Qubit permutation must be of length {self.n_qubits}.")

        # Pre-compute the list of SWAP operations to implement U_q
        self.qubit_swap_list = self._compute_swap_list(self.qubit_permutation)

    def _compute_swap_list(self, target_permutation: np.ndarray) -> list:
        """Compute a sequence of SWAP operations to reorder qubits to the target permutation.

        Args:
            target_permutation (np.ndarray): Array of desired qubit order (length n_qubits).

        Returns:
            List of tuples, each representing a SWAP gate between two qubits.
        """
        current_order = list(range(self.n_qubits))
        swap_list = []
        for i in range(self.n_qubits):
            if current_order[i] != target_permutation[i]:
                j = current_order.index(target_permutation[i])
                swap_list.append((i, j))
                current_order[i], current_order[j] = current_order[j], current_order[i]
        return swap_list

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Integrated Reordering and Dual-Permutation Enhanced Map.

        The input x should be a 1D numpy array of length 80 (for 10 qubits and 4 layers),
        with each element normalized to the range [0, 1].

        For each layer ℓ (0, 1, 2, 3):
          1. For each qubit i (0 to n_qubits-1):
             - Apply an R_y rotation with angle 2π * x[π*(20ℓ + 2i + 1)] (0-indexed as 20ℓ + 2i)
             - Followed by an R_z rotation with angle 2π * x[π*(20ℓ + 2i + 2)] (0-indexed as 20ℓ + 2i + 1)
          2. Apply a global Hadamard transform on all qubits.
          3. Apply U_ent: nearest-neighbor entanglement via sequential CNOT gates.
          4. Apply U_ring: a shallow ring entanglement connecting the last qubit to the first.
          5. Apply U_q: fixed qubit reordering via a sequence of SWAP gates.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of length {self.total_features}, but got {x.shape[0]}.")

        # Loop over each layer
        for ell in range(self.n_layers):
            block_start = 20 * ell  # Each layer uses 20 features
            # Apply dual-axis rotations for each qubit
            for i in range(self.n_qubits):
                idx_ry = block_start + 2 * i      # Corresponds to π*(20ℓ + 2i + 1) in 1-indexed form, 0-indexed here
                idx_rz = block_start + 2 * i + 1  # Corresponds to π*(20ℓ + 2i + 2) in 1-indexed form
                
                # Map feature indices through the dual-objective permutation π*
                feature_idx_ry = int(self.dual_permutation[idx_ry])
                feature_idx_rz = int(self.dual_permutation[idx_rz])
                
                # Compute rotation angles
                angle_ry = 2 * np.pi * x[feature_idx_ry]
                angle_rz = 2 * np.pi * x[feature_idx_rz]
                
                # Apply rotations on qubit i
                qml.RY(phi=angle_ry, wires=[i])
                qml.RZ(phi=angle_rz, wires=[i])
            
            # Apply global Hadamard transform on all qubits
            for i in range(self.n_qubits):
                qml.Hadamard(wires=[i])
            
            # U_ent: Nearest-neighbor entanglement via sequential CNOT gates
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # U_ring: Extra shallow ring entanglement connecting last qubit to first
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # U_q: Fixed qubit reordering via SWAP gates
            for (i, j) in self.qubit_swap_list:
                qml.SWAP(wires=[i, j])
