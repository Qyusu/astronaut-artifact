import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Interleaved Entanglement Eigen Map feature map.

    This feature map uses a robust covariance analysis on an 80-dimensional input to assign overlapping feature
    windows to each qubit and to compute fixed eigenvalue weights that reflect the variance of the features in each window.
    These weights are normalized relative to their maximum value in order to maintain consistent rotation amplitudes.

    The qubit register is first initialized in uniform superposition using Hadamard gates. It is then reoriented using a
    fixed PCA-derived unitary and further mixed by a fixed Walsh-Hadamard transformation. 

    Next, 4 layers are applied. In each layer, the rotation block is divided into three sublayers interleaved with two entanglement
    sublayers. For each qubit the rotations are defined as follows (when using a cyclic permutation of the rotation order):
      - First rotation: a gate with angle = (π/3) * (normalized eigenvalue weight) * (representative feature value).
      - Then an entanglement sublayer (U_ent^(ℓ,1)) is applied.
      - Second rotation: a gate with angle = π * (normalized eigenvalue weight) * (representative feature value).
      - Then another entanglement sublayer (U_ent^(ℓ,2)) is applied.
      - Third rotation: a gate with angle = (π/2) * (normalized eigenvalue weight) * (representative feature value).

    The rotations in each layer are cyclically permuted to balance systematic biases, and the entanglement sublayers are
    implemented using controlled-Z (CZ) gates in interleaved patterns that combine nearest-neighbor and selective long-range couplings.

    The overall transformation is given by:
        Φ(x) = (∏ₗ₌₁⁴ U_ent^(ℓ,2) [ ⨂ⱼ₌₁¹⁰ ( R_{σ^(ℓ)(1)}((π/3)ẇⱼ xⱼ) U_ent^(ℓ,1) R_{σ^(ℓ)(2)}(πẇⱼ xⱼ) U_ent^(ℓ,2) R_{σ^(ℓ)(3)}((π/2)ẇⱼ xⱼ) ) ] )
               U_W U_PCA H^(⊗10)|0⟩^(⊗10),
    where U_PCA is the fixed PCA-derived reorientation unitary, U_W is the Walsh-Hadamard mixing, ẇⱼ are the normalized eigenvalue weights,
    and σ^(ℓ) denotes the cyclic permutation of rotation orders across layers.
    """

    def __init__(self, n_qubits: int, reps: int = 4, window_size: int = 16, pca_unitary: np.ndarray = None) -> None:
        """Initialize the Interleaved Entanglement Eigen Map feature map.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for the simulator).
            reps (int, optional): Number of layers to apply, default is 4.
            window_size (int, optional): Size of the overlapping feature window for each qubit, default is 16.
            pca_unitary (np.ndarray, optional): Fixed PCA-derived reorientation unitary. 
                If None, defaults to the identity matrix of dimension 2^(n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80

        # If no PCA unitary is provided, default to identity
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Interleaved Entanglement Eigen Map feature map.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Step 1: Compute overlapping feature windows and fixed eigenvalue weights
        # For each qubit, assign a window from the input and compute a representative value (median) and a weight (variance)
        weights = []           # Raw eigenvalue weights per qubit
        representatives = []   # Representative feature value per qubit extracted from its window
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0
        
        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            rep = float(np.median(window))
            weight = float(np.var(window))
            representatives.append(rep)
            weights.append(weight)
        
        # Normalize the eigenvalue weights relative to the maximum value
        max_weight = max(weights) if max(weights) != 0 else 1.0
        norm_weights = [w / max_weight for w in weights]
        
        # Step 2: Initial state preparation
        # a) Apply Hadamard gates to all qubits to create a uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # b) Apply the fixed PCA-derived reorientation unitary
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))
        
        # c) Apply the additional fixed Walsh-Hadamard mixing transformation
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # Step 3: Define base rotation gates and their scaling factors
        base_rotations = [qml.RX, qml.RY, qml.RZ]
        rotation_factors = [np.pi / 3, np.pi, np.pi / 2]  # factors for the three rotation sublayers
        
        # Define entanglement sublayers as inline helper functions
        def entangle_A() -> None:
            """Entanglement sublayer A (U_ent^(ℓ,2)): nearest-neighbor entanglement with additional long-range coupling."""
            pairs_A = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
            for (q1, q2) in pairs_A:
                qml.CZ(wires=[q1, q2])
            # Additional long-range coupling
            qml.CZ(wires=[0, self.n_qubits - 1])
        
        def entangle_B() -> None:
            """Entanglement sublayer B (U_ent^(ℓ,1)): alternate pairing and a different long-range coupling."""
            pairs_B = [(1, 2), (3, 4), (5, 6), (7, 8)]
            for (q1, q2) in pairs_B:
                qml.CZ(wires=[q1, q2])
            # Additional long-range coupling
            qml.CZ(wires=[self.n_qubits - 1, 0])
        
        # Step 4: Apply 4 layers of interleaved rotations and entanglement
        for layer in range(self.reps):
            # Global entanglement sublayer A at the beginning of the layer
            entangle_A()
            
            # Determine the cyclic permutation of rotation order for this layer
            rotation_order = [base_rotations[(layer + i) % 3] for i in range(3)]
            
            # First rotation sublayer: apply rotation_order[0] with angle factor π/3
            for qubit in range(self.n_qubits):
                angle = rotation_factors[0] * norm_weights[qubit] * representatives[qubit]
                rotation_order[0](phi=angle, wires=[qubit])
            
            # Entanglement sublayer B
            entangle_B()
            
            # Second rotation sublayer: apply rotation_order[1] with angle factor π
            for qubit in range(self.n_qubits):
                angle = rotation_factors[1] * norm_weights[qubit] * representatives[qubit]
                rotation_order[1](phi=angle, wires=[qubit])
            
            # Global entanglement sublayer A again
            entangle_A()
            
            # Third rotation sublayer: apply rotation_order[2] with angle factor π/2
            for qubit in range(self.n_qubits):
                angle = rotation_factors[2] * norm_weights[qubit] * representatives[qubit]
                rotation_order[2](phi=angle, wires=[qubit])
