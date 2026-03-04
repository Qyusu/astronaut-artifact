import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """
    Deep Adaptive Covariance Reoriented Map

    This feature map performs a robust covariance analysis on an 80-dimensional input,
    enhanced with additional statistical metrics like skewness to determine overlapping feature windows.
    For each qubit a representative feature value and a fixed eigenvalue-based scaling factor (augmented by skewness)
    are computed. The scaling factors are normalized relative to their maximum value. 

    The qubit register is initialized into a balanced superposition using Hadamard gates, followed
    by a fixed PCA-derived reorientation unitary. The circuit then applies 5 layers of encoding. In each layer,
    the encoding is divided into three sequential stages, each consisting of a rotation stage and an entanglement
    sublayer. The rotation stage applies one of the rotations Rx, Ry, Rz with an angle scaled by a fixed factor
    (π/3, π, or π/2) times the corresponding normalized weight and representative feature value. 
    Following each rotation, a controlled-Z entanglement layer is applied. The order of rotations is cyclically
    permuted between layers to mitigate systematic biases.

    The overall unitary transformation applied by the circuit is given by:
        Φ(x) = [∏ₗ₌₁⁵ { ⨂ⱼ₌₁¹⁰ [ R_{σ^(ℓ)(1)}((π/3) w_j x_j) • U_ent^(ℓ,1) •
                                      R_{σ^(ℓ)(2)}(π w_j x_j) • U_ent^(ℓ,2) •
                                      R_{σ^(ℓ)(3)}((π/2) w_j x_j) • U_ent^(ℓ,3) ] }]
               • U_PCA • H^(⊗10)|0⟩^(⊗10),
    where w_j are the fixed eigenvalue-based weights for qubit j (augmented by skewness), σ^(ℓ) denotes
    the cyclic permutation of rotation order in layer ℓ, and U_ent^(ℓ,k) represents the entanglement sublayers.
    """

    def __init__(self, n_qubits: int, reps: int = 5, window_size: int = 16, skew_factor: float = 0.1, pca_unitary: np.ndarray = None) -> None:
        """Initialize the Deep Adaptive Covariance Reoriented Map feature map.

        Args:
            n_qubits (int): Number of qubits (will be 10 for the simulator).
            reps (int, optional): Number of layers to apply. Default is 5.
            window_size (int, optional): Size of the overlapping feature window for each qubit. Default is 16.
            skew_factor (float, optional): Scaling factor for the absolute skewness contribution. Default is 0.1.
            pca_unitary (np.ndarray, optional): Fixed PCA-derived reorientation unitary. If None, defaults to
                the identity matrix of dimension 2^(n_qubits).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.window_size: int = window_size
        self.feature_dim: int = 80
        self.skew_factor: float = skew_factor
        
        # If no PCA unitary is provided, default to the identity
        if pca_unitary is None:
            self.pca_unitary = np.eye(2 ** n_qubits, dtype=complex)
        else:
            self.pca_unitary = pca_unitary

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Deep Adaptive Covariance Reoriented Map feature map.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        # Step 1: Robust covariance analysis with additional skewness metric
        # For each qubit, split the input into an overlapping window, compute a representative value (median) and a weight.
        # The weight is computed as variance(window) + skew_factor * |skewness(window)|.
        representatives = []
        weights = []
        if self.n_qubits > 1:
            stride = int(np.floor((self.feature_dim - self.window_size) / (self.n_qubits - 1)))
        else:
            stride = 0

        for qubit in range(self.n_qubits):
            start_idx = min(qubit * stride, self.feature_dim - self.window_size)
            window = x[start_idx:start_idx + self.window_size]
            rep = float(np.median(window))
            var = float(np.var(window))
            mean_val = np.mean(window)
            std_val = np.std(window)
            if std_val != 0:
                skew = np.mean((window - mean_val)**3) / (std_val**3)
            else:
                skew = 0.0
            weight = var + self.skew_factor * abs(skew)
            representatives.append(rep)
            weights.append(weight)

        # Normalize the eigenvalue-based weights relative to the maximum value
        max_weight = max(weights) if max(weights) != 0 else 1.0
        norm_weights = [w / max_weight for w in weights]

        # Step 2: Prepare the initial quantum state
        # a) Apply Hadamard gates to all qubits to create a uniform superposition
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])
        
        # b) Apply the fixed PCA-derived reorientation unitary
        qml.QubitUnitary(U=self.pca_unitary, wires=list(range(self.n_qubits)))
        
        # Step 3: Define base rotation gates and their scaling factors
        base_rotations = [qml.RX, qml.RY, qml.RZ]
        rotation_factors = [np.pi / 3, np.pi, np.pi / 2]  # corresponding factors for the three rotation stages
        
        # Define entanglement sublayer functions using controlled-Z gates
        def entangle_layer_1() -> None:
            """Entanglement sublayer U_ent^(ℓ,1): nearest-neighbor pairing."""
            pairs = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
            for (q1, q2) in pairs:
                qml.CZ(wires=[q1, q2])

        def entangle_layer_2() -> None:
            """Entanglement sublayer U_ent^(ℓ,2): alternate pairing scheme."""
            pairs = [(1, 2), (3, 4), (5, 6), (7, 8)]
            for (q1, q2) in pairs:
                qml.CZ(wires=[q1, q2])

        def entangle_layer_3() -> None:
            """Entanglement sublayer U_ent^(ℓ,3): cross pairing for extended mixing."""
            pairs = [(0, 3), (2, 5), (4, 7), (6, 9)]
            for (q1, q2) in pairs:
                qml.CZ(wires=[q1, q2])
        
        # Step 4: Apply 5 layers of adaptive rotations and entanglement
        for layer in range(self.reps):
            # Determine a cyclic permutation of the rotation gates for this layer
            rotation_order = [base_rotations[(layer + i) % 3] for i in range(3)]
            
            # Stage 1: Rotation followed by entanglement sublayer 1
            for qubit in range(self.n_qubits):
                angle = rotation_factors[0] * norm_weights[qubit] * representatives[qubit]
                rotation_order[0](phi=angle, wires=[qubit])
            entangle_layer_1()
            
            # Stage 2: Rotation followed by entanglement sublayer 2
            for qubit in range(self.n_qubits):
                angle = rotation_factors[1] * norm_weights[qubit] * representatives[qubit]
                rotation_order[1](phi=angle, wires=[qubit])
            entangle_layer_2()
            
            # Stage 3: Rotation followed by entanglement sublayer 3
            for qubit in range(self.n_qubits):
                angle = rotation_factors[2] * norm_weights[qubit] * representatives[qubit]
                rotation_order[2](phi=angle, wires=[qubit])
            entangle_layer_3()
