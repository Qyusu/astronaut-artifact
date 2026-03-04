import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPermutationAndQubitReorderingFeatureMap(BaseFeatureMap):
    """Dual-Permutation and Qubit Reordering Feature Map.

    This feature map implements a two-step permutation process on an 80-dimensional input vector
    to encode data into an 8-layer quantum circuit on a 10-qubit system. In the first step, a cyclic
    permutation assigns features to each qubit according to:

        f(l, i) = ((i - 1 + 7*(l - 1)) mod 80) + 1

    which in 0-indexed form becomes:

        feature_index = ((i + 7 * layer) mod total_features)

    where total_features = n_qubits * num_layers (80 by default).

    In the second step, a secondary, deterministic qubit reordering is applied:
      - For odd layers (1-indexed odd, corresponding to layer indices 0,2,4,6), the ordering remains unchanged.
      - For even layers (1-indexed even, corresponding to layer indices 1,3,5,7), the qubits are reordered
        according to the fixed permutation P = (1,6,2,7,3,8,4,9,5,10) in 1-indexed notation, which corresponds
        to [0, 5, 1, 6, 2, 7, 3, 8, 4, 9] in 0-indexed form.

    After reordering, each qubit is encoded with an R_y rotation with rotation angle π times the assigned feature value.

    The entanglement stage is also layer-dependent:
      - For odd layers (1-indexed odd), a standard CNOT ring is applied.
      - For even layers (1-indexed even), an extended entanglement scheme is employed, which first applies a ring
        of CZ gates and then incorporates second-neighbor CZ interactions to enhance qubit correlations.

    Overall, the unitary transformation is given by:

       U(x) = ∏ₗ [ U_ent^(l) · (⊗ᵢ R_y(π · x_{f(l,i)}) ) ],

    where the effective feature index f(l,i) is determined by the dual permutation steps described above.
    """
    
    def __init__(self, n_qubits: int = 10, num_layers: int = 8, offset: int = 7, even_permutation: list = None) -> None:
        """Initialize the Dual-Permutation and Qubit Reordering Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer (features per layer). Default is 10.
            num_layers (int, optional): Number of layers in the circuit. Default is 8 (total features = 80).
            offset (int, optional): Offset used in the cyclic permutation for feature assignment. Default is 7.
            even_permutation (list, optional): Fixed qubit reordering for even layers (0-indexed).
                Default is [0, 5, 1, 6, 2, 7, 3, 8, 4, 9], corresponding to (1,6,2,7,3,8,4,9,5,10) in 1-indexed form.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.offset: int = offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected total features (80 by default)
        
        # Set default even-layer permutation if not provided
        if even_permutation is None:
            self.even_permutation = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]
        else:
            if len(even_permutation) != self.n_qubits:
                raise ValueError(f"even_permutation must be a list of length {self.n_qubits}.")
            self.even_permutation = even_permutation
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual-Permutation and Qubit Reordering Feature Map.
        
        The input vector x (shape (80,)) is processed in num_layers (default 8) layers. For each layer:
          1. A cyclic permutation assigns features to each qubit via:
                   feature_index = ((qubit + 7 * layer) mod total_features)
          2. In even layers (1-indexed even, i.e. layer indices 1,3,5,7), a secondary reordering is applied
             using the fixed permutation P, reordering the feature list accordingly.
          3. Each qubit is then encoded with an R_y rotation with angle = π * (assigned feature value).
          4. An entanglement layer is applied:
             - For odd layers (layer indices 0,2,4,6): a standard CNOT ring is applied.
             - For even layers (layer indices 1,3,5,7): an extended entanglement scheme is applied, which includes
               a ring of CZ gates plus additional second-neighbor CZ interactions.
        
        Args:
            x (np.ndarray): Input data array with shape (total_features,), i.e., (80,) features.
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Loop over each layer
        for layer in range(self.num_layers):
            # Step 1: Compute cyclically permuted feature assignment for the current layer
            features_layer = []
            for qubit in range(self.n_qubits):
                # Using 0-indexing: f(l, i) = ((i + offset * layer) mod total_features)
                feature_index = (qubit + self.offset * layer) % self.total_features
                features_layer.append(x[feature_index])
            
            # Step 2: Apply secondary qubit reordering in even layers (1-indexed even -> layer indices 1, 3, 5, 7)
            if layer % 2 == 1:
                # Reorder the features according to the provided even_permutation
                features_layer = [features_layer[i] for i in self.even_permutation]
            
            # Step 3: Apply R_y rotations to encode the features
            for qubit in range(self.n_qubits):
                angle = np.pi * features_layer[qubit]
                qml.RY(phi=angle, wires=[qubit])
            
            # Step 4: Apply the entanglement layer
            if layer % 2 == 0:
                # Odd layers (1-indexed odd): use a standard CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # Even layers (1-indexed even): use an extended entanglement scheme
                # First, apply a ring of CZ gates
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
                # Then, incorporate second-neighbor CZ interactions
                for i in range(self.n_qubits):
                    target = (i + 2) % self.n_qubits
                    qml.CZ(wires=[i, target])
