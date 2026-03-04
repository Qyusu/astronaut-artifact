import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if necessary
from typing import Optional, List


class PermutationEnhancedFourierFeatureMap(BaseFeatureMap):
    """Permutation-Enhanced Fourier Feature Map.
    
    This feature map splits an 80-dimensional input into 'layers' (default 8) groups of 'n_qubits' (default 10).
    For each layer:
      - A predetermined permutation reorders the group of features.
      - A layer-specific scaling factor s(l) is applied to each permuted feature before encoding.
      - Each qubit is then encoded using sequential rotations RZ and RX with angle π * s(l) * x_feature.
      - A fixed circular controlled-phase (CPHASE) entangler is applied, connecting each qubit to its neighbor in a ring topology.
    
    The overall transformation is given by:
        Φ(x) = ∏ₗ₌₁⁸ { U_ent^(l) [ ⨂ⱼ₌₁¹⁰ R_Z(π·s(l)·x_{σ_l(10(l-1)+j)}) R_X(π·s(l)·x_{σ_l(10(l-1)+j)}) ] }
    where U_ent^(l) applies CPHASE gates in a circular pattern between consecutive qubits.
    
    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        layers (int): Number of layers (groups) in the circuit. Default is 8 (yielding 80 input features).
        scaling_factors (np.ndarray): Array of predetermined scaling factors for each layer. If None, defaults to ones.
        layer_permutations (List[List[int]]): List of predetermined permutations for each layer.
                                             Each permutation is a list of length n_qubits that reorders the features in that layer.
                                             If None, default fixed permutations are generated.
        entangler_phase (float): Phase angle used for the controlled-phase (CPHASE) entangler. Default is π/4.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 layers: int = 8, 
                 scaling_factors: Optional[np.ndarray] = None, 
                 layer_permutations: Optional[List[List[int]]] = None, 
                 entangler_phase: float = np.pi/4) -> None:
        """Initialize the Permutation-Enhanced Fourier Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers (groups) in the circuit. Default is 8.
            scaling_factors (np.ndarray, optional): Scaling factors for each layer. Should have shape (layers,).
                                                    If None, defaults to an array of ones.
            layer_permutations (List[List[int]], optional): A list containing a permutation (list of ints) for each layer.
                                                              Each permutation must be of length n_qubits.
                                                              If None, default fixed permutations are generated.
            entangler_phase (float, optional): Phase angle for the CPHASE entangler. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        
        # Set scaling factors; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must be of length {layers}.")
            self.scaling_factors = scaling_factors
        
        # Set layer-wise permutations; generate default fixed permutations if not provided
        if layer_permutations is None:
            self.layer_permutations: List[List[int]] = []
            for l in range(layers):
                # Generate a fixed permutation for each layer using a seeded random generator for reproducibility
                rnd = np.random.RandomState(42 + l)
                perm = rnd.permutation(n_qubits).tolist()
                self.layer_permutations.append(perm)
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations.")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations
        
        # Set the entangler phase angle
        self.entangler_phase: float = entangler_phase

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit using permutation-enhanced Fourier encoding.
        
        The 80-dimensional input (for default configuration) is divided into 'layers' groups of 'n_qubits' features.
        For each layer, the corresponding group of features is permuted using a predetermined permutation.
        Each permuted feature is scaled by a layer-specific factor and then encoded on a qubit using RZ and RX rotations.
        Finally, a circular entanglement is applied using ControlledPhaseShift (CPHASE) gates connecting each qubit with its neighbor.
        
        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). For default, shape is (80,).
        """
        expected_dim: int = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]}).")
        
        # Loop over each layer
        for layer in range(self.layers):
            # Extract the block of features for this layer
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            feature_block = x[start_idx:end_idx]
            
            # Apply the predetermined permutation to reorder the features
            perm = self.layer_permutations[layer]
            permuted_features = [feature_block[idx] for idx in perm]
            
            # Get the scaling factor for this layer
            scale = self.scaling_factors[layer]
            
            # Encode each permuted feature into the corresponding qubit using RZ and RX rotations
            for qubit in range(self.n_qubits):
                angle = np.pi * scale * permuted_features[qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply a circular ControlledPhaseShift entangler: each qubit acts as control for the next qubit in a ring
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])
