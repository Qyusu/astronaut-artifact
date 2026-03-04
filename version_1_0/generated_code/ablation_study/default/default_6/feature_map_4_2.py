import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class TailoredRotationAndPermutationFeatureMap(BaseFeatureMap):
    """Tailored Rotation and Permutation Feature Map.
    
    This feature map divides an 80-dimensional normalized input vector into 8 layers of 10 features each. For each layer l:
      1. Encoding: Each feature is embedded into the quantum state using two consecutive rotation gates, RZ and RX,
         with rotation angles given by (δ_l * π * x). Here δ_l is a fixed, layer-specific scaling factor determined offline
         based on data separability and covariance metrics.
      2. Permutation: A fixed, layer-specific permutation P^(l) is applied to reorder the qubit registers. This operation
         (which may be a cyclic shift, reversal, or interleaving) is chosen to promote diverse inter-layer feature interactions.
      3. Entanglement: A hybrid entanglement operation is then executed:
         - For odd-numbered layers (l = 1, 3, 5, 7), a sequential CNOT chain connecting adjacent qubits is applied.
         - For even-numbered layers (l = 2, 4, 6, 8), a circular ControlledPhaseShift (CPHASE) network is employed,
           coupling each qubit to its neighbor (with wrap-around from the last to the first qubit).
    
    The overall circuit transformation is defined as:
      Φ(x) = ∏ₗ₌₁⁸ [ U_ent^(l) · P^(l) · ( ⨂₍ⱼ₌₁¹⁰ RZ(δ_l π x_(10(l-1)+j)) RX(δ_l π x_(10(l-1)+j)) ) ]
    
    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8 (yielding 80 input features).
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors δ_l (length must equal layers).
                                      If None, defaults to an array of ones.
      - layer_permutations (List[List[int]]): List of fixed permutation patterns for each layer.
                                               Each permutation is a list of length n_qubits. If None (and n_qubits==10 and layers==8),
                                               a diverse set of default permutations is used.
      - entangler_phase (float): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4) -> None:
        """Initialize the Tailored Rotation and Permutation Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors δ_l for each layer (length must equal layers).
                                                    If None, defaults to ones.
            layer_permutations (List[List[int]], optional): Permutation patterns for each layer.
                                                              Each permutation must be a list of length n_qubits.
                                                              If None and n_qubits == 10 and layers == 8, a diverse set of default permutations is used.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        
        # Set scaling factors δ_l; if none provided, default to ones
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors
        
        # Set layer-specific permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],            # Layer 1: cyclic shift by 1
                    list(reversed(range(10))),                     # Layer 2: full reversal
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],                 # Layer 3: interleaving (evens then odds)
                    [(i + 3) % 10 for i in range(10)],             # Layer 4: cyclic shift by 3
                    list(range(10)),                              # Layer 5: identity
                    [9, 0, 1, 2, 3, 4, 5, 6, 7, 8],                # Layer 6: reverse cyclic shift by 1
                    [1, 3, 5, 7, 9, 0, 2, 4, 6, 8],                # Layer 7: alternate interleaving
                    [(i + 2) % 10 for i in range(10)]             # Layer 8: cyclic shift by 2
                ]
            else:
                # Default to identity permutation for each layer
                self.layer_permutations = [list(range(n_qubits)) for _ in range(layers)]
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations (got {len(layer_permutations)}).")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The input vector (of dimension n_qubits * layers, expected to be 80) is divided into layers. For each layer l:
          1. Encoding: Each feature is mapped to a qubit via RZ and RX rotations with angle = δ_l * π * x_feature.
          2. Permutation: A layer-specific fixed permutation P^(l) is applied using SWAP gates to reorder the qubit registers.
          3. Entanglement: A hybrid entanglement operation is applied:
             - For odd-numbered layers (l = 1, 3, 5, 7 corresponding to 0-indexed layers 0, 2, 4, 6), a sequential CNOT chain
               connects adjacent qubits.
             - For even-numbered layers (l = 2, 4, 6, 8 corresponding to 0-indexed layers 1, 3, 5, 7), a circular ControlledPhaseShift
               network is executed, coupling each qubit with its neighbor.
        
        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). For default configuration, shape is (80,).
        """
        expected_dim = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]}).")
        
        # Process each layer
        for layer in range(self.layers):
            base_idx = layer * self.n_qubits
            # Encoding: Apply RZ and RX rotations using layer-specific scaling factor
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[layer] * np.pi * x[base_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Apply the layer-specific permutation P^(l)
            permutation = self.layer_permutations[layer]
            self._apply_permutation(permutation)
            
            # Entanglement operation
            if layer % 2 == 0:
                # Odd-numbered layers (1-indexed odd): sequential CNOT chain between adjacent qubits
                for j in range(self.n_qubits - 1):
                    qml.CNOT(wires=[j, j + 1])
            else:
                # Even-numbered layers (1-indexed even): circular ControlledPhaseShift network
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a fixed permutation to the qubit register via SWAP gates.
        
        The permutation is decomposed into cycles. For each cycle, a series of SWAP gates is applied to reorder the qubits
        according to the given permutation pattern.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation. For each index i,
                                       permutation[i] specifies the target position for the qubit originally at i.
        """
        visited = [False] * self.n_qubits
        for i in range(self.n_qubits):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = permutation[j]
                if len(cycle) > 1:
                    # Apply SWAP gates along the cycle
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])
