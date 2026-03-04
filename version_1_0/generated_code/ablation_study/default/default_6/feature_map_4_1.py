import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class LayeredOptimizedHybridFeatureMap(BaseFeatureMap):
    """Layered Optimized Hybrid Feature Map.

    This feature map divides an 80-dimensional normalized input vector into 8 segments (layers), each with 10 features.
    For each layer l (with 1-indexing):
      1. Encoding: Each feature is linearly encoded using two successive rotation gates, RZ and RX,
         with rotation angles computed as γ_l·π·x, where γ_l is a fixed layer-dependent scaling factor.
      2. Permutation: A layer-specific fixed permutation U_perm^(l) is applied to reshuffle qubit assignments, 
         promoting varied inter-qubit interactions (e.g., cyclic shift, full reversal, or interleaving).
      3. Entanglement: An entanglement operation is then applied:
         - For odd layers (l = 1, 3, 5, 7), a sequential CNOT chain is executed (linking adjacent qubits).
         - For even layers (l = 2, 4, 6, 8), a circular ControlledPhaseShift (CPHASE) network is applied
           (each qubit coupled to its neighbor with wrap-around).

    The overall circuit is given by:

      Φ(x) = ∏ₗ₌₁⁸ [ U_ent^(l) · U_perm^(l) · (⊗₍ⱼ₌₁¹⁰ RZ(γ_l π x_(10(l-1)+j)) RX(γ_l π x_(10(l-1)+j)) ) ]

    No additional global entanglement is applied, and optional post-measurement error mitigation strategies
    (e.g., bit flip tolerance) can be integrated externally without altering the linear, non-trainable encoding.

    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8 (yielding 80 input features).
      - scaling_factors (np.ndarray): Array of layer-dependent scaling factors γ_l (length == layers).
                                      If None, defaults to an array of ones.
      - layer_permutations (List[List[int]]): List of fixed permutation patterns for each layer. Each permutation
                                               is a list of length n_qubits. If None and n_qubits==10 and layers==8,
                                               a diverse set of default permutations is used.
      - entangler_phase (float): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4) -> None:
        """Initialize the Layered Optimized Hybrid Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors γ_l for each layer (length must equal layers).
                                                    If None, defaults to an array of ones.
            layer_permutations (List[List[int]], optional): Permutation patterns for each layer.
                                                              Each permutation should be a list of length n_qubits.
                                                              If None and n_qubits == 10 and layers == 8,
                                                              a diverse set of default permutations is used.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase

        # Initialize scaling factors γ_l; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Initialize layer-specific permutations
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                # Diverse default permutations for a 10-qubit system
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
                # Default to identity permutations for all layers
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

        The input vector of dimension (n_qubits * layers) is split into layers, each of which undergoes the following steps:
          1. Encoding: Each feature is mapped to a qubit via RZ and RX rotations with angle = γ_l * π * x_feature.
          2. Permutation: A layer-specific fixed permutation is applied to reshuffle the qubit registers.
          3. Entanglement: A hybrid entanglement operation is carried out:
             - For odd layers (l = 1, 3, 5, 7): a sequential CNOT chain links adjacent qubits.
             - For even layers (l = 2, 4, 6, 8): a circular ControlledPhaseShift network couples each qubit to its neighbor.

        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). For the default configuration, shape is (80,).
        """
        expected_dim = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]}).")

        # Process each layer sequentially
        for layer in range(self.layers):
            base_idx = layer * self.n_qubits
            # Step 1: Encode the features using RZ and RX rotations
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[layer] * np.pi * x[base_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])

            # Step 2: Apply the layer-specific permutation
            permutation = self.layer_permutations[layer]
            self._apply_permutation(permutation)

            # Step 3: Apply the layer-dependent entanglement operation
            if layer % 2 == 0:
                # For odd layers (l = 1, 3, 5, 7 corresponding to 0-index even): sequential CNOT chain
                for j in range(self.n_qubits - 1):
                    qml.CNOT(wires=[j, j + 1])
            else:
                # For even layers (l = 2, 4, 6, 8 corresponding to 0-index odd): circular ControlledPhaseShift network
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a permutation to the qubit register using SWAP gates.

        The provided permutation is decomposed into cycles, and for each cycle, a series of SWAP gates is applied to
        reorder the qubits accordingly.

        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation. For each index i, permutation[i]
                                       indicates the target position for the qubit initially at position i.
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
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])
