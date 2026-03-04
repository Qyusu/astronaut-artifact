import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class TailoredScalingDiversePermutationFeatureMap(BaseFeatureMap):
    """Tailored Scaling Diverse Permutation Feature Map.

    This feature map processes an 80-dimensional normalized input vector by dividing it into 8 segments (layers),
    each corresponding to a 10-qubit system. For layer l:
      1. Encoding: Each feature in the segment is encoded via two successive rotations, RZ and RX,
         with rotation angles set as β_l * π * x, where β_l is a layer-dependent scaling factor determined offline.
      2. Permutation: A layer-specific permutation P^(l) is applied to reassign qubit indices.
         These permutations may be diverse (cyclic shift, inversion, interleaving) to promote richer inter-layer correlations.
      3. Entanglement: A hybrid entanglement operation is applied:
         - For odd layers (l odd, i.e. layers 1, 3, 5, 7 in one-indexing, corresponding to indices 0, 2, 4, 6 in 0-indexing),
           a non-adjacent CNOT scheme is executed. Specifically, for j = 0 to 4, a CNOT gate is applied with control qubit j
           and target qubit (j+2) mod n_qubits.
         - For even layers (l even, i.e. layers 2, 4, 6, 8 in one-indexing, corresponding to indices 1, 3, 5, 7 in 0-indexing),
           a circular ControlledPhaseShift (CPHASE) network is applied, connecting each qubit to its immediate neighbor
           (with wrap-around).
      4. Global Entanglement: After all layers, a global entanglement sublayer U_global is applied, realized as an
         all-to-all CPHASE network across all qubits.

    The overall transformation is given by:

      Φ(x) = U_global ∏_(l=1)^8 [ U_ent^(l) · P^(l) · (⊗_(j=1)^10 R_Z(β_l π x_(10(l-1)+j)) R_X(β_l π x_(10(l-1)+j)) ) ]

    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8 (yielding 80 input features).
      - scaling_factors (np.ndarray): Array of layer-dependent scaling factors β_l (shape: [layers]).
                                      If None, defaults to an array of ones.
      - layer_permutations (List[List[int]]): List of permutation patterns for each layer. Each permutation must be
                                               a list of length n_qubits. If None and n_qubits==10 and layers==8,
                                               a diverse set of default permutations is used.
      - entangler_phase (float): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
      - global_entangler_phase (float): Phase angle for the global all-to-all entanglement. Default is π/4.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 global_entangler_phase: float = np.pi/4) -> None:
        """Initialize the Tailored Scaling Diverse Permutation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors β_l for each layer (length = layers).
                                                    If None, defaults to ones.
            layer_permutations (List[List[int]], optional): List of permutation patterns for each layer.
                                                              Each permutation should be a list of length n_qubits.
                                                              If None and n_qubits == 10 and layers == 8,
                                                              defaults to a diverse set of permutations.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift in even layers. Default is π/4.
            global_entangler_phase (float, optional): Phase angle for global entanglement. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.global_entangler_phase: float = global_entangler_phase

        # Set scaling factors; default to ones if not provided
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
                    [(i + 1) % 10 for i in range(10)],            # Layer 1: cyclic shift by 1
                    list(reversed(range(10))),                     # Layer 2: full inversion
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],                 # Layer 3: interleaving (evens then odds)
                    [(i + 3) % 10 for i in range(10)],            # Layer 4: cyclic shift by 3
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

        The 80-dimensional input vector is divided into 'layers' segments, each with 'n_qubits' features.
        For each layer l:
          1. Encoding: Apply RZ and RX rotations to encode each feature with an angle computed as
             β_l * π * x. 
          2. Permutation: Apply a layer-specific permutation P^(l) via SWAP gates to reorder the qubit registers.
          3. Entanglement: Apply a hybrid entanglement operation:
                - For odd layers (1-indexed odd, i.e. layer indices 0, 2, ...): apply a non-adjacent CNOT scheme
                  where for j = 0 to 4, a CNOT gate is applied with control qubit j and target qubit (j+2) mod n_qubits.
                - For even layers (1-indexed even, i.e. layer indices 1, 3, ...): apply a circular ControlledPhaseShift
                  network connecting each qubit to its neighbor (with wrap-around).
          4. Global Entanglement: After processing all layers, apply an all-to-all ControlledPhaseShift network
             (U_global) across all qubits.

        Args:
            x (np.ndarray): Input data array of shape (n_qubits * layers,). For default configuration, shape is (80,).
        """
        expected_dim = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]}).")
        
        # Process each layer
        for layer in range(self.layers):
            start_idx = layer * self.n_qubits
            # Step 1: Encoding - apply RZ and RX rotations with layer-dependent scaling
            for qubit in range(self.n_qubits):
                angle = self.scaling_factors[layer] * np.pi * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Step 2: Apply the layer-specific permutation P^(l)
            permutation = self.layer_permutations[layer]
            self._apply_permutation(permutation)
            
            # Step 3: Hybrid Entanglement
            if layer % 2 == 0:
                # Odd layers (1-indexed odd): non-adjacent CNOT scheme
                for j in range(5):
                    target = (j + 2) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            else:
                # Even layers (1-indexed even): circular ControlledPhaseShift network
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])
        
        # Step 4: Global Entanglement Sub-layer (All-to-All CPHASE network)
        for j in range(self.n_qubits):
            for k in range(j + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_entangler_phase, wires=[j, k])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a permutation to the qubit register using SWAP gates.

        The given permutation is decomposed into cycles, and for each cycle a series of SWAP gates is applied
        to achieve the reordering of qubit registers.

        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation.
                                       permutation[i] = j indicates that the qubit on wire i should be moved to wire j.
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
