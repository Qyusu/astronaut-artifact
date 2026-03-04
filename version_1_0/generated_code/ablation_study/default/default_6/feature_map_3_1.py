import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class GlobalEntanglementEnhancedPermutationFeatureMap(BaseFeatureMap):
    """Global Entanglement Enhanced Permutation Feature Map.

    This feature map encodes an 80-dimensional normalized input vector by dividing it into 8 segments,
    each corresponding to a layer on a 10-qubit system. For each layer l, the following operations are performed:
      1. Encoding: Each of the 10 features in the segment is encoded onto a qubit using two successive rotations,
         RZ and RX, with rotation angles computed as α_l * π * x, where α_l is a fixed, layer-dependent scaling factor.
      2. Permutation: A predetermined diverse permutation U_perm^(l) is applied to the qubit register. These
         permutations (which can be cyclic shifts, full reversals, or interleaving) vary across layers to maximize
         the redistribution of encoded features. The permutation unitary is implemented via a sequence of SWAP gates.
      3. Entanglement: A layer-dependent entanglement operation is then applied:
         - For odd layers (1-indexed odd, i.e. layer index 0, 2, 4, ... in 0-indexing), a sequential CNOT chain
           connecting adjacent qubits is used.
         - For even layers (1-indexed even, i.e. layer index 1, 3, 5, ... in 0-indexing), a circular ControlledPhaseShift
           (CPHASE) network is applied.
      4. (Optional) Bit Flip Tolerance (BFT): If enabled, a BFT protocol is interleaved with the permutation and
         entanglement stages to help mitigate noise-induced bit flips. This is implemented as a placeholder correction
         using identity operations, and can be extended based on empirical calibration.
      5. Global Entanglement: Finally, an all-to-all CPHASE network (U_global) is applied across all qubits to capture
         global inter-feature correlations.

    The overall transformation is described by:

        Φ(x) = U_global ∏_(l=1)^8 [ U_ent^(l) · U_perm^(l) · ⨂_(j=1)^10 R_Z(α_l π x_(10(l-1)+j)) R_X(α_l π x_(10(l-1)+j)) ]

    where U_ent^(l) =
          { ∏_(j=1)^9 CNOT_(j,j+1)         if l is odd,
            ∏_(j=1)^10 CPHASE_(j, (j mod 10)+1) if l is even },
    and U_global = ∏_(1 ≤ j < k ≤ 10) CPHASE_(j,k).

    Hyperparameters:
        n_qubits (int): Number of qubits. Default is 10.
        layers (int): Number of layers. Default is 8 (resulting in 80 input features).
        scaling_factors (np.ndarray): Array of layer-dependent scaling factors α_l (length = layers).
                                      These scale the rotation angles. If None, defaults to an array of ones.
        layer_permutations (List[List[int]]): List of fixed permutation patterns (one per layer) to reassign qubit indices.
                                              Each permutation is a list of length n_qubits. If None and n_qubits==10 and layers==8,
                                              a diverse set of default permutations is used; otherwise, identity permutations
                                              are applied.
        entangler_phase (float): Phase angle for the ControlledPhaseShift gates used in even layers. Default is π/4.
        global_entangler_phase (float): Phase angle for the global all-to-all ControlledPhaseShift entanglement. Default is π/4.
        bft (bool): Flag to enable the Bit Flip Tolerance (BFT) mechanism. Default is False.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 global_entangler_phase: float = np.pi/4,
                 bft: bool = False) -> None:
        """Initialize the Global Entanglement Enhanced Permutation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Layer-dependent scaling factors (α_l). Must be of length 'layers'.
                                                    If None, defaults to an array of ones.
            layer_permutations (List[List[int]], optional): Permutation patterns for each layer. If None and n_qubits==10 and layers==8,
                                                              defaults to a diverse set of permutations; otherwise, uses identity.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
            global_entangler_phase (float, optional): Phase angle for global entanglement. Default is π/4.
            bft (bool, optional): Enable Bit Flip Tolerance mechanism. Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.global_entangler_phase: float = global_entangler_phase
        self.bft: bool = bft

        # Set scaling factors; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must be of length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set layer-specific permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                # Define a diverse set of default permutations for a 10-qubit system
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],               # Layer 1: cyclic shift by 1
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],               # Layer 2: full reversal
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],               # Layer 3: interleaving (evens then odds)
                    [(i + 3) % 10 for i in range(10)],            # Layer 4: cyclic shift by 3
                    list(range(10)),                             # Layer 5: identity
                    [9, 0, 1, 2, 3, 4, 5, 6, 7, 8],               # Layer 6: reverse cyclic shift by 1
                    [1, 3, 5, 7, 9, 0, 2, 4, 6, 8],               # Layer 7: alternative interleaving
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
        
        The 80-dimensional input vector is split into 'layers' segments (default 8) of size n_qubits (default 10).
        For each layer, the following operations are applied sequentially:
          1. Encoding: Apply RZ and RX rotations with angles computed as (scaling_factors[l] * π * x_feature).
          2. Permutation: Apply a predetermined permutation U_perm^(l) via SWAP gates to reorder the qubits.
             (A Bit Flip Tolerance (BFT) correction is optionally applied if enabled.)
          3. Entanglement: Apply a layer-dependent entanglement operation:
             - For odd layers (1-indexed odd, i.e. layer index 0,2,...): a sequential CNOT chain connecting adjacent qubits.
             - For even layers (1-indexed even, i.e. layer index 1,3,...): a circular network of ControlledPhaseShift gates.
             (A BFT correction is optionally applied after the entanglement stage.)
        After processing all layers, a global entanglement layer U_global is applied across all qubits,
        realized as an all-to-all ControlledPhaseShift network.
        
        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). Default configuration expects shape (80,).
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
            
            # Step 2: Permutation - apply predetermined permutation via SWAP gates
            permutation = self.layer_permutations[layer]
            self._apply_permutation(permutation)
            
            # Optional BFT correction after permutation
            if self.bft:
                self._apply_bft()
            
            # Step 3: Layer-dependent Entanglement
            if layer % 2 == 0:
                # Odd layers (1-indexed odd): apply sequential CNOT chain connecting adjacent qubits
                for j in range(self.n_qubits - 1):
                    qml.CNOT(wires=[j, j + 1])
            else:
                # Even layers (1-indexed even): apply circular ControlledPhaseShift network
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])
            
            # Optional BFT correction after entanglement
            if self.bft:
                self._apply_bft()
        
        # Global Entanglement: all-to-all ControlledPhaseShift network
        for j in range(self.n_qubits):
            for k in range(j + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_entangler_phase, wires=[j, k])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a permutation unitary using SWAP gates based on the provided permutation.
        
        The permutation is decomposed into cycles, and for each cycle, a series of SWAP gates is applied
        to reorder the qubits accordingly.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation.
                                       permutation[i] = j means the qubit in wire i should be moved to wire j.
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
                    # Decompose the cycle into SWAP operations
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])

    def _apply_bft(self) -> None:
        """Apply a placeholder Bit Flip Tolerance (BFT) correction mechanism.
        
        This method applies identity operations on each qubit to simulate an error-correction step for bit flip tolerance.
        In a realistic implementation, this could incorporate more sophisticated error mitigation strategies.
        """
        for i in range(self.n_qubits):
            qml.Identity(wires=[i])
