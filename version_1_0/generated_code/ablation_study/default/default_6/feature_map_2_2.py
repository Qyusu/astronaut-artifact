import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class DynamicPermutationHybridFlowFeatureMap(BaseFeatureMap):
    """Dynamic Permutation Hybrid Flow Feature Map.
    
    This feature map encodes an 80-dimensional input (with values in [0, 1]) by dividing it into 8 segments, each
    corresponding to a layer on a 10-qubit system. For each layer, the following steps are performed:
      1. Linear encoding: Each of the 10 features is encoded onto a corresponding qubit by applying RZ and RX
         rotations with angle π·x.
      2. Dynamic permutation: A fixed cyclic permutation is applied to the qubit register. The permutation
         is a cyclic shift by a number of positions dependent on the layer index.
      3. Hybrid entanglement:
          - For odd layers (1-indexed odd, i.e. even indices in 0-indexing): a non-adjacent CNOT scheme is applied.
            Specifically, for the first 5 qubits (in 0-indexing, qubits 0 to 4), a CNOT is applied with the target
            being the qubit two positions ahead (modulo n_qubits).
          - For even layers (1-indexed even, i.e. odd indices in 0-indexing): a circular arrangement of
            ControlledPhaseShift (CPHASE) gates is employed, connecting each qubit to its immediate neighbor
            (with wrap-around from the last qubit to the first).
    
    The overall transformation is given by:
      Φ(x) = ∏ₗ₌₁⁸ [ U_ent^(l) · P^(l) · ( ⨂₍ⱼ₌₁¹⁰ R_Z(π·x_{10(l-1)+j}) R_X(π·x_{10(l-1)+j}) ) ]
    
    An optional Bit Flip Tolerance (BFT) protocol parameter is provided for calibration during the pre-processing
    phase, though it is not directly applied within this feature map.
    
    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8 (yielding 80 input features).
      - entangler_phase (float): Phase angle for the ControlledPhaseShift gates in even layers. Default is π/4.
      - layer_permutations (List[List[int]]): List of fixed permutation patterns for each layer. Each permutation
                                               is a list of length n_qubits. If None, a default cyclic permutation
                                               (shift by layer index + 1) is used.
      - bft (bool): Optional Bit Flip Tolerance flag (for pre-processing calibration). Default is False.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 entangler_phase: float = np.pi/4,
                 layer_permutations: Optional[List[List[int]]] = None,
                 bft: bool = False) -> None:
        """Initialize the Dynamic Permutation Hybrid Flow Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift in even layers. Default is π/4.
            layer_permutations (List[List[int]], optional): Fixed permutation pattern for each layer. Each permutation
                                                              should be a list of length n_qubits.
                                                              If None, a cyclic shift by (layer+1) positions is used.
            bft (bool, optional): Flag for Bit Flip Tolerance protocol. Default is False. (Not applied in the circuit.)
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.bft: bool = bft
        
        # Initialize layer-specific permutations.
        # If no permutation patterns are provided, use a cyclic shift by (layer+1) positions for each layer.
        if layer_permutations is None:
            self.layer_permutations = [ [(i + (layer + 1)) % n_qubits for i in range(n_qubits)] for layer in range(layers) ]
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations.")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The 80-dimensional input vector is split into {layers} segments (default 8) of size n_qubits (default 10).
        For each layer, the following operations are executed in order:
          1. Apply RZ and RX rotations to encode the segment's features, with angles computed as π * x.
          2. Apply a fixed cyclic permutation P^(l) to the qubit register.
          3. Apply a hybrid entanglement operation U_ent^(l):
             - For odd layers (1-indexed odd, i.e. layer index even): apply non-adjacent CNOT gates 
               (for qubits 0 to 4, apply CNOT from qubit j to qubit (j+2) mod n_qubits).
             - For even layers (1-indexed even, i.e. layer index odd): apply a circular network of ControlledPhaseShift gates
               (each qubit to its neighbor, with wrap-around).
        
        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). For default configuration, shape is (80,).
        """
        expected_dim = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]}).")
        
        for layer in range(self.layers):
            start_idx = layer * self.n_qubits
            # Step 1: Encode the input features with rotations
            for qubit in range(self.n_qubits):
                angle = np.pi * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Step 2: Apply the fixed cyclic permutation for this layer
            permutation = self.layer_permutations[layer]
            self._apply_permutation(permutation)
            
            # Step 3: Apply the hybrid entanglement operation
            if layer % 2 == 0:
                # For odd layers (1-indexed odd): non-adjacent CNOT scheme
                # In 0-index, apply CNOT for j = 0 to 4, with target = (j+2) mod n_qubits
                for j in range(5):
                    target = (j + 2) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            else:
                # For even layers (1-indexed even): circular CPHASE network
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a permutation unitary to the qubit register using SWAP gates.
        
        The permutation is decomposed into cycles, and for each cycle a series of SWAP gates is applied.
        
        Args:
            permutation (List[int]): A list representing the permutation of qubit indices.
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
                    # Apply a chain of SWAP gates along the cycle
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])
