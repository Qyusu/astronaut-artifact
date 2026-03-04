import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class HybridReorderingEntanglementFeatureMap(BaseFeatureMap):
    """Hybrid Reordering Entanglement Feature Map.
    
    This feature map processes an 80-dimensional input (with values in [0, 1]) split into 8 segments,
    each mapped onto a 10-qubit layer. In each layer, the following operations are executed sequentially:
      1. Each qubit is encoded using RZ and RX rotations with an angle equal to s * x, where s is a pre-calibrated
         scaling constant (defaulting to π).
      2. A fixed permutation unitary (U_perm) is applied by reordering the qubit registers using a series of SWAP gates.
         This permutation is predetermined, and by default a cyclic shift (dependent on the layer index) is used.
      3. A hybrid entanglement operation is applied:
         - In odd-numbered layers (1-indexed odd, i.e. 0-index even), a chain of CNOT gates connects adjacent qubits.
         - In even-numbered layers (1-indexed even, i.e. 0-index odd), a circular arrangement of ControlledPhaseShift gates
           (CPHASE) is applied, connecting each qubit to its neighbor (with wrap-around from the last qubit to the first).
    
    The overall transformation for an input x is given by:
       Φ(x) = ∏ₗ₌₁⁸ [ U_ent^(l) · U_perm^(l) · ( ⨂₍ⱼ₌₁¹⁰ R_Z(s · x₍₁₀(l-1)+j₎) R_X(s · x₍₁₀(l-1)+j₎) ) ]
    
    Hyperparameters:
        n_qubits (int): Number of qubits in the circuit. Default is 10.
        layers (int): Number of layers in the circuit. Default is 8 (yielding 80 input features).
        scaling_constant (float): Calibration constant for rotation angles. Default is π.
        layer_permutations (List[List[int]]): List of fixed permutation patterns for each layer. Each permutation is a list
                                              of length n_qubits. If None, default cyclic shift permutations are used.
        entangler_phase (float): Phase angle for the ControlledPhaseShift gates in even layers. Default is π/4.
    """

    def __init__(self, 
                 n_qubits: int = 10, 
                 layers: int = 8, 
                 scaling_constant: float = np.pi, 
                 layer_permutations: Optional[List[List[int]]] = None, 
                 entangler_phase: float = np.pi/4) -> None:
        """Initialize the Hybrid Reordering Entanglement Feature Map.
        
        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_constant (float, optional): Calibration constant for rotation angles. Default is π.
            layer_permutations (List[List[int]], optional): List of fixed permutation patterns for each layer.
                                                            Each permutation must be a list of length n_qubits.
                                                            If None, default cyclic shift permutations are used.
            entangler_phase (float, optional): Phase angle for the ControlledPhaseShift gates in even layers. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.scaling_constant: float = scaling_constant
        self.entangler_phase: float = entangler_phase
        
        # Set layer-specific permutations
        if layer_permutations is None:
            # Use default cyclic shift permutation for each layer: for layer l, shift by (l+1) positions.
            self.layer_permutations = [ [(i + (l + 1)) % n_qubits for i in range(n_qubits)] for l in range(layers) ]
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations.")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The 80-dimensional input vector is divided into 'layers' segments, each of size n_qubits.
        For each layer, the following operations are performed sequentially:
          1. Apply RZ and RX rotations on each qubit with an angle of scaling_constant * x_feature.
          2. Apply a fixed permutation unitary (U_perm) via a series of SWAP gates.
          3. Apply the hybrid entanglement operation:
             - For odd-numbered layers (1-indexed odd, i.e., 0-index even), apply a chain of CNOT gates connecting adjacent qubits.
             - For even-numbered layers (1-indexed even, i.e., 0-index odd), apply a circular arrangement of ControlledPhaseShift gates.
        
        Args:
            x (np.ndarray): Input data array with shape (n_qubits * layers,). For default configuration, shape is (80,).
        """
        expected_dim: int = self.n_qubits * self.layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension must be {expected_dim} (got {x.shape[0]}).")
        
        # Process each layer sequentially
        for layer in range(self.layers):
            start_idx = layer * self.n_qubits
            end_idx = start_idx + self.n_qubits
            
            # Step 1: Encode input features via RZ and RX rotations
            for qubit in range(self.n_qubits):
                angle = self.scaling_constant * x[start_idx + qubit]
                qml.RZ(phi=angle, wires=[qubit])
                qml.RX(phi=angle, wires=[qubit])
            
            # Step 2: Apply the fixed permutation unitary (U_perm) using SWAP gates
            permutation = self.layer_permutations[layer]
            self._apply_permutation(permutation)
            
            # Step 3: Apply the hybrid entanglement operation
            if layer % 2 == 0:
                # Odd-numbered layers (1-indexed odd): apply a chain of CNOT gates connecting adjacent qubits
                for j in range(self.n_qubits - 1):
                    qml.CNOT(wires=[j, j + 1])
            else:
                # Even-numbered layers (1-indexed even): apply a circular arrangement of ControlledPhaseShift (CPHASE) gates
                for j in range(self.n_qubits):
                    target = (j + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[j, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a permutation unitary via SWAP gates based on the provided permutation.
        
        The permutation list specifies the target wire for each qubit, where permutation[i] = j means that
        the qubit originally in wire i should be moved to wire j. This method decomposes the permutation into
        cycles and applies a series of SWAP gates to implement the required reordering.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation.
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
                    # Apply a chain of SWAPs along the cycle to implement the permutation
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])
