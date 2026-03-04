import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveCyclicPermutationWithMultiPhaseEntanglementV10(BaseFeatureMap):
    """Adaptive Cyclic Permutation with Multi-Phase Entanglement V10
    
    This feature map implements a two-cycle encoding with adaptive rotation bases and multi-phase entanglement.
    The circuit is assumed to run on a 10-qubit system and processes an 80-dimensional normalized input vector.
    
    Circuit structure:
      1. Apply Hadamard gates on all qubits to prepare a uniform superposition.
      2. Cycle 1 Encoding: Distribute the 80 input features in a round-robin fashion (feature i is applied to qubit i mod 10).
         - For even-indexed features (i mod 2 == 0), apply RZ with angle π*x_i.
         - For odd-indexed features, apply RX with angle π*x_i.
      3. Local Ring Entanglement: Apply CNOT gates between each qubit and its neighbor (with wrap-around).
      4. Cyclic Permutation Layer: Implement a right shift by 2 on the qubit registers via a series of SWAP gates.
         The permutation is performed by decomposing the qubits into two disjoint cycles:
           Cycle 1: (0, 2, 4, 6, 8)
           Cycle 2: (1, 3, 5, 7, 9)
         and then executing SWAP operations to achieve the desired cyclic permutation.
      5. Cycle 2 Encoding: Re-encode the input features with swapped rotation bases:
         - For even-indexed features, apply RX with angle π*x_i.
         - For odd-indexed features, apply RZ with angle π*x_i.
      6. Cross-Entanglement Layers:
         - First cross layer: Apply CZ gates connecting each qubit with the qubit offset by 4 (mod 10).
         - Second cross layer: Apply CZ gates connecting each qubit with the qubit offset by 6 (mod 10).
      7. Star Entanglement: Connect a designated central qubit (qubit 0) to all other qubits using CNOT gates.
    
    Full circuit ordering:
      U(x) = U_star · U_cross2 · U_cross1 · U_cycle2(x) · U_perm · U_ring · U_cycle1(x) · H^(⊗10).
    
    Note: The input vector x must be 80-dimensional (8 features per qubit for 10 qubits) with values in [0, 1].
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Adaptive Cyclic Permutation with Multi-Phase Entanglement V10 feature map.
        
        Args:
            n_qubits (int): Number of qubits (should be 10 for this design).
            scale (float, optional): Scaling factor for rotation angles. Defaults to np.pi.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Adaptive Cyclic Permutation with Multi-Phase Entanglement V10 feature map.
        
        The circuit applies the following sequence of operations:
          1. Hadamard initialization on all qubits.
          2. Cycle 1 encoding: round-robin distribution of 80 features with RZ for even-indexed and RX for odd-indexed features.
          3. Local ring entanglement via CNOT gates.
          4. Cyclic permutation layer using SWAP gates to perform a right shift by 2.
          5. Cycle 2 encoding with swapped rotation bases (even-indexed: RX, odd-indexed: RZ).
          6. Two cross-entanglement layers using CZ gates (offsets 4 and 6).
          7. Star entanglement connecting qubit 0 to all others via CNOT gates.
        
        Args:
            x (np.ndarray): Input data vector of length 80 with values normalized in [0, 1].
        """
        total_features = x.shape[0]
        expected_features = 80
        if total_features != expected_features:
            raise ValueError(f"Input dimension must be {expected_features}, but got {total_features}.")
        
        # Step 1: Initialization - Apply Hadamard to all qubits for uniform superposition
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
        
        # Step 2: Cycle 1 encoding: assign each feature i to qubit (i mod n_qubits)
        for i in range(expected_features):
            qubit = i % self.n_qubits
            angle = self.scale * x[i]
            # For cycle 1: even-indexed -> RZ, odd-indexed -> RX
            if i % 2 == 0:
                qml.RZ(phi=angle, wires=[qubit])
            else:
                qml.RX(phi=angle, wires=[qubit])
        
        # Step 3: Local ring entanglement: CNOT between each qubit and its neighbor (with wrap-around)
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])
        
        # Step 4: Cyclic permutation layer: right shift by 2 via SWAPs
        # Decompose into two disjoint cycles: cycle1 = (0,2,4,6,8) and cycle2 = (1,3,5,7,9)
        cycle1 = [0, 2, 4, 6, 8]
        for i in reversed(range(1, len(cycle1))):
            qml.SWAP(wires=[cycle1[0], cycle1[i]])
        
        cycle2 = [1, 3, 5, 7, 9]
        for i in reversed(range(1, len(cycle2))):
            qml.SWAP(wires=[cycle2[0], cycle2[i]])
        
        # Step 5: Cycle 2 encoding with swapped rotation bases
        for i in range(expected_features):
            qubit = i % self.n_qubits
            angle = self.scale * x[i]
            # For cycle 2: even-indexed -> RX, odd-indexed -> RZ
            if i % 2 == 0:
                qml.RX(phi=angle, wires=[qubit])
            else:
                qml.RZ(phi=angle, wires=[qubit])
        
        # Step 6: Cross-entanglement layer 1: Apply CZ with offset of 4
        for q in range(self.n_qubits):
            target = (q + 4) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Step 7: Cross-entanglement layer 2: Apply CZ with offset of 6
        for q in range(self.n_qubits):
            target = (q + 6) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Step 8: Star entanglement: Connect central qubit (qubit 0) to all others using CNOT gates
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
