import numpy as np
import pennylane as qml
import math
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CyclicFeatureMapWithBitReversedPermutationAndTwoStageGlobalEntanglementV9(BaseFeatureMap):
    """Cyclic Feature Map with Bit-Reversed Permutation and Two-Stage Global Entanglement V9
    
    This feature map constructs a quantum circuit as follows:
      1. Initialization: Apply Hadamard gates on all qubits to create a uniform superposition.
      2. Cycle 1 Encoding (U_cycle1): Distribute an 80-dimensional input in a round-robin fashion
         (assigning feature i to qubit (i mod n_qubits)) using rotations with angles π·x_i, where
         even-indexed features (0-indexed) are encoded via RZ and odd-indexed via RX.
      3. Local Ring Entanglement (U_ring): Apply CNOT gates between adjacent qubits with wrap-around to
         capture short-range correlations.
      4. Permutation U_perm1: Apply a bit-reversal permutation implemented via SWAP gates to reshuffle
         qubit assignments.
      5. Cycle 2 Encoding (U_cycle2): Re-encode the features with swapped rotation bases (even-indexed
         features are now encoded using RX and odd-indexed using RZ) on the same round-robin mapping.
      6. Permutation U_perm2: Apply an inversion permutation (reverse ordering) via SWAP gates to further
         diversify feature mapping.
      7. Cross Entanglement (U_cross): Apply CZ gates connecting each qubit with the qubit
         offset by a fixed value (default offset=4) to introduce global interactions.
      8. Star Entanglement (U_star): Connect a designated central qubit (qubit 0) with all others via
         CNOT gates for comprehensive global mixing.
    
    The full circuit is given by:
      U(x) = U_star · U_cross · U_perm2 · U_cycle2(x) · U_perm1 · U_ring · U_cycle1(x) · H^(⊗n)
    with the kernel defined as K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2.
    
    Note: The input x is assumed to be normalized in [0, 1] and its length must be a multiple of the number
          of qubits (e.g., 80 for 10 qubits).
    """

    def __init__(self, n_qubits: int, scale: float = np.pi, cross_offset: int = 4) -> None:
        """Initialize the Cyclic Feature Map with Bit-Reversed Permutation and Two-Stage Global Entanglement V9.
        
        Args:
            n_qubits (int): Number of qubits (e.g., 10).
            scale (float, optional): Scaling factor for rotation angles (default π).
            cross_offset (int, optional): Offset used in the cross entanglement CZ layer (default 4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale
        self.cross_offset: int = cross_offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Cyclic Feature Map with Bit-Reversed Permutation and
        Two-Stage Global Entanglement V9.
        
        The circuit proceeds in the following steps:
          1. Apply Hadamard gates on all qubits to initialize a uniform superposition.
          2. U_cycle1: For each feature in x, assign feature i to qubit (i mod n_qubits) and apply
             RZ (if i is even) or RX (if i is odd) with angle π·x_i.
          3. U_ring: Apply a local ring entanglement layer with CNOT gates between adjacent qubits.
          4. U_perm1: Perform a bit-reversal permutation on qubit indices using SWAP gates.
          5. U_cycle2: Re-encode the features using a swapped rotation basis: even-indexed features
             are encoded with RX and odd-indexed with RZ.
          6. U_perm2: Apply an inversion permutation (reverse order) using SWAP gates.
          7. U_cross: Implement a cross entanglement layer with CZ gates between each qubit and the
             qubit offset by cross_offset positions (mod n_qubits).
          8. U_star: Apply a star entanglement layer connecting qubit 0 to all other qubits via CNOTs.
        
        Args:
            x (np.ndarray): Input data vector. Its length must be a multiple of the number of qubits
                            (e.g., 80 for 10 qubits).
        """
        total_features = x.shape[0]
        if total_features % self.n_qubits != 0:
            raise ValueError(f"Input dimension {total_features} is not a multiple of the number of qubits {self.n_qubits}.")
        
        # Step 1: Initialization - Apply Hadamard gates on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])
        
        # Step 2: Cycle 1 Encoding - Round-robin assignment
        for i in range(total_features):
            target_wire = i % self.n_qubits
            angle = self.scale * x[i]
            # Even-indexed features: RZ, Odd-indexed features: RX
            if (i % 2) == 0:
                qml.RZ(phi=angle, wires=[target_wire])
            else:
                qml.RX(phi=angle, wires=[target_wire])
        
        # Step 3: U_ring - Local ring entanglement using CNOT gates between adjacent qubits
        for q in range(self.n_qubits):
            qml.CNOT(wires=[q, (q + 1) % self.n_qubits])
        
        # Step 4: U_perm1 - Bit-reversal permutation using SWAP gates
        num_bits = math.ceil(math.log2(self.n_qubits))
        for q in range(self.n_qubits):
            # Compute bit-reversed index of q with num_bits bits
            bin_str = format(q, '0{}b'.format(num_bits))
            rev_bin_str = bin_str[::-1]
            rev_index = int(rev_bin_str, 2)
            if rev_index < self.n_qubits and q < rev_index:
                qml.SWAP(wires=[q, rev_index])
        
        # Step 5: Cycle 2 Encoding - Re-encode features with swapped rotation bases
        for i in range(total_features):
            target_wire = i % self.n_qubits
            angle = self.scale * x[i]
            # Now even-indexed features: RX, Odd-indexed features: RZ
            if (i % 2) == 0:
                qml.RX(phi=angle, wires=[target_wire])
            else:
                qml.RZ(phi=angle, wires=[target_wire])
        
        # Step 6: U_perm2 - Inversion permutation: reverse the order of qubits via SWAP gates
        for q in range(self.n_qubits // 2):
            qml.SWAP(wires=[q, self.n_qubits - 1 - q])
        
        # Step 7: U_cross - Cross entanglement using CZ gates with a fixed offset
        for q in range(self.n_qubits):
            qml.CZ(wires=[q, (q + self.cross_offset) % self.n_qubits])
        
        # Step 8: U_star - Star entanglement: Connect central qubit (qubit 0) to all others via CNOTs
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
