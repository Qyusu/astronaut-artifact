import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridGlobalAllToAllAndQubitReshufflingFeatureMap(BaseFeatureMap):
    """Hybrid Global All-to-All and Qubit Reshuffling Feature Map.

    This feature map encodes an 80-dimensional input vector into an 8-layer quantum circuit on a 10-qubit system.
    In each layer l (with l = 1,...,8) and for each qubit i (with i = 1,...,10), the assigned feature is determined by a cyclic
    permutation with an alternating offset:

        f(l, i) = ((i - 1 + δ(l) * (l - 1)) mod 80) + 1

    where δ(l) = 7 for odd layers and δ(l) = 11 for even layers. In our 0-indexed implementation (with layer index L = l - 1
    and qubit index i from 0 to 9), the feature index is computed as:

        feature_index = (i + multiplier * L) mod total_features

    where multiplier = 7 when L is even (i.e. for l odd) and multiplier = 11 when L is odd (i.e. for l even), and
    total_features = n_qubits * num_layers (80 by default).

    After encoding each qubit with an R_y rotation (angle = π times the corresponding feature value), a local entanglement
    layer is applied: a ring of CNOT gates is used in odd layers and a ring of CZ gates in even layers.
    Uniquely, following all layers, a fixed qubit reshuffling operator P_final is applied to further mix the encoded features.
    Finally, a global all-to-all entanglement layer using CZ gates between every pair of qubits is applied to integrate
    and correlate the entire quantum state.

    The overall unitary transformation is given by:

      U(x) = U_global  ·  P_final  ·  (∏ₗ₌₁⁸ [ U_ent^(l)  ·  (⊗₍ᵢ₌₁₎¹⁰ R_y(π · x_{f(l,i)}) ) ]),

    where U_ent^(l) = { (CNOT ring, if l is odd) or (CZ ring, if l is even) } and
          U_global = ∏ (for 1 ≤ i < j ≤ 10) CZ(i,j).
    """

    def __init__(self, n_qubits: int = 10, num_layers: int = 8, odd_offset: int = 7, even_offset: int = 11, final_permutation: list = None) -> None:
        """Initialize the Hybrid Global All-to-All and Qubit Reshuffling Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits per layer. Default is 10.
            num_layers (int, optional): Number of layers. Default is 8, yielding a total of 80 features.
            odd_offset (int, optional): Offset multiplier for odd layers (l odd). Default is 7.
            even_offset (int, optional): Offset multiplier for even layers (l even). Default is 11.
            final_permutation (list, optional): A list defining the fixed qubit reshuffling operator P_final.
                It should be a permutation of length n_qubits. Default is [0, 5, 1, 6, 2, 7, 3, 8, 4, 9].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = num_layers
        self.odd_offset: int = odd_offset
        self.even_offset: int = even_offset
        self.total_features: int = self.n_qubits * self.num_layers  # Expected to be 80 by default
        
        # Set default final permutation if not provided
        if final_permutation is None:
            # Default permutation: corresponds to (1,6,2,7,3,8,4,9,5,10) in 1-indexed form, i.e., [0,5,1,6,2,7,3,8,4,9] in 0-indexed form
            self.final_permutation = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]
        else:
            if len(final_permutation) != self.n_qubits:
                raise ValueError(f"final_permutation must be a list of length {self.n_qubits}.")
            self.final_permutation = final_permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit.
        
        The input vector x (of shape (80,)) is encoded over 8 layers as follows:
          1. For each layer (with 0-index L) and each qubit i (0-indexed):
             - Determine the offset multiplier:
                   multiplier = odd_offset if L is even (i.e., for l odd)
                   multiplier = even_offset if L is odd (i.e., for l even)
             - Compute the feature index: feature_index = (i + multiplier * L) mod total_features
             - Apply an R_y rotation on qubit i with angle = π * x[feature_index].
          2. Apply a local entanglement layer:
             - For layers with L even (l odd): apply a CNOT ring connecting each qubit to its neighbor.
             - For layers with L odd (l even): apply a CZ ring connecting each qubit to its neighbor.
          3. After processing all layers, apply the fixed qubit reshuffling operator P_final.
          4. Finally, apply a global all-to-all entanglement layer composed of CZ gates between every pair of qubits.
        
        Args:
            x (np.ndarray): Input feature vector with shape (total_features,), i.e., (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features (got {x.shape[0]}).")
        
        # Process each layer sequentially
        for L in range(self.num_layers):
            # Select the appropriate offset multiplier based on layer parity (0-indexed L)
            multiplier = self.odd_offset if (L % 2 == 0) else self.even_offset
            
            # Data encoding: apply R_y rotations based on cyclically permuted features
            for i in range(self.n_qubits):
                feature_index = (i + multiplier * L) % self.total_features
                angle = np.pi * x[feature_index]
                qml.RY(phi=angle, wires=[i])
            
            # Local entanglement layer
            if L % 2 == 0:
                # For layers with L even (l odd): apply a CNOT ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CNOT(wires=[i, target])
            else:
                # For layers with L odd (l even): apply a CZ ring
                for i in range(self.n_qubits):
                    target = (i + 1) % self.n_qubits
                    qml.CZ(wires=[i, target])
        
        # Apply the final qubit reshuffling operator P_final
        self.apply_final_reshuffling()
        
        # Global all-to-all entanglement: apply CZ gates between every pair of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
                
    def apply_final_reshuffling(self) -> None:
        """Apply the fixed qubit reshuffling operator P_final using SWAP gates.
        
        This method decomposes the permutation defined by self.final_permutation into cycles and applies a series of
        SWAP gates to reorder the qubits accordingly.
        """
        perm = self.final_permutation
        n = self.n_qubits
        visited = [False] * n
        
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = perm[j]
                
                # If the cycle has more than one element, perform SWAPs to implement the cycle
                if len(cycle) > 1:
                    # For a cycle (a0, a1, ..., a(k-1)), perform SWAP(a0, a_{k-1}), SWAP(a0, a_{k-2}), ..., SWAP(a0, a1)
                    for idx in range(len(cycle) - 1, 0, -1):
                        qml.SWAP(wires=[cycle[0], cycle[idx]])
