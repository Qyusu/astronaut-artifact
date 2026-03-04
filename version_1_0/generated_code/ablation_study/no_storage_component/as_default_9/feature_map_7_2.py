import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidCircuitPermutationWithConsolidatedGlobalDiffusionFeatureMap(BaseFeatureMap):
    """
    Mid-Circuit Permutation with Consolidated Global Diffusion Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system using 8 sequential layers.
    Each layer maps 10 features onto the qubits via dual rotations with fixed angles (π·x):
      - For even-numbered layers, the rotation sequence is RY followed by RZ.
      - For odd-numbered layers, the order is reversed (RZ then RY).
    Each layer is complemented by a local bipartite entanglement block E_local(l), which entangles qubits through
    CZ gates arranged in a cyclic grouping. For layer l, the grouping is defined as:
      A(l) = { (l + i) mod 10 : i = 0, …, 4 } and
      B(l) = {0, 1, …, 9} \ A(l).
    The first five layers (l = 0 to 4) are applied without reordering. After these layers, a fixed cyclic
    permutation operator P is applied to reorder the qubits, breaking periodic symmetries and enhancing mixing.
    Immediately afterward, a consolidated global all-to-all CZ entanglement block E_global is applied to
    diffuse phase information uniformly. Finally, layers 5 through 7 are processed to refine the mixed encoding.

    The overall unitary transformation is given by:
      U(x) = (∏ₗ₌₀⁴ [U_layer(l) · E_local(l)]) · P · E_global · (∏ₗ₌₅⁷ [U_layer(l) · E_local(l)]),
    where
      U_layer(l) = { ⨂ⱼ₌₀⁹ R_Y(π·x₍₁₀l₊ⱼ₎) R_Z(π·x₍₁₀l₊ⱼ₎)  if l is even,
                     ⨂ⱼ₌₀⁹ R_Z(π·x₍₁₀l₊ⱼ₎) R_Y(π·x₍₁₀l₊ⱼ₎)  if l is odd },
      E_local(l) = ∏₍₍i ∈ A(l), j ∈ B(l)₎₎ CZ_{ij},
      E_global = ∏₍₀ ≤ i < j ≤ 9₎ CZ_{ij}, and
      P is a fixed cyclic permutation operator implemented via a SWAP network.
    """
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Mid-Circuit Permutation with Consolidated Global Diffusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input is assumed to be 80-dimensional 
                            (i.e., 8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def apply_layer(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation encoding and local bipartite entanglement for a given layer.

        For layer l:
          - For each qubit j (0 ≤ j < n_qubits), the rotation angle is computed as π * x[10*l + j].
          - If l is even, apply RY then RZ; if l is odd, apply RZ then RY.
          - Then, apply the local entanglement block E_local(l), where the qubits are partitioned via a cyclic rule:
              A(l) = { (l + i) mod n_qubits for i in range(n_qubits//2) }
              B(l) = { j for j in range(n_qubits) if j not in A(l) }
            and CZ gates are applied between every pair (a, b) with a in A(l) and b in B(l).

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): Input data array of shape (80,).
        """
        start_idx: int = layer * self.n_qubits
        for j in range(self.n_qubits):
            angle: float = np.pi * x[start_idx + j]
            if layer % 2 == 0:
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            else:
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])

        # Local bipartite entanglement block E_local(l)
        group_A = [(layer + i) % self.n_qubits for i in range(self.n_qubits // 2)]
        group_B = [j for j in range(self.n_qubits) if j not in group_A]
        for a in group_A:
            for b in group_B:
                qml.CZ(wires=[a, b])

    def apply_permutation(self) -> None:
        """
        Apply the fixed cyclic permutation operator P via an optimized SWAP network to reorder the qubits.

        This implementation performs a cyclic left-shift by one position using a sequence of SWAP gates.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def global_entanglement(self) -> None:
        """
        Apply a consolidated global all-to-all CZ entanglement block E_global across all qubits.

        This applies CZ gates between every distinct pair of qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Mid-Circuit Permutation with Consolidated Global Diffusion Feature Map.

        Args:
            x (np.ndarray): An 80-dimensional input array (8 layers of 10 features each) with values in [0, 1].
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")

        # Process layers 0 to 4 without permutation
        for layer in range(0, 5):
            self.apply_layer(layer, x)

        # Apply fixed cyclic permutation operator P after layer 4
        self.apply_permutation()

        # Apply consolidated global all-to-all CZ entanglement block E_global
        self.global_entanglement()

        # Process layers 5 to 7
        for layer in range(5, 8):
            self.apply_layer(layer, x)
