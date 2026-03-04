import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidpointCalibratedRZReweightingFeatureMap(BaseFeatureMap):
    """
    Midpoint Calibrated RZ Re-weighting Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system by dividing
    the input into 8 layers (with 10 features per layer). Each layer applies dual rotations using a fixed
    linear mapping (angle = π·x) and then embeds local entanglement via CZ gates based on a standard bipartite
    split (A = {0,1,2,3,4} and B = {5,6,7,8,9}).

    For even-indexed layers, the rotation sequence is RY followed by RZ; for odd-indexed layers, it is
    RZ followed by RY. After processing the early block (layers 0–3), a global all-to-all CZ entanglement block
    is applied to uniformly mix phase information across qubits, immediately followed by a fixed re-weighting
    layer that applies an RZ rotation of π/8 on every qubit. Finally, the later block (layers 4–7) is applied,
    and the circuit concludes with a final global entanglement block.

    The overall unitary transformation is given by:
      U(x) = [∏ₗ₌₀³ (U_layer(l) · E_local(l))] · (E_global · (⊗ⱼ₌₀⁹ R_Z^(j)(π/8))) · [∏ₗ₌₄⁷ (U_layer(l) · E_local(l))] · E_global,
    where
      U_layer(l) = { ⨂ⱼ₌₀⁹ R_Y(π·x₍₁₀l₊ⱼ₎) R_Z(π·x₍₁₀l₊ⱼ₎)  if l is even,
                     ⨂ⱼ₌₀⁹ R_Z(π·x₍₁₀l₊ⱼ₎) R_Y(π·x₍₁₀l₊ⱼ₎)  if l is odd },
      E_local(l) applies CZ gates between every pair (i, j) with i in {0,1,2,3,4} and j in {5,6,7,8,9}, and
      E_global applies CZ gates between every distinct pair of qubits.
    """
    
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Midpoint Calibrated RZ Re-weighting Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input is assumed to be 80-dimensional (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8
        
    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Midpoint Calibrated RZ Re-weighting Feature Map.

        Args:
            x (np.ndarray): Input data array of shape (80,) with values normalized to [0, 1].
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Define the static bipartite grouping for local entanglement
        group_A = [0, 1, 2, 3, 4]
        group_B = [5, 6, 7, 8, 9]
        
        # Process early layers (l = 0 to 3)
        for layer in range(0, 4):
            start_idx = layer * self.n_qubits
            for j in range(self.n_qubits):
                angle = np.pi * x[start_idx + j]
                if layer % 2 == 0:
                    # Even layer: apply RY then RZ
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
                else:
                    # Odd layer: apply RZ then RY
                    qml.RZ(phi=angle, wires=[j])
                    qml.RY(phi=angle, wires=[j])
            # Apply local entanglement: CZ between every qubit in group_A and every qubit in group_B
            for i in group_A:
                for j in group_B:
                    qml.CZ(wires=[i, j])
        
        # Apply global all-to-all entanglement block (E_global) across all qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Apply fixed re-weighting layer: RZ rotation of π/8 on every qubit
        for j in range(self.n_qubits):
            qml.RZ(phi=np.pi / 8, wires=[j])
        
        # Process later layers (l = 4 to 7)
        for layer in range(4, 8):
            start_idx = layer * self.n_qubits
            for j in range(self.n_qubits):
                angle = np.pi * x[start_idx + j]
                if layer % 2 == 0:
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])
                    qml.RY(phi=angle, wires=[j])
            # Apply local entanglement for this layer
            for i in group_A:
                for j in group_B:
                    qml.CZ(wires=[i, j])
        
        # Apply final global all-to-all entanglement block (E_global)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
