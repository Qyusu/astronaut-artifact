import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MidpointRYReweightingFeatureMap(BaseFeatureMap):
    """
    Midpoint RY Re-weighting Feature Map with Consolidated Global Diffusion

    This feature map encodes an 80-dimensional (PCA-reduced) input into a 10-qubit system by dividing it into 8
    sequential layers (each with 10 features). For each layer, dual rotations are applied with angles defined as π * x,
    where x is the normalized feature value:
      - Even-numbered layers (l = 0, 2, 4, 6) perform RY followed by RZ rotations.
      - Odd-numbered layers (l = 1, 3, 5, 7) perform RZ followed by RY rotations.

    After each layer, local entanglement is introduced via CZ gates between qubits in a standard bipartite split
    with groups A = {0, 1, 2, 3, 4} and B = {5, 6, 7, 8, 9}.

    The circuit is structured as follows:
      1. Process early layers (l = 0 to 3): For each layer, apply the corresponding dual rotations and local entanglement.
      2. Apply a global all-to-all CZ entanglement block (E_global) to uniformly mix phase information across qubits.
      3. Apply a fixed re-weighting layer that performs an RY rotation by π/3 on every qubit.
      4. Process later layers (l = 4 to 7): For each layer, apply dual rotations and local entanglement as before.

    Overall, the unitary transformation U(x) is given by:
      U(x) = (∏ₗ₌₀³ [U_layer(l) · E_local(l)]) ⋅ (E_global ⋅ (⊗ⱼ₌₀⁹ R_Y^(j)(π/3))) ⋅ (∏ₗ₌₄⁷ [U_layer(l) · E_local(l)])

    where
      U_layer(l) = { ⨂₍ⱼ₌₀⁹ R_Y(π·x₍₁₀l₊ⱼ₎) R_Z(π·x₍₁₀l₊ⱼ₎)  if l is even,
                      ⨂₍ⱼ₌₀⁹ R_Z(π·x₍₁₀l₊ⱼ₎) R_Y(π·x₍₁₀l₊ⱼ₎)  if l is odd },
      E_local(l) = ∏₍₍i ∈ {0,…,4}, j ∈ {5,…,9}₎₎ CZ_{ij}, and
      E_global = ∏₍₀ ≤ i < j ≤ 9₎ CZ_{ij}.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Midpoint RY Re-weighting Feature Map.

        Args:
            n_qubits (int): Number of qubits to use (default is 10). The input is assumed to be 80-dimensional
                            (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = 8

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Midpoint RY Re-weighting Feature Map with Consolidated Global Diffusion.

        Args:
            x (np.ndarray): Input data array of shape (80,) with values normalized to [0, 1].
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
        
        # Define fixed bipartite groups for local entanglement
        group_A = [0, 1, 2, 3, 4]
        group_B = [5, 6, 7, 8, 9]
        
        # Process early layers: l = 0 to 3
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
        
        # Apply global all-to-all entanglement block (E_global)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
        
        # Apply fixed re-weighting layer: RY(π/3) on every qubit
        for j in range(self.n_qubits):
            qml.RY(phi=np.pi/3, wires=[j])
        
        # Process later layers: l = 4 to 7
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
            for i in group_A:
                for j in group_B:
                    qml.CZ(wires=[i, j])
