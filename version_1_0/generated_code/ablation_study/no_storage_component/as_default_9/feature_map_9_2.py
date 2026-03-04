import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EarlyReweightingDelayedGlobalDiffusionFeatureMap(BaseFeatureMap):
    """
    Early Re-weighting with Delayed Global Diffusion Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system by dividing it into 8 layers.
    Each layer maps 10 features onto the qubits using dual rotations with angles defined as π·x:
      - For even-numbered layers, the rotation order is RY followed by RZ.
      - For odd-numbered layers, the rotation order is RZ followed by RY.
    After each layer, local entanglement is applied using a standard bipartite grouping, where the qubits are split
    into two groups: A = {0, 1, 2, 3, 4} and B = {5, 6, 7, 8, 9}, with CZ gates applied between each pair (i, j)
    such that i ∈ A and j ∈ B.

    The circuit is segmented into an early block (layers 0–3) and a later block (layers 4–7). After processing
    the early layers, a global all-to-all CZ entanglement block (E_global) is applied to uniformly mix phase information.
    Immediately afterward, a fixed re-weighting layer rotates each qubit by RZ(π/4) to amplify subtle phase differences.
    The later layers are then applied and the circuit concludes with a final global entanglement block.

    The overall unitary is given by:
      U(x) = [∏(l=0 to 3)(U_layer(l) · E_local(l))] · E_global · (⊗_(j=0)^9 R_Z^(j)(π/4)) · [∏(l=4 to 7)(U_layer(l) · E_local(l))] · E_global
    where
      U_layer(l) = { ⨂_(j=0)^9 R_Y(π·x_(10l+j)) R_Z(π·x_(10l+j))  if l is even,
                     ⨂_(j=0)^9 R_Z(π·x_(10l+j)) R_Y(π·x_(10l+j))  if l is odd },
      E_local(l) applies CZ gates between qubits in A = {0,1,2,3,4} and B = {5,6,7,8,9}, and
      E_global applies CZ gates between every distinct pair of qubits.
    """
    
    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Early Re-weighting with Delayed Global Diffusion Feature Map.

        Args:
            n_qubits (int): Number of qubits (default is 10). The input is assumed to be 80-dimensional (8 layers of 10 features).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Early Re-weighting with Delayed Global Diffusion Feature Map.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized appropriately.
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")

        # Helper: standard bipartite grouping for local entanglement
        A = list(range(0, self.n_qubits // 2))      # [0, 1, 2, 3, 4]
        B = list(range(self.n_qubits // 2, self.n_qubits))  # [5, 6, 7, 8, 9]

        # Process early layers: layers 0 to 3
        for layer in range(0, 4):
            start_idx = layer * self.n_qubits
            for j in range(self.n_qubits):
                angle = np.pi * x[start_idx + j]
                if layer % 2 == 0:
                    # Even layer: RY then RZ
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
                else:
                    # Odd layer: RZ then RY
                    qml.RZ(phi=angle, wires=[j])
                    qml.RY(phi=angle, wires=[j])
            # Apply local entanglement for this layer
            for i in A:
                for j in B:
                    qml.CZ(wires=[i, j])

        # Apply global all-to-all entanglement block (E_global)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # Apply fixed re-weighting layer: RZ(π/4) on each qubit
        for j in range(self.n_qubits):
            qml.RZ(phi=np.pi / 4, wires=[j])

        # Process later layers: layers 4 to 7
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
            for i in A:
                for j in B:
                    qml.CZ(wires=[i, j])

        # Apply final global all-to-all entanglement block (E_global)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
