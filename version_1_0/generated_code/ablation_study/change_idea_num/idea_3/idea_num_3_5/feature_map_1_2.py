import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridMultiAxisEncodingRingEntanglementMap(BaseFeatureMap):
    """
    Hybrid Multi-Axis Encoding with Ring Entanglement feature map.

    This feature map embeds an 80-dimensional classical input into a quantum state by encoding two features per qubit in each layer.
    For every layer, each qubit undergoes a Z-rotation and then a Y-rotation with angles set to 2π times the corresponding feature value.
    After the encoding operations, a ring entanglement is applied where each qubit is entangled with its immediate neighbors using CNOT gates,
    forming a closed cycle. Optionally, a fixed-pattern global entanglement layer (using predetermined non-adjacent CNOT connections)
    can be interleaved with the ring entanglement to capture non-local correlations.

    The complete circuit architecture is given by:
      |Φ(x)⟩ = ∏ₗ [ U_ent,ring ( ⨂₍q₌₁₎ⁿ ( R_z(2π x_{2q-1+(l-1)2n}) R_y(2π x_{2q+(l-1)2n}) ) ) ] |0⟩,
    where L = 80 / (2*n_qubits). If the input features do not exactly fill the L layers, missing rotations default to 0.
    """

    def __init__(self, n_qubits: int = 10, reps: int = None, global_entanglement: bool = False) -> None:
        """
        Initialize the Hybrid Multi-Axis Encoding with Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            reps (int, optional): Number of layers. Each layer encodes 2*n_qubits features. 
                                  If None, it is computed as the ceiling of 80/(2*n_qubits).
            global_entanglement (bool): If True, applies an additional fixed-pattern global entanglement layer after the ring entanglement.
                                         Default is False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        
        # Determine number of layers based on encoding two features per qubit per layer
        if reps is None:
            reps = int(np.ceil(80 / (2 * n_qubits)))
        self.reps: int = reps
        self.global_entanglement: bool = global_entanglement

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Hybrid Multi-Axis Encoding with Ring Entanglement feature map.

        The 80-dimensional input vector x is divided into layers with 2*n_qubits features each.
        In every layer, each qubit q is first rotated around the Z axis (R_z) using the feature at index (2q + layer*2*n_qubits)
        and then rotated around the Y axis (R_y) using the feature at index (2q+1 + layer*2*n_qubits), with the rotation angle given by 2π times the feature value.
        A ring entanglement (cyclic CNOT operations) is then applied to all qubits. Optionally, a global entanglement layer is applied
        to interleave fixed-pattern entanglement across non-adjacent qubits.

        Args:
            x (np.ndarray): Input data vector with shape (80,).
        """
        total_features: int = x.shape[0]
        
        for layer in range(self.reps):
            # Encode two features per qubit using R_z and R_y rotations
            for qubit in range(self.n_qubits):
                # Compute indices for the features corresponding to the current qubit and layer
                index_rz: int = layer * (2 * self.n_qubits) + 2 * qubit
                index_ry: int = index_rz + 1

                angle_rz: float = 2 * np.pi * x[index_rz] if index_rz < total_features else 0.0
                angle_ry: float = 2 * np.pi * x[index_ry] if index_ry < total_features else 0.0

                qml.RZ(phi=angle_rz, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
            
            # Apply ring entanglement: each qubit entangled with its immediate neighbor in a cyclic manner
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            # Complete the ring by connecting the last qubit back to the first
            qml.CNOT(wires=[self.n_qubits - 1, 0])
            
            # Optionally apply a fixed-pattern global entanglement layer for enhanced non-local correlations
            if self.global_entanglement:
                if self.n_qubits % 2 == 0:
                    half: int = self.n_qubits // 2
                    for i in range(half):
                        qml.CNOT(wires=[i, i + half])
                else:
                    # For odd number of qubits, pair each qubit with the one roughly on the opposite side, avoiding duplicates
                    for i in range(self.n_qubits):
                        j: int = (i + self.n_qubits // 2) % self.n_qubits
                        if i < j:
                            qml.CNOT(wires=[i, j])
