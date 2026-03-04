import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedRedundantMapWithAdjustedPhaseScheduling(BaseFeatureMap):
    """
    Enhanced Redundant Map with Adjusted Phase Scheduling

    This feature map encodes an 80-dimensional, PCA-reduced input vector onto a quantum state using a cyclic mapping:
         f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    with fixed offsets d₁ = 3, d₂ = 9, and d₃ = 15. For each layer l (1-indexed) and each qubit j (1-indexed), three sequential rotations
    are applied. The rotation order depends on the parity of the layer:
      - Even layers (l mod 2 == 0): RX → RY → RZ
      - Odd layers  (l mod 2 == 1): RZ → RY → RX
    Each rotation angle is computed as:
         angle = G * (scaling factor) * x[f(l, j, k) - 1] + φₗ,
    where G is a global scaling factor and the fixed phase shift is defined as
         φₗ = (π/40) * (l mod 3).

    After the rotations, an entanglement block is applied that cycles through three patterns based on (l mod 3):
      - If (l mod 3) == 0: ring entanglement (each qubit entangled with its neighbor, with wrap-around)
      - If (l mod 3) == 1: lattice entanglement (assuming a 2-row layout when possible)
      - If (l mod 3) == 2: staircase entanglement (linear chain connectivity)

    Hyperparameters:
        n_qubits (int): Number of qubits (the circuit is designed to execute on a 10-qubit simulator, but is independent of n_qubits).
        layers (int): Number of layers in the feature map. Default is 6.
        alpha (float): Scaling factor for the RY rotation. Default is 1.0.
        beta (float): Scaling factor for the RZ rotation. Default is 1.0.
        gamma (float): Scaling factor for the RX rotation. Default is 1.0.
        G (float): Global scaling factor for all rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 6, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, G: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.G: float = G

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Enhanced Redundant Map with Adjusted Phase Scheduling.

        The 80-dimensional input vector is cyclically mapped to the qubits using fixed offsets d₁ = 3, d₂ = 9, and d₃ = 15.
        For each layer l (starting from 1), each qubit j undergoes three sequential rotations with a fixed phase
        shift φₗ = (π/40) * (l mod 3). The rotation order is determined by the parity of the layer:
          - Even layers: RX, then RY, then RZ
          - Odd layers:  RZ, then RY, then RX
        Following the rotations, an entanglement block is applied with one of three patterns based on (l mod 3):
          - 0: Ring entanglement
          - 1: Lattice entanglement (using a 2-row layout when possible)
          - 2: Staircase entanglement

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Fixed offsets for the cyclic mapping
        d1: int = 3
        d2: int = 9
        d3: int = 15
        
        # Iterate over layers (1-indexed for clarity)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Compute the fixed phase shift: φₗ = (π/40) * (layer_num mod 3)
            phi_l: float = (np.pi / 40) * (layer_num % 3)
            
            # Apply rotations for each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed qubit number for mapping
                j: int = qubit + 1
                
                if (layer_num % 2) == 0:
                    # Even layer: Rotation order RX, then RY, then RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                else:
                    # Odd layer: Rotation order RZ, then RY, then RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
            
            # Determine the entanglement pattern based on layer_num mod 3
            pattern: int = layer_num % 3
            
            if pattern == 0:
                # Ring entanglement: each qubit is entangled with its neighbor (with wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 1:
                # Lattice entanglement: attempt to arrange qubits in a 2-row grid if possible
                if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                    n_cols: int = self.n_qubits // 2
                    n_rows: int = 2
                    # Horizontal entanglement for each row
                    for row in range(n_rows):
                        for col in range(n_cols - 1):
                            qubit_index: int = row * n_cols + col
                            next_qubit: int = row * n_cols + (col + 1)
                            qml.CNOT(wires=[qubit_index, next_qubit])
                    # Vertical entanglement connecting the two rows
                    for col in range(n_cols):
                        top_qubit: int = col
                        bottom_qubit: int = col + n_cols
                        qml.CNOT(wires=[top_qubit, bottom_qubit])
                else:
                    # Fallback to ring entanglement if a lattice arrangement isn't possible
                    for qubit in range(self.n_qubits):
                        next_qubit: int = (qubit + 1) % self.n_qubits
                        qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 2:
                # Staircase entanglement: linear chain connectivity
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])

        return
