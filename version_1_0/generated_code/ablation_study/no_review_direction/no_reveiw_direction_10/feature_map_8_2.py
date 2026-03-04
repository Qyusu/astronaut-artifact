import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DynamicQuadEntanglementRedundantMapWithOptimizedOffsets(BaseFeatureMap):
    """
    Dynamic Quad-Entanglement Redundant Map with Optimized Offsets

    This feature map encodes an 80-dimensional input vector using a cyclic mapping function
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    where the fixed offsets are d1 = 2, d2 = 8, and d3 = 14. For each layer l (1-indexed) and qubit j (1-indexed),
    three rotations are applied. The rotation order is determined by the parity of the layer:
      - Even layers (l mod 2 == 0): RX → RY → RZ
      - Odd layers  (l mod 2 == 1): RZ → RY → RX
    Each rotation angle is given by:
         angle = G * (scaling factor) * x[f(l, j, k) - 1] + φ_l,
    where G is a global scaling factor and the fixed phase shift is defined as
         φ_l = (π/45) * (l mod 4).

    After the rotations, an entanglement block is applied that cycles through four
    patterns based on (l mod 4):
      - 0: Ring entanglement (each qubit entangled with its neighbor with wrap-around)
      - 1: Staircase entanglement (linear chain connectivity)
      - 2: Lattice entanglement (2-row grid layout if possible)
      - 3: Star entanglement (central qubit entangles with all others)

    Hyperparameters:
      n_qubits (int): Number of qubits (designed to run on a 10-qubit simulator, but independent of n_qubits).
      layers (int): Number of layers in the feature map. Default is 6.
      alpha (float): Scaling factor for the RY rotation. Default is 1.0.
      beta (float): Scaling factor for the RZ rotation. Default is 1.0.
      gamma (float): Scaling factor for the RX rotation. Default is 1.0.
      G (float): Global scaling factor for all rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 6, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, G: float = 1.0) -> None:
        """Initialize the Dynamic Quad-Entanglement Redundant Map with Optimized Offsets.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers. Defaults to 6.
            alpha (float, optional): Scaling factor for RY rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for RZ rotation. Defaults to 1.0.
            gamma (float, optional): Scaling factor for RX rotation. Defaults to 1.0.
            G (float, optional): Global scaling factor. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.G: float = G

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Dynamic Quad-Entanglement Redundant Map with Optimized Offsets.

        The 80-dimensional input vector is encoded into rotations applied to each qubit. The mapping
        function f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1, uses fixed offsets d1 = 2, d2 = 8, and d3 = 14 for the three rotations.
        Even layers apply rotations in the RX → RY → RZ order, while odd layers apply rotations in the
        RZ → RY → RX order. Each rotation angle is scaled by a global factor G and is offset by a fixed phase
        φ_l = (π/45) * (l mod 4), introducing additional diversity.

        An entanglement block then couples the qubits using one of four patterns, determined by (l mod 4):
          - 0: Ring entanglement (neighbors with wrap-around)
          - 1: Staircase entanglement (linear chain)
          - 2: Lattice entanglement (2-row grid if possible)
          - 3: Star entanglement (central qubit entangles with all others)

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        
        # Fixed offsets for the cyclic mapping
        d1: int = 2
        d2: int = 8
        d3: int = 14
        
        # Loop through each layer (1-indexed for clarity)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Compute fixed phase shift for this layer: φ_l = (π/45) * (layer_num mod 4)
            phi_l: float = (np.pi / 45) * (layer_num % 4)
            
            # Apply rotations for each qubit
            for qubit in range(self.n_qubits):
                j: int = qubit + 1  # 1-indexed qubit number for mapping
                
                if (layer_num % 2) == 0:
                    # Even layer: Rotation order RX -> RY -> RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                else:
                    # Odd layer: Rotation order RZ -> RY -> RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
            
            # Determine the entanglement pattern based on layer_num mod 4
            pattern: int = layer_num % 4
            
            if pattern == 0:
                # Ring entanglement: each qubit entangled with its neighbor (with wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 1:
                # Staircase entanglement: linear chain connectivity (no wrap-around)
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            elif pattern == 2:
                # Lattice entanglement: use a 2-row grid if possible
                if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                    n_cols: int = self.n_qubits // 2
                    # Horizontal entanglement in each row
                    for row in range(2):
                        for col in range(n_cols - 1):
                            qubit_index: int = row * n_cols + col
                            next_qubit: int = row * n_cols + col + 1
                            qml.CNOT(wires=[qubit_index, next_qubit])
                    # Vertical entanglement connecting the two rows
                    for col in range(n_cols):
                        qml.CNOT(wires=[col, col + n_cols])
                else:
                    # Fallback to ring entanglement if 2-row lattice is not possible
                    for qubit in range(self.n_qubits):
                        next_qubit: int = (qubit + 1) % self.n_qubits
                        qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 3:
                # Star entanglement: designate qubit 0 as the central qubit
                for qubit in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, qubit])
        
        return
