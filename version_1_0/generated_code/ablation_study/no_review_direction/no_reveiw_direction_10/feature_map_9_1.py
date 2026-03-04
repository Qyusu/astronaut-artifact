import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TunedPhaseAndAdjustedOffsetMapWithTripleEntanglementCycle(BaseFeatureMap):
    """
    Tuned Phase and Adjusted Offset Map with Triple Entanglement Cycle

    In this design, the 80-dimensional PCA-reduced input is embedded using a deterministic cyclic mapping function
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    with fixed offsets d1 = 3, d2 = 10, and d3 = 15. For each layer l (1-indexed) and qubit j (1-indexed), three sequential
    rotations are applied. The rotation order is dependent on the parity of the layer:
      - Even layers (l mod 2 == 0): RX → RY → RZ
      - Odd layers  (l mod 2 == 1): RZ → RY → RX
    Each rotation angle is computed as the sum of a scaled input feature and a fixed phase shift
        φₗ = (π/38) × (l mod 3).

    The entanglement block cycles through three distinct patterns based on (l mod 3):
      - 0: Ring entanglement (each qubit entangled with its neighbor, with wrap-around)
      - 1: Lattice entanglement (2-row grid connectivity when possible)
      - 2: Staircase entanglement (linear chain without wrap-around)

    The global scaling parameters (Gγ, Gα, Gβ) allow calibration of the rotation angles based on PCA variance,
    ensuring that the rotations lie within the operational ranges of the quantum hardware. This feature map is
    non-trainable and fully linear, designed for robust QSVM classification on a 10-qubit simulator.

    Hyperparameters:
      n_qubits (int): Number of qubits (the design is independent of the number of qubits, but will run on 10 qubits).
      layers (int): Number of layers in the feature map. Default is 6.
      G_gamma (float): Global scaling factor for RX rotations. Default is 1.0.
      G_alpha (float): Global scaling factor for RY rotations. Default is 1.0.
      G_beta (float): Global scaling factor for RZ rotations. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 6, G_gamma: float = 1.0, G_alpha: float = 1.0, G_beta: float = 1.0) -> None:
        """Initialize the Tuned Phase and Adjusted Offset Map with Triple Entanglement Cycle.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers. Defaults to 6.
            G_gamma (float, optional): Global scaling factor for RX rotations. Defaults to 1.0.
            G_alpha (float, optional): Global scaling factor for RY rotations. Defaults to 1.0.
            G_beta (float, optional): Global scaling factor for RZ rotations. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.G_gamma: float = G_gamma
        self.G_alpha: float = G_alpha
        self.G_beta: float = G_beta

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Tuned Phase and Adjusted Offset Map with Triple Entanglement Cycle.

        The 80-dimensional input vector is embedded into a quantum circuit via sequential rotations and entanglement blocks.
        For each layer l (1-indexed) and qubit j (1-indexed), three rotations are applied with angles computed as:
            angle = (Global Scaling) * (Rotation-specific scale) * x[f(l,j,k) - 1] + φₗ,
        where f(l,j,k) = ((j + 2*l + d_k) mod 80) + 1 with fixed offsets d1 = 3, d2 = 10, and d3 = 15, and
            φₗ = (π/38) * (l mod 3).
        The rotation order is defined as:
          - Even layers: RX → RY → RZ
          - Odd layers:  RZ → RY → RX
        After the rotations, an entanglement block is applied according to the pattern determined by (l mod 3):
          0: Ring, 1: Lattice, 2: Staircase.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Fixed offsets for the cyclic mapping
        d1: int = 3
        d2: int = 10
        d3: int = 15

        # Loop over each layer (using 1-indexing for clarity)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Phase shift for this layer: φₗ = (π/38) * (layer_num mod 3)
            phi_l: float = (np.pi / 38) * (layer_num % 3)

            # Apply rotations to each qubit
            for qubit in range(self.n_qubits):
                j: int = qubit + 1  # converting to 1-index for the mapping
                if (layer_num % 2) == 0:
                    # Even layer: Rotation order RX → RY → RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)  # index for RX
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)  # index for RY
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)  # index for RZ
                    qml.RX(phi=self.G_gamma * x[idx_rx] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G_alpha * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RZ(phi=self.G_beta * x[idx_rz] + phi_l, wires=[qubit])
                else:
                    # Odd layer: Rotation order RZ → RY → RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)  # index for RZ
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)  # index for RY
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)  # index for RX
                    qml.RZ(phi=self.G_beta * x[idx_rz] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G_alpha * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RX(phi=self.G_gamma * x[idx_rx] + phi_l, wires=[qubit])
            
            # Determine entanglement pattern based on layer_num mod 3
            pattern: int = layer_num % 3
            if pattern == 0:
                # Ring entanglement: each qubit entangled with its neighbor (wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 1:
                # Lattice entanglement: form a 2-row grid when possible
                if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                    n_cols: int = self.n_qubits // 2
                    # Horizontal entanglement within each row
                    for row in range(2):
                        for col in range(n_cols - 1):
                            qubit_index: int = row * n_cols + col
                            next_qubit: int = row * n_cols + col + 1
                            qml.CNOT(wires=[qubit_index, next_qubit])
                    # Vertical entanglement between rows
                    for col in range(n_cols):
                        qml.CNOT(wires=[col, col + n_cols])
                else:
                    # Fallback to ring entanglement if lattice structure cannot be formed
                    for qubit in range(self.n_qubits):
                        next_qubit: int = (qubit + 1) % self.n_qubits
                        qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 2:
                # Staircase entanglement: linear chain without wrap-around
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
        
        return
