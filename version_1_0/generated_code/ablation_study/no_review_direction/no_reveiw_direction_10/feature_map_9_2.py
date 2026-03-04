import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class QuadEntanglementCyclicMapWithNonUniformPhaseScheduling(BaseFeatureMap):
    """
    Quad-Entanglement Cyclic Map with Non-Uniform Phase Scheduling

    In this design, the 80-dimensional PCA-reduced input is embedded via a deterministic cyclic mapping
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    where the fixed offsets are d₁ = 2, d₂ = 9, and d₃ = 16. For each layer l (1-indexed) and each qubit j (1-indexed),
    three sequential rotations are applied with the following ordering:
      - Even layers (l even): RX → RY → RZ
      - Odd layers  (l odd):  RZ → RY → RX
    The rotation angles are computed as the sum of a globally scaled data feature and a scheduled phase shift φₗ,
    where φₗ = π/40 for even layers and φₗ = π/35 for odd layers.

    The entanglement block follows an expanded quad-cycle determined by (l mod 4):
      - 0: Ring entanglement
      - 1: Staircase entanglement
      - 2: Lattice entanglement
      - 3: Star entanglement

    Hyperparameters:
      n_qubits (int): Number of qubits (designed to be independent of the qubit count, executed on a 10-qubit simulator).
      layers (int): Number of layers in the feature map. Default is 6.
      G_gamma (float): Global scaling factor for RX rotations. Default is 1.0.
      G_alpha (float): Global scaling factor for RY rotations. Default is 1.0.
      G_beta (float): Global scaling factor for RZ rotations. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 6, G_gamma: float = 1.0, G_alpha: float = 1.0, G_beta: float = 1.0) -> None:
        """Initialize the Quad-Entanglement Cyclic Map with Non-Uniform Phase Scheduling.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers in the feature map. Defaults to 6.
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
        """Constructs the quantum circuit for the Quad-Entanglement Cyclic Map with Non-Uniform Phase Scheduling.

        The 80-dimensional PCA-reduced input vector is embedded into a quantum circuit by applying a series of rotation
        gates and entanglement blocks over multiple layers. For each layer l (1-indexed) and for every qubit j (1-indexed):
          - If l is even, apply rotations in the order RX, RY, RZ using indices 
                idx_rx = ((j + 2*l + 2) mod 80),
                idx_ry = ((j + 2*l + 9) mod 80),
                idx_rz = ((j + 2*l + 16) mod 80).
          - If l is odd, apply rotations in the order RZ, RY, RX using indices
                idx_rz = ((j + 2*l + 2) mod 80),
                idx_ry = ((j + 2*l + 9) mod 80),
                idx_rx = ((j + 2*l + 16) mod 80).
        A non-uniform phase shift is applied to each rotation, where the phase is π/40 for even layers and π/35 for odd layers.

        After the rotations, an entanglement block is applied according to the pattern determined by (l mod 4):
          - 0: Ring entanglement (each qubit entangled with its neighbor, with wrap-around)
          - 1: Staircase entanglement (linear chain without wrap-around)
          - 2: Lattice entanglement (2-row grid connectivity if possible, else fallback to ring)
          - 3: Star entanglement (central qubit entangles with all others)

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Fixed offsets for cyclic mapping
        d1: int = 2
        d2: int = 9
        d3: int = 16

        # Loop over each layer (1-indexed for clarity)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Determine the non-uniform phase shift based on layer parity
            if (layer_num % 2) == 0:
                phase: float = np.pi / 40
            else:
                phase: float = np.pi / 35

            # Apply rotations to each qubit using the cyclic mapping
            for qubit in range(self.n_qubits):
                j: int = qubit + 1  # Convert to 1-indexed for mapping
                if (layer_num % 2) == 0:
                    # Even layer: Rotation order RX -> RY -> RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)  # for RX with offset d1
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)  # for RY with offset d2
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)  # for RZ with offset d3
                    qml.RX(phi=self.G_gamma * x[idx_rx] + phase, wires=[qubit])
                    qml.RY(phi=self.G_alpha * x[idx_ry] + phase, wires=[qubit])
                    qml.RZ(phi=self.G_beta * x[idx_rz] + phase, wires=[qubit])
                else:
                    # Odd layer: Rotation order RZ -> RY -> RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)  # for RZ with offset d1
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)  # for RY with offset d2
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)  # for RX with offset d3
                    qml.RZ(phi=self.G_beta * x[idx_rz] + phase, wires=[qubit])
                    qml.RY(phi=self.G_alpha * x[idx_ry] + phase, wires=[qubit])
                    qml.RX(phi=self.G_gamma * x[idx_rx] + phase, wires=[qubit])
            
            # Determine the entanglement pattern based on the quad-cycle (layer_num mod 4)
            pattern: int = layer_num % 4
            if pattern == 0:
                # Ring entanglement: each qubit entangled with its neighbor (with wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 1:
                # Staircase entanglement: linear chain without wrap-around
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            elif pattern == 2:
                # Lattice entanglement: Use a 2-row grid structure if possible
                if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                    n_cols: int = self.n_qubits // 2
                    # Horizontal entanglement in each row
                    for row in range(2):
                        for col in range(n_cols - 1):
                            qubit_idx: int = row * n_cols + col
                            next_qubit: int = row * n_cols + col + 1
                            qml.CNOT(wires=[qubit_idx, next_qubit])
                    # Vertical entanglement between the two rows
                    for col in range(n_cols):
                        qml.CNOT(wires=[col, col + n_cols])
                else:
                    # Fallback to ring entanglement if lattice cannot be formed
                    for qubit in range(self.n_qubits):
                        next_qubit: int = (qubit + 1) % self.n_qubits
                        qml.CNOT(wires=[qubit, next_qubit])
            elif pattern == 3:
                # Star entanglement: Choose the central qubit (0) to entangle with all others
                for qubit in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, qubit])
        
        return
