import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridAdaptiveEntanglementMapWithTunablePhaseShift(BaseFeatureMap):
    """
    Hybrid Adaptive Entanglement Map with Tunable Phase Shift

    In this feature map design, an 80-dimensional PCA-reduced input is embedded into a quantum circuit
    via a deterministic cyclic mapping defined as
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    with fixed offsets d₁ = 3, d₂ = 10, and d₃ = 15. For each layer l and for every qubit j (using 1-indexing for the mapping),
    the circuit applies three sequential rotations. The order of rotations depends on the parity of the layer:
      - Even layers (l even): RX → RY → RZ
      - Odd layers (l odd):  RZ → RY → RX
    Each rotation angle is given by the sum of a globally scaled data feature and a tunable fixed phase shift φₗ,
    where φₗ = (π/38) × (l mod 3).

    The entanglement strategy is hybrid:
      - Even layers implement a triple-cycle entanglement pattern, cycling among:
          1. Ring: each qubit entangled with its neighbor (with wrap-around)
          2. Lattice: a 2-row grid connectivity (if possible)
          3. Staircase: a linear chain without wrap-around
      - Odd layers implement a quadruple-cycle entanglement pattern, cycling among:
          1. Ring
          2. Staircase
          3. Lattice
          4. Star: a central qubit entangled with all others

    Hyperparameters:
      n_qubits (int): Number of qubits (the design is independent of qubit count, but executed on a 10-qubit simulator).
      layers (int): Number of layers in the feature map. Default is 6.
      G_gamma (float): Global scaling factor for RX rotations. Default is 1.0.
      G_alpha (float): Global scaling factor for RY rotations. Default is 1.0.
      G_beta (float): Global scaling factor for RZ rotations. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 6, G_gamma: float = 1.0, G_alpha: float = 1.0, G_beta: float = 1.0) -> None:
        """Initialize the Hybrid Adaptive Entanglement Map with Tunable Phase Shift.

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
        """Constructs the quantum circuit for the Hybrid Adaptive Entanglement Map with Tunable Phase Shift.

        The 80-dimensional PCA-reduced input vector x is embedded by applying, for each layer l (1-indexed), a series
        of three rotations on each qubit based on a deterministic cyclic mapping. The mapping for the k-th rotation
        (k = 1 for RX/RZ, k = 2 for RY, k = 3 for RZ/RX) is computed as:
            index = ((j + 2*l + d_k) mod 80),
        where j is the qubit index (1-indexed) and the fixed offsets are defined as:
            d₁ = 3,  d₂ = 10,  d₃ = 15.

        For even-numbered layers (l even), the rotations are applied in the order:
            RX (using d₁), RY (using d₂), RZ (using d₃),
        while for odd-numbered layers (l odd) the order is reversed to:
            RZ (using d₁), RY (using d₂), RX (using d₃).

        Each rotation angle is calculated as [Global Factor × x[index] + φₗ],
        with the tunable fixed phase shift given by:
            φₗ = (π/38) × (l mod 3).

        After the rotations, an entanglement block is applied according to the layer parity:
          - Even layers use a triple-cycle entanglement pattern cycling among ring, lattice, and staircase patterns.
          - Odd layers use a quadruple-cycle entanglement pattern cycling among ring, staircase, lattice, and star patterns.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Fixed offsets for the cyclic mapping
        d1: int = 3
        d2: int = 10
        d3: int = 15

        # Loop over each layer (1-indexed for clarity)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Tunable fixed phase shift φₗ = (π/38) * (layer_num mod 3)
            phase: float = (np.pi / 38) * (layer_num % 3)
            
            # Apply single-qubit rotations for each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed qubit label for the mapping
                j: int = qubit + 1
                if (layer_num % 2) == 0:
                    # Even layer: rotation order RX -> RY -> RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RX(phi=self.G_gamma * x[idx_rx] + phase, wires=[qubit])
                    qml.RY(phi=self.G_alpha * x[idx_ry] + phase, wires=[qubit])
                    qml.RZ(phi=self.G_beta * x[idx_rz] + phase, wires=[qubit])
                else:
                    # Odd layer: rotation order RZ -> RY -> RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RZ(phi=self.G_beta * x[idx_rz] + phase, wires=[qubit])
                    qml.RY(phi=self.G_alpha * x[idx_ry] + phase, wires=[qubit])
                    qml.RX(phi=self.G_gamma * x[idx_rx] + phase, wires=[qubit])
            
            # Apply the entanglement block based on layer parity and a cyclic schedule
            if (layer_num % 2) == 0:
                # Even layers: triple-cycle entanglement (ring, lattice, staircase)
                # Determine cycle: using (layer_num//2 - 1) mod 3
                pattern: int = ((layer_num // 2 - 1) % 3)
                if pattern == 0:
                    # Ring entanglement: adjacent qubits with wrap-around
                    for i in range(self.n_qubits):
                        next_i: int = (i + 1) % self.n_qubits
                        qml.CNOT(wires=[i, next_i])
                elif pattern == 1:
                    # Lattice entanglement: 2-row grid connectivity if possible
                    if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                        n_cols: int = self.n_qubits // 2
                        # Horizontal entanglement for each row
                        for row in range(2):
                            for col in range(n_cols - 1):
                                qubit_idx: int = row * n_cols + col
                                qml.CNOT(wires=[qubit_idx, qubit_idx + 1])
                        # Vertical entanglement between rows
                        for col in range(n_cols):
                            qml.CNOT(wires=[col, col + n_cols])
                    else:
                        # Fallback to ring entanglement if lattice formation is not possible
                        for i in range(self.n_qubits):
                            next_i: int = (i + 1) % self.n_qubits
                            qml.CNOT(wires=[i, next_i])
                elif pattern == 2:
                    # Staircase entanglement: linear chain without wrap-around
                    for i in range(self.n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
            else:
                # Odd layers: quadruple-cycle entanglement (ring, staircase, lattice, star)
                # Determine cycle: using (layer_num//2) mod 4
                pattern: int = (layer_num // 2) % 4
                if pattern == 0:
                    # Ring entanglement
                    for i in range(self.n_qubits):
                        next_i: int = (i + 1) % self.n_qubits
                        qml.CNOT(wires=[i, next_i])
                elif pattern == 1:
                    # Staircase entanglement
                    for i in range(self.n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
                elif pattern == 2:
                    # Lattice entanglement
                    if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                        n_cols: int = self.n_qubits // 2
                        for row in range(2):
                            for col in range(n_cols - 1):
                                qubit_idx: int = row * n_cols + col
                                qml.CNOT(wires=[qubit_idx, qubit_idx + 1])
                        for col in range(n_cols):
                            qml.CNOT(wires=[col, col + n_cols])
                    else:
                        for i in range(self.n_qubits):
                            next_i: int = (i + 1) % self.n_qubits
                            qml.CNOT(wires=[i, next_i])
                elif pattern == 3:
                    # Star entanglement: central qubit (0) entangles with all others
                    for i in range(1, self.n_qubits):
                        qml.CNOT(wires=[0, i])
        
        return
