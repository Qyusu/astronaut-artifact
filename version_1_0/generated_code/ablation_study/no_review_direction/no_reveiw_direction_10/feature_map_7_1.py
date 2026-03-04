import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedOverlapMapWithCalibratedReducedPhaseShift(BaseFeatureMap):
    """
    Simplified Overlap Map with Calibrated Reduced Phase Shift.

    This feature map embeds an 80-dimensional PCA feature vector into a 10-qubit quantum state using a
    deterministic cyclic mapping with redundant overlapping indices. For each layer l (1-indexed) and qubit j
    (1-indexed), three rotations are applied according to the mapping function:
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    with d₁ = 1, d₂ = 7, and d₃ = 13. The rotation order depends on the parity of l:
        - Even layers (l even): RX → RY → RZ
        - Odd layers (l odd):  RZ → RY → RX
    Each rotation angle is computed as a linear function of the corresponding feature scaled by a global factor G
    and a feature-specific scaling (γ for RX, α for RY, β for RZ) plus a fixed phase shift
        φₗ = (π/50) * (l mod 3).
    After the rotations on all qubits in each layer, an entanglement block is applied. The entanglement pattern is
    chosen based on (l mod 3):
        - 0: Ring entanglement (each qubit entangled with its neighbor in a ring)
        - 1: Lattice entanglement (2×5 grid connectivity)
        - 2: Staircase entanglement (linear chain connectivity)

    This design balances expressivity and noise resilience on NISQ devices by limiting rotation angles and
    employing a reduced entanglement scheme.

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for this implementation).
        layers (int): Number of layers in the feature map. Default is 6.
        alpha (float): Scaling factor for RY rotations. Default is 1.0.
        beta (float): Scaling factor for RZ rotations. Default is 1.0.
        gamma (float): Scaling factor for RX rotations. Default is 1.0.
        G (float): Global scaling factor applied to all rotation angles. Default is 1.0.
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
        """Construct the quantum circuit for the Simplified Overlap Map with Calibrated Reduced Phase Shift.

        For each layer l (1-indexed) and for each qubit j (1-indexed), three sequential rotations are applied with angles:
            Even layers (l even):
                RX: G * γ * x[((j + 2*l + 1) mod 80)] + φₗ
                RY: G * α * x[((j + 2*l + 7) mod 80)] + φₗ
                RZ: G * β * x[((j + 2*l + 13) mod 80)] + φₗ
            Odd layers (l odd):
                RZ: G * β * x[((j + 2*l + 1) mod 80)] + φₗ
                RY: G * α * x[((j + 2*l + 7) mod 80)] + φₗ
                RX: G * γ * x[((j + 2*l + 13) mod 80)] + φₗ
        where the fixed phase shift is defined as:
            φₗ = (π/50) * (l mod 3).

        After applying the rotations for all qubits in a layer, an entanglement block is applied according to l mod 3:
            - l mod 3 == 0: Ring entanglement (each qubit entangles with its next neighbor, wrap-around at the end).
            - l mod 3 == 1: Lattice entanglement (qubits arranged in a 2×5 grid, entangling horizontally and vertically).
            - l mod 3 == 2: Staircase entanglement (linear chain connectivity).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Constants for the cyclic mapping for each rotation
        d1: int = 1   # for first rotation (RX in even layers, RZ in odd layers)
        d2: int = 7   # for second rotation (RY in both cases)
        d3: int = 13  # for third rotation (RZ in even layers, RX in odd layers)
        
        # Loop over layers (using 0-index, but layer_num is 1-indexed)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Compute fixed phase shift for current layer
            phi_l: float = (np.pi / 50) * (layer_num % 3)
            
            # Apply rotations to each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed qubit identifier for mapping
                j: int = qubit + 1
                
                if (layer_num % 2) == 0:
                    # Even layer: order RX -> RY -> RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                else:
                    # Odd layer: order RZ -> RY -> RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
            
            # Apply entanglement block based on layer_num mod 3
            mod_ent: int = layer_num % 3
            if mod_ent == 0:
                # Ring entanglement: each qubit entangles with its neighbor (wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            elif mod_ent == 1:
                # Lattice entanglement: arrange qubits in a 2x5 grid
                # Horizontal connections
                for row in range(2):
                    for col in range(4):
                        ctrl: int = row * 5 + col
                        tgt: int = row * 5 + col + 1
                        qml.CNOT(wires=[ctrl, tgt])
                # Vertical connections
                for col in range(5):
                    ctrl: int = col
                    tgt: int = col + 5
                    qml.CNOT(wires=[ctrl, tgt])
            elif mod_ent == 2:
                # Staircase entanglement: linear chain
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
