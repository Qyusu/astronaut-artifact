import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualPatternRedundantMapWithMinimalOverlap(BaseFeatureMap):
    """
    Optimized Dual-Pattern Redundant Map with Minimal Overlap.

    This feature map embeds an 80-dimensional PCA feature vector onto a quantum state using a deterministic cyclic mapping
    defined as:
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    where the offsets are chosen as d₁ = 2, d₂ = 5, and d₃ = 8. This minimal overlap assignment reduces interference while
    ensuring that every feature is encoded across multiple rotation gates.

    For each layer l (1-indexed) and each qubit j (1-indexed), three sequential rotations are applied:
      - For even layers (l mod 2 == 0): the rotations are applied in the order RX, RY, RZ
            RX: angle = G * γ * x[index_d1] + φₗ
            RY: angle = G * α * x[index_d2] + φₗ
            RZ: angle = G * β * x[index_d3] + φₗ
      - For odd layers (l mod 2 == 1): the rotations are applied in the order RZ, RY, RX
            RZ: angle = G * β * x[index_d1] + φₗ
            RY: angle = G * α * x[index_d2] + φₗ
            RX: angle = G * γ * x[index_d3] + φₗ
    where the indices are computed as:
        index_dk = ((j + 2*l + d_k) mod 80)
    and the fixed phase shift for each layer is given by:
        φₗ = (π/50) * (l mod 2).

    After applying rotations to all qubits in a layer, an entanglement block is applied:
      - Even layers (l mod 2 == 0) employ a ring entanglement: each qubit is entangled with its neighbor (with the last
        qubit entangled with the first).
      - Odd layers (l mod 2 == 1) employ a staircase entanglement: a linear chain connectivity is applied (qubit i entangled
        with qubit i+1).

    Hyperparameters:
        n_qubits (int): Number of qubits (expected to be 10 in the simulator).
        layers (int): Number of layers in the feature map. Default is 6.
        alpha (float): Scaling factor for RY rotation. Default is 1.0.
        beta (float): Scaling factor for RZ rotation. Default is 1.0.
        gamma (float): Scaling factor for RX rotation. Default is 1.0.
        G (float): Global scaling factor for all rotations. Default is 1.0.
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
        """Construct the quantum circuit for the Optimized Dual-Pattern Redundant Map with Minimal Overlap.
        
        Each layer l (1-indexed) applies three sequential rotations on every qubit using a cyclic mapping from the
        80-dimensional feature vector and a reduced phase shift defined by φₗ = (π/50)*(l mod 2).

        For even layers (l mod 2 == 0):
            Apply rotations in the order: RX, RY, RZ with respective angles computed as:
                RX: self.G * self.gamma * x[idx_d1] + φₗ, where idx_d1 = ((j + 2*l + 2) mod 80)
                RY: self.G * self.alpha  * x[idx_d2] + φₗ, where idx_d2 = ((j + 2*l + 5) mod 80)
                RZ: self.G * self.beta   * x[idx_d3] + φₗ, where idx_d3 = ((j + 2*l + 8) mod 80)
        For odd layers (l mod 2 == 1):
            Apply rotations in the order: RZ, RY, RX with respective angles computed as:
                RZ: self.G * self.beta   * x[idx_d1] + φₗ, where idx_d1 = ((j + 2*l + 2) mod 80)
                RY: self.G * self.alpha  * x[idx_d2] + φₗ, where idx_d2 = ((j + 2*l + 5) mod 80)
                RX: self.G * self.gamma * x[idx_d3] + φₗ, where idx_d3 = ((j + 2*l + 8) mod 80)

        After the rotations, an entanglement block is applied:
            - Even layers use a ring entanglement (each qubit entangled with the next, last entangled with first).
            - Odd layers use a staircase (linear chain) entanglement.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Offsets for the mapping function
        d1: int = 2
        d2: int = 5
        d3: int = 8
        
        # Iterate over layers (1-indexed)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Reduced phase shift: φₗ = (π/50) * (l mod 2)
            phi_l: float = (np.pi / 50) * (layer_num % 2)
            
            # Apply rotations for each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed qubit for mapping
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
            
            # Apply entanglement block based on layer parity (using l mod 2)
            if (layer_num % 2) == 0:
                # Even layer: Ring entanglement (each qubit entangled with its neighbor, wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Odd layer: Staircase entanglement (linear chain connectivity)
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
