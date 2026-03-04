import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedOverlapMapWithPhaseOffsetAndExtendedEntanglement(BaseFeatureMap):
    """Refined Overlap Map with Phase Offset and Extended Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input across 10 qubits using a
    deterministic mapping function and multiple layers. For each layer l (1-indexed) and each qubit j (1-indexed),
    the input feature is selected according to:
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    with fixed offsets d₁ = 2, d₂ = 11, and d₃ = 20. Each qubit undergoes three sequential rotations whose angles are given by
        G * (scaling factor) * x[f(l,j,k)] + φₗ,
    where G is a global scaling factor and the scaling factors for RX, RY, and RZ are γ, α, and β respectively.

    The order of rotations alternates between layers:
        - Even layers (l even): RX, then RY, then RZ
        - Odd layers  (l odd):  RZ, then RY, then RX
    A controlled phase offset φₗ = (π/20) * (l mod 4) is added to each rotation angle to introduce phase diversity.

    After the rotations, an entanglement block is applied based on l mod 4 that cycles through four fixed patterns:
        - If (l mod 4) == 1: Star entanglement (central qubit entangles with all others)
        - If (l mod 4) == 2: Lattice entanglement (2×5 grid connectivity)
        - If (l mod 4) == 3: Ring entanglement (neighbor connectivity with wrap-around)
        - If (l mod 4) == 0: Staircase entanglement (linear chain connectivity)

    Note:
        The mapping and entanglement scheme is independent of the number of qubits; however, this circuit will be executed
        on a 10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits.
        layers (int): Number of layers in the circuit. Default: 8.
        alpha (float): Scaling factor for RY rotations. Default: 1.0.
        beta (float): Scaling factor for RZ rotations. Default: 1.0.
        gamma (float): Scaling factor for RX rotations. Default: 1.0.
        G (float): Global scaling factor for rotations. Default: 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, G: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.G: float = G

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Refined Overlap Map with Phase Offset and Extended Entanglement.

        For each layer l (1-indexed) and for each qubit j (1-indexed), three rotations are applied according to:
            Even layers (l even):
                RX(G·γ·x[f(l,j,1)] + φₗ) → RY(G·α·x[f(l,j,2)] + φₗ) → RZ(G·β·x[f(l,j,3)] + φₗ)
            Odd layers (l odd):
                RZ(G·β·x[f(l,j,1)] + φₗ) → RY(G·α·x[f(l,j,2)] + φₗ) → RX(G·γ·x[f(l,j,3)] + φₗ)

        where f(l, j, k) = ((j + 2*l + dₖ) mod 80) + 1 with d₁ = 2, d₂ = 11, and d₃ = 20, and the phase offset is
            φₗ = (π/20) * (l mod 4).

        After the rotations, an entanglement block U_ent^(l) is applied based on l mod 4:
            - l mod 4 == 1: Star entanglement (qubit 0 acts as the central hub).
            - l mod 4 == 2: Lattice entanglement (2×5 grid with horizontal and vertical CNOT connections).
            - l mod 4 == 3: Ring entanglement (each qubit entangled with its neighbor in a ring).
            - l mod 4 == 0: Staircase entanglement (linear chain connectivity).

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Fixed offsets based on PCA correlation analysis
        d1: int = 2
        d2: int = 11
        d3: int = 20
        
        # Loop over each layer (using 0-indexed loop; layer_num is 1-indexed)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Compute phase offset φₗ for the current layer
            phi_l: float = (np.pi / 20) * (layer_num % 4)
            
            # Apply rotations for each qubit
            for qubit in range(self.n_qubits):
                # Using 1-indexed numbering for calculation
                j: int = qubit + 1
                
                # Compute feature indices (0-indexed) using the mapping function
                idx1: int = ((j + 2 * layer_num + d1) % 80)
                idx2: int = ((j + 2 * layer_num + d2) % 80)
                idx3: int = ((j + 2 * layer_num + d3) % 80)
                
                # Determine rotation order based on layer parity
                if (layer_num % 2) == 0:
                    # Even layers: RX, then RY, then RZ
                    qml.RX(phi=self.G * self.gamma * x[idx1] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx2] + phi_l, wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx3] + phi_l, wires=[qubit])
                else:
                    # Odd layers: RZ, then RY, then RX
                    qml.RZ(phi=self.G * self.beta   * x[idx1] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx2] + phi_l, wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx3] + phi_l, wires=[qubit])
            
            # Apply entanglement block based on layer_num mod 4
            mod_ent: int = layer_num % 4
            if mod_ent == 1:
                # Star entanglement: use qubit 0 as central hub to entangle with all other qubits
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
            elif mod_ent == 2:
                # Lattice entanglement: Arrange qubits in a 2×5 grid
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
            elif mod_ent == 3:
                # Ring entanglement: Connect each qubit with its neighbor (with wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:  # mod_ent == 0
                # Staircase entanglement: Linear chain connectivity
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
