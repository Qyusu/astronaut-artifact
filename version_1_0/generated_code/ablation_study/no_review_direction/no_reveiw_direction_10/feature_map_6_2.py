import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedRedundantCyclicMapWithOverlapAndFixedPhaseShift(BaseFeatureMap):
    """Enhanced Redundant Cyclic Map with Overlap and Fixed Phase Shift.

    This feature map deterministically maps an 80-dimensional PCA-reduced input onto 10 qubits over multiple layers.
    It employs a redundant overlapping feature assignment via the mapping function
        f(l, j, k) = ((j + 2*l + O_k) mod 80) + 1,
    where the effective offsets O_k are fixed as:
        - For RX: 4
        - For RY: 12
        - For RZ: 21
    Each qubit undergoes three sequential rotations with angles computed as
        G * (scaling) * x[f(l,j,k)] + φₗ,
    where G is a global scaling factor and the scaling coefficients for RX, RY, and RZ are γ, α, and β respectively.

    The order of rotations alternates between layers:
        - Even layers (l even): RX → RY → RZ
        - Odd layers (l odd):  RZ → RY → RX
    A fixed phase shift is added to each rotation given by
        φₗ = (π/25) * (l mod 4),
    which helps mitigate barren plateau effects.

    Complementing the rotations, an entanglement block is applied after every layer. The entanglement pattern
    is chosen cyclically based on (l mod 4):
        - l mod 4 == 1: Lattice entanglement (2×5 grid connectivity)
        - l mod 4 == 2: Star entanglement (central hub qubit entangles with all others)
        - l mod 4 == 3: Ring entanglement (neighbor connectivity with wrap-around)
        - l mod 4 == 0: Staircase entanglement (linear chain connectivity)

    Note:
        Although the design is independent of the number of qubits, this implementation is intended to run on a
        10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits.
        layers (int): Number of layers in the circuit. Default is 8.
        alpha (float): Scaling factor for RY rotations. Default is 1.0.
        beta (float): Scaling factor for RZ rotations. Default is 1.0.
        gamma (float): Scaling factor for RX rotations. Default is 1.0.
        G (float): Global scaling factor for all rotations. Default is 1.0.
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
        """Construct the quantum circuit for the Enhanced Redundant Cyclic Map with Overlap and Fixed Phase Shift.

        For each layer l (1-indexed) and for each qubit j (1-indexed), three rotations are applied with angles computed as:
            Even layers (l even):
                RX(G*γ*x[((j+2*l+4) mod 80)] + φₗ) → RY(G*α*x[((j+2*l+12) mod 80)] + φₗ) → RZ(G*β*x[((j+2*l+21) mod 80)] + φₗ)
            Odd layers (l odd):
                RZ(G*β*x[((j+2*l+4) mod 80)] + φₗ) → RY(G*α*x[((j+2*l+12) mod 80)] + φₗ) → RX(G*γ*x[((j+2*l+21) mod 80)] + φₗ)

        where the fixed phase shift is defined as
            φₗ = (π/25) * (l mod 4).

        After the rotations on all qubits in a layer, an entanglement operation is applied. The pattern is chosen in a cyclic
        manner based on (l mod 4):
            - 1: Lattice entanglement (2×5 grid connectivity)
            - 2: Star entanglement (qubit 0 as central hub)
            - 3: Ring entanglement (neighbor connectivity with wrap-around)
            - 0: Staircase entanglement (linear chain connectivity)

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Effective offsets for each rotation determined by the redundant cyclic mapping
        rx_offset: int = 4   # for RX rotation
        ry_offset: int = 12  # for RY rotation
        rz_offset: int = 21  # for RZ rotation
        
        # Loop over layers (using 0-indexed loop, but layer_num is 1-indexed)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            # Compute the fixed phase shift φₗ for the current layer
            phi_l: float = (np.pi / 25) * (layer_num % 4)
            
            # Apply rotations to each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed qubit label for feature mapping
                j: int = qubit + 1
                
                if (layer_num % 2) == 0:
                    # Even layers: apply RX, then RY, then RZ
                    idx_rx: int = ((j + 2 * layer_num + rx_offset) % 80)
                    idx_ry: int = ((j + 2 * layer_num + ry_offset) % 80)
                    idx_rz: int = ((j + 2 * layer_num + rz_offset) % 80)
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                else:
                    # Odd layers: apply RZ, then RY, then RX
                    idx_rz: int = ((j + 2 * layer_num + rx_offset) % 80)  # Use rx_offset for RZ
                    idx_ry: int = ((j + 2 * layer_num + ry_offset) % 80)  # Use ry_offset for RY
                    idx_rx: int = ((j + 2 * layer_num + rz_offset) % 80)  # Use rz_offset for RX
                    qml.RZ(phi=self.G * self.beta   * x[idx_rz] + phi_l, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx_ry] + phi_l, wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx_rx] + phi_l, wires=[qubit])
            
            # Determine the entanglement pattern based on layer_num mod 4:
            mod_ent: int = layer_num % 4
            if mod_ent == 1:
                # Lattice entanglement: connect qubits as a 2x5 grid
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
                # Star entanglement: use qubit 0 as the central hub
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
            elif mod_ent == 3:
                # Ring entanglement: each qubit entangles with its neighbour (wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:  # mod_ent == 0
                # Staircase entanglement: linear chain connectivity
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
