import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EigenvalueWeightedCyclicMapWithStarHybridEntanglement(BaseFeatureMap):
    """
    Eigenvalue-Weighted Cyclic Map with Star Hybrid Entanglement

    In this feature map, an 80-dimensional input vector is embedded into a 10-qubit circuit using a deterministic
    cyclic mapping defined as:
        f(l, j, k) = ((j + 2*l + d_k) mod 80) + 1,
    with fixed offsets d₁ = 3, d₂ = 9, and d₃ = 15. For each layer l (1-indexed) and each qubit j (1-indexed), three
    rotations are applied. The order of rotations depends on the parity of the layer:
      - Even layers: RX → RY → RZ
      - Odd layers:  RZ → RY → RX
    The rotation angles are computed as [scaling factor × x[index] + phase], where the phase shift is non-uniform:
      - Even layers use φₑ = π/36
      - Odd layers use φₒ = π/32

    The entanglement stage is hybrid:
      - Even layers adopt a triple-cycle pattern that rotates among ring, lattice, and staircase entanglement.
      - Odd layers consistently use a star entanglement pattern.

    Additionally, a fixed error mitigation threshold is applied to clamp rotation deviations, ensuring robustness on NISQ devices.

    Hyperparameters:
        n_qubits (int): Number of qubits (typically 10 for this design).
        layers (int): Number of layers in the feature map. Default is 6.
        G_gamma (float): Global scaling factor for RX rotations. Default is 1.0.
        G_alpha (float): Global scaling factor for RY rotations. Default is 1.0.
        G_beta (float): Global scaling factor for RZ rotations. Default is 1.0.
        error_threshold (float): Threshold to clamp rotation angles. Default is π/4.
    """

    def __init__(self, n_qubits: int, layers: int = 6, G_gamma: float = 1.0, G_alpha: float = 1.0, G_beta: float = 1.0, error_threshold: float = np.pi/4) -> None:
        """Initialize the Eigenvalue-Weighted Cyclic Map with Star Hybrid Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers. Defaults to 6.
            G_gamma (float, optional): Scaling factor for RX rotations. Defaults to 1.0.
            G_alpha (float, optional): Scaling factor for RY rotations. Defaults to 1.0.
            G_beta (float, optional): Scaling factor for RZ rotations. Defaults to 1.0.
            error_threshold (float, optional): Error mitigation threshold to clamp rotation angles. Defaults to π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.G_gamma: float = G_gamma
        self.G_alpha: float = G_alpha
        self.G_beta: float = G_beta
        self.error_threshold: float = error_threshold

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Eigenvalue-Weighted Cyclic Map with Star Hybrid Entanglement.
        
        The 80-dimensional input vector x is embedded by applying, for each layer l (1-indexed), a set of three single-qubit
        rotations on each qubit. The indices for the data features are determined by a cyclic function using fixed offsets:
            d₁ = 3, d₂ = 9, d₃ = 15.
        For even layers, the rotations are performed in the order RX → RY → RZ with a phase shift of φₑ = π/36.
        For odd layers, the rotations are executed in the order RZ → RY → RX with a phase shift of φₒ = π/32.
        Each rotation angle is given by [scaling factor × x[index] + phase] and is clamped using the error mitigation threshold.
        
        After the rotations, an entanglement block is applied:
          - Even layers use a triple-cycle entanglement pattern cycling among ring, lattice, and staircase patterns.
          - Odd layers use a star entanglement pattern (central qubit entangled with all others).
        
        Args:
            x (np.ndarray): Input data array of shape (80,).
        """
        # Fixed offsets for the cyclic mapping based on eigenvalue weighting
        d1: int = 3
        d2: int = 9
        d3: int = 15

        # Loop over each layer (1-indexed)
        for layer in range(self.layers):
            layer_num: int = layer + 1
            
            # Set phase shift based on layer parity
            if (layer_num % 2) == 0:
                phase: float = np.pi / 36  # Even layers
            else:
                phase: float = np.pi / 32  # Odd layers
            
            # Apply single-qubit rotations for each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed label for cyclic mapping
                j: int = qubit + 1
                
                if (layer_num % 2) == 0:
                    # Even layer: rotation order RX -> RY -> RZ
                    idx_rx: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rz: int = ((j + 2 * layer_num + d3) % 80)

                    angle_rx: float = np.clip(self.G_gamma * x[idx_rx] + phase, -self.error_threshold, self.error_threshold)
                    angle_ry: float = np.clip(self.G_alpha * x[idx_ry] + phase, -self.error_threshold, self.error_threshold)
                    angle_rz: float = np.clip(self.G_beta * x[idx_rz] + phase, -self.error_threshold, self.error_threshold)

                    qml.RX(phi=angle_rx, wires=[qubit])
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RZ(phi=angle_rz, wires=[qubit])
                else:
                    # Odd layer: rotation order RZ -> RY -> RX
                    idx_rz: int = ((j + 2 * layer_num + d1) % 80)
                    idx_ry: int = ((j + 2 * layer_num + d2) % 80)
                    idx_rx: int = ((j + 2 * layer_num + d3) % 80)

                    angle_rz: float = np.clip(self.G_beta * x[idx_rz] + phase, -self.error_threshold, self.error_threshold)
                    angle_ry: float = np.clip(self.G_alpha * x[idx_ry] + phase, -self.error_threshold, self.error_threshold)
                    angle_rx: float = np.clip(self.G_gamma * x[idx_rx] + phase, -self.error_threshold, self.error_threshold)

                    qml.RZ(phi=angle_rz, wires=[qubit])
                    qml.RY(phi=angle_ry, wires=[qubit])
                    qml.RX(phi=angle_rx, wires=[qubit])
            
            # Apply the entanglement block after single-qubit rotations
            if (layer_num % 2) == 0:
                # Even layers: triple-cycle entanglement pattern (ring, lattice, staircase)
                # Determine the cycle pattern using: (layer_num // 2 - 1) mod 3
                pattern: int = ((layer_num // 2 - 1) % 3)
                if pattern == 0:
                    # Ring entanglement: connect each qubit with its neighbor (wrap-around)
                    for i in range(self.n_qubits):
                        next_i: int = (i + 1) % self.n_qubits
                        qml.CNOT(wires=[i, next_i])
                elif pattern == 1:
                    # Lattice entanglement: if possible, arrange qubits in 2 rows
                    if (self.n_qubits % 2 == 0) and (self.n_qubits >= 4):
                        n_cols: int = self.n_qubits // 2
                        # Horizontal connections
                        for row in range(2):
                            for col in range(n_cols - 1):
                                qubit_idx: int = row * n_cols + col
                                qml.CNOT(wires=[qubit_idx, qubit_idx + 1])
                        # Vertical connections
                        for col in range(n_cols):
                            qml.CNOT(wires=[col, col + n_cols])
                    else:
                        # Fallback to ring entanglement if lattice formation isn't possible
                        for i in range(self.n_qubits):
                            next_i: int = (i + 1) % self.n_qubits
                            qml.CNOT(wires=[i, next_i])
                elif pattern == 2:
                    # Staircase entanglement: linear chain without wrap-around
                    for i in range(self.n_qubits - 1):
                        qml.CNOT(wires=[i, i + 1])
            else:
                # Odd layers: star entanglement pattern - central qubit (0) entangles with all others
                for i in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, i])
        
        return
