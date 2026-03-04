import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDeterministicCyclicReuploadingMapWithLatticeEntanglement(BaseFeatureMap):
    """Optimized Deterministic Cyclic Re-uploading Map with Lattice Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced input using a deterministic cyclic re-uploading scheme.
    The cyclic mapping function is defined as:
      f(l, j, k) = ((j + 3*l + d_k) mod 80) + 1,
    where the fixed offsets are d₁ = 3, d₂ = 13, and d₃ = 23. Each qubit (for a 10-qubit system) receives three rotations per layer:

      - Even layers (l even): apply rotations in the order: RX, RY, RZ
      - Odd layers (l odd):  apply rotations in the order: RZ, RY, RX

    The rotation angles are computed as a linear function of the input features scaled by a global factor G and individual rotation scaling factors:
      - For RX, the factor is G·γ
      - For RY, the factor is G·α
      - For RZ, the factor is G·β

    After the rotations, an entanglement block is applied in a cyclic fashion based on the layer number (1-indexed):
      - If (layer mod 3 == 1): Lattice entanglement (arranging 10 qubits in a 2×5 grid with horizontal and vertical connections)
      - If (layer mod 3 == 2): Ring entanglement (each qubit entangled with its neighbor with wrap-around)
      - If (layer mod 3 == 0): Staircase entanglement (linear chain connectivity)

    A pre-calibration step (to be performed externally) can be used to fine-tune the global scaling factor G and add compensation offsets to mitigate systematic hardware errors.

    Args:
        n_qubits (int): Number of qubits (e.g., 10).
        layers (int): Number of layers in the circuit. Default is 8.
        α (float): Scaling factor for RY rotation. Default is 1.0.
        β (float): Scaling factor for RZ rotation. Default is 1.0.
        γ (float): Scaling factor for RX rotation. Default is 1.0.
        G (float): Global scaling factor for all rotations. Default is 1.0.
        offset_rx (float): Compensation offset for RX rotations. Default is 0.0.
        offset_ry (float): Compensation offset for RY rotations. Default is 0.0.
        offset_rz (float): Compensation offset for RZ rotations. Default is 0.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, G: float = 1.0, offset_rx: float = 0.0, offset_ry: float = 0.0, offset_rz: float = 0.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.G: float = G
        self.offset_rx: float = offset_rx
        self.offset_ry: float = offset_ry
        self.offset_rz: float = offset_rz

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Deterministic Cyclic Re-uploading Map with Lattice Entanglement.
        
        For each layer l (1-indexed) and each qubit j (1-indexed), three rotations are applied using cyclic mappings:
          - f(l, j, 1) = ((j + 3*l + 3) mod 80) for the first rotation gate
          - f(l, j, 2) = ((j + 3*l + 13) mod 80) for the second rotation gate
          - f(l, j, 3) = ((j + 3*l + 23) mod 80) for the third rotation gate
        The rotation angles are given by the product of the global scaling factor G, the respective rotation scaling factor,
        and the corresponding input feature, with an additional fixed compensation offset.
        
        Rotation order per layer:
          - Even layers (l even): RX → RY → RZ
          - Odd layers (l odd):  RZ → RY → RX
        
        After the rotations, an entanglement block is applied based on the layer number modulo 3:
          - If (layer mod 3 == 1): Lattice entanglement (2×5 grid connectivity)
          - If (layer mod 3 == 2): Ring entanglement (neighbor connectivity with wrap-around)
          - If (layer mod 3 == 0): Staircase entanglement (linear chain connectivity)
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Fixed offsets based on PCA correlation analysis
        d1: int = 3
        d2: int = 13
        d3: int = 23
        
        # Loop over each layer (using 0-indexed loop but computing with 1-indexed values)
        for layer in range(self.layers):
            layer_num: int = layer + 1  # 1-indexed layer counter
            
            # Apply rotations for each qubit
            for qubit in range(self.n_qubits):
                qubit_num: int = qubit + 1  # 1-indexed qubit number
                
                # Compute feature indices using the cyclic mapping function
                idx1: int = ((qubit_num + 3 * layer_num + d1) % 80)
                idx2: int = ((qubit_num + 3 * layer_num + d2) % 80)
                idx3: int = ((qubit_num + 3 * layer_num + d3) % 80)
                
                # Apply rotations with the specified order based on layer parity
                if (layer_num % 2) == 0:
                    # Even layers: RX → RY → RZ
                    qml.RX(phi=self.G * self.gamma * x[idx1] + self.offset_rx, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx2] + self.offset_ry, wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx3] + self.offset_rz, wires=[qubit])
                else:
                    # Odd layers: RZ → RY → RX
                    qml.RZ(phi=self.G * self.beta   * x[idx1] + self.offset_rz, wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx2] + self.offset_ry, wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx3] + self.offset_rx, wires=[qubit])
            
            # Determine the entanglement block based on the layer number modulo 3
            rem: int = layer_num % 3
            if rem == 1:
                # Lattice entanglement: Arrange qubits in a 2x5 grid
                # Horizontal connections for each row
                for row in range(2):
                    for col in range(4):
                        ctrl: int = row * 5 + col
                        tgt: int = row * 5 + (col + 1)
                        qml.CNOT(wires=[ctrl, tgt])
                # Vertical connections between the two rows
                for col in range(5):
                    ctrl: int = col
                    tgt: int = col + 5
                    qml.CNOT(wires=[ctrl, tgt])
            elif rem == 2:
                # Ring entanglement: Connect each qubit to its neighbor with wrap-around
                for qubit in range(self.n_qubits):
                    tgt: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, tgt])
            else:  # rem == 0
                # Staircase entanglement: Linear chain connectivity
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
