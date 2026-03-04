import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleCyclicEnhancedReuploadingMapWithGlobalScaling(BaseFeatureMap):
    """Triple-Cyclic Enhanced Re-uploading Map with Global Scaling.

    This feature map encodes an 80-dimensional PCA-reduced feature vector onto a quantum circuit with a fixed number of qubits (e.g., 10 qubits).
    The full feature vector is deterministically partitioned into three segments assigned to RX, RY, and RZ gates respectively according to the mapping functions:
      - For the first rotation: f(l, j, 1) = ((j + 2l) mod 80) + 1
      - For the second rotation: f(l, j, 2) = ((j + 2l + 20) mod 80) + 1
      - For the third rotation: f(l, j, 3) = ((j + 2l + 40) mod 80) + 1
    where l (layer) and j (qubit index) are 1-indexed. A global scaling factor G normalizes all rotation angles.

    In even-numbered layers (l even) the rotation order is RX → RY → RZ (using angles G·γ, G·α, G·β respectively), while in odd-numbered layers the order is RZ → RY → RX.

    After the rotation stage in each layer, an entanglement block is applied based on the layer index modulo 3:
      - If (l mod 3) == 0: Ring entanglement (each qubit is entangled with its next neighbor, with the last qubit connected to the first).
      - If (l mod 3) == 1: Staircase entanglement (linear chain connectivity among adjacent qubits).
      - If (l mod 3) == 2: Partial complete graph entanglement (each qubit is entangled with qubits at offsets 2 and 3).

    The deterministic partitioning and re-uploading of features ensure robust encoding of both local and global correlations.

    Args:
        n_qubits (int): Number of qubits. (Expected to be 10 for execution.)
        layers (int): Number of re-uploading layers. Default is 8.
        alpha (float): Scaling factor for the RY rotation. Default is 1.0.
        beta (float): Scaling factor for the RZ rotation. Default is 1.0.
        gamma (float): Scaling factor for the RX rotation. Default is 1.0.
        G (float): Global scaling factor applied to all rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, G: float = 1.0) -> None:
        """Initialize the Triple-Cyclic Enhanced Re-uploading Map with Global Scaling.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers. Defaults to 8.
            alpha (float, optional): Scaling factor for RY. Defaults to 1.0.
            beta (float, optional): Scaling factor for RZ. Defaults to 1.0.
            gamma (float, optional): Scaling factor for RX. Defaults to 1.0.
            G (float, optional): Global scaling factor for all rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.G: float = G

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Triple-Cyclic Enhanced Re-uploading Map with Global Scaling.

        For each layer l (treated as 1-indexed) and for each qubit j (also 1-indexed internally), the feature vector x (with shape (80,))
        is partitioned into three segments using the deterministic mapping functions:
          - First rotation feature index: ((j + 2*l) mod 80) (0-indexed equivalent).
          - Second rotation feature index: ((j + 2*l + 20) mod 80).
          - Third rotation feature index: ((j + 2*l + 40) mod 80).
        In even layers (l even), the rotations are applied in the order RX, RY, then RZ, with angles scaled by G·γ, G·α, and G·β respectively.
        In odd layers (l odd), the order is reversed to RZ, RY, then RX.

        Following the rotation stage in each layer, an entanglement block is introduced that cycles based on (l mod 3):
          - (l mod 3) == 0: Ring entanglement connecting each qubit to its neighbor (with wrap-around).
          - (l mod 3) == 1: Staircase entanglement connecting adjacent qubits in a linear chain.
          - (l mod 3) == 2: Partial complete graph entanglement connecting each qubit with the qubits at offsets 2 and 3.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Expected to be pre-normalized.
        """
        
        for layer in range(self.layers):
            # Convert to 1-indexed layer number
            layer_num: int = layer + 1
            
            for qubit in range(self.n_qubits):
                # Convert to 1-indexed qubit number
                qubit_num: int = qubit + 1
                
                # Determine feature indices for each rotation gate
                idx1: int = ((qubit_num + 2 * layer_num) % 80)      # For the first rotation
                idx2: int = ((qubit_num + 2 * layer_num + 20) % 80)   # For the second rotation
                idx3: int = ((qubit_num + 2 * layer_num + 40) % 80)   # For the third rotation
                
                # Apply rotations based on the parity of the layer
                if (layer_num % 2) == 0:
                    # Even layers: RX -> RY -> RZ
                    qml.RX(phi=self.G * self.gamma * x[idx1], wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx2], wires=[qubit])
                    qml.RZ(phi=self.G * self.beta   * x[idx3], wires=[qubit])
                else:
                    # Odd layers: RZ -> RY -> RX
                    qml.RZ(phi=self.G * self.beta   * x[idx1], wires=[qubit])
                    qml.RY(phi=self.G * self.alpha  * x[idx2], wires=[qubit])
                    qml.RX(phi=self.G * self.gamma * x[idx3], wires=[qubit])
            
            # Apply entanglement block based on layer number modulo 3
            mod_val: int = layer_num % 3
            
            if mod_val == 0:
                # Ring entanglement: each qubit entangled with its immediate neighbor; last qubit wraps to the first
                for qubit in range(self.n_qubits):
                    target: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, target])
            elif mod_val == 1:
                # Staircase entanglement: linear chain among adjacent qubits
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            elif mod_val == 2:
                # Partial complete graph entanglement: each qubit entangled with qubits at offsets 2 and 3
                for qubit in range(self.n_qubits):
                    target1: int = (qubit + 2) % self.n_qubits
                    target2: int = (qubit + 3) % self.n_qubits
                    qml.CNOT(wires=[qubit, target1])
                    qml.CNOT(wires=[qubit, target2])
