import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdjustedDeterministicRedundantOverlapMapWithStarEntanglement(BaseFeatureMap):
    """Adjusted Deterministic Redundant Overlap Map with Star Entanglement.

    This feature map deterministically partitions an 80-dimensional PCA-reduced feature vector using a cyclic mapping function:
    f(l, j, k) = ((j + 2*l + c_k) mod 80) + 1, where c1 = 5, c2 = 15, and c3 = 25. This controlled redundant overlap
    ensures that highly correlated features are encoded into multiple rotation slots without compression, preserving the
    full feature utilization.

    For each layer l (1-indexed) and each qubit j (1-indexed), three sequential rotations are applied with angles scaled
    by a global factor S and individual rotation scaling parameters:
        - gamma for RX
        - alpha for RY
        - beta for RZ
    In even layers (l even), the rotations are applied as RX → RY → RZ, while in odd layers (l odd) they are applied as
    RZ → RY → RX, introducing controlled phase differences.

    After the rotations, an entanglement block is applied based on (l mod 3):
        - If l mod 3 == 0: Star entanglement (one qubit, here qubit 0, acts as a hub linking to every other qubit)
        - If l mod 3 == 1: Ring entanglement (each qubit is entangled with its neighbor, with the last connected to the first)
        - If l mod 3 == 2: Staircase entanglement (linear chain connectivity between adjacent qubits)

    Args:
        n_qubits (int): Number of qubits (expected to be 10 for execution).
        layers (int): Number of re-uploading layers. Default is 8.
        alpha (float): Scaling factor for the RY rotation. Default is 1.0.
        beta (float): Scaling factor for the RZ rotation. Default is 1.0.
        gamma (float): Scaling factor for the RX rotation. Default is 1.0.
        S (float): Global scaling factor applied to all rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, S: float = 1.0) -> None:
        """Initialize the Adjusted Deterministic Redundant Overlap Map with Star Entanglement.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of layers. Defaults to 8.
            alpha (float, optional): Scaling factor for the RY rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the RZ rotation. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the RX rotation. Defaults to 1.0.
            S (float, optional): Global scaling factor for all rotations. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.S: float = S

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adjusted Deterministic Redundant Overlap Map with Star Entanglement.
        
        For each layer l (1-indexed) and each qubit j (1-indexed), three rotations are applied with angles taken from the
        input feature vector according to the mapping:
            - f(l, j, 1) = ((j + 2*l + 5) mod 80) + 1
            - f(l, j, 2) = ((j + 2*l + 15) mod 80) + 1
            - f(l, j, 3) = ((j + 2*l + 25) mod 80) + 1
        The rotation angles are scaled by the global factor S and individual scaling constants:
            - RX uses S * gamma
            - RY uses S * alpha
            - RZ uses S * beta
        
        Rotation order per layer:
            - Even layers (l even): RX, then RY, then RZ
            - Odd layers (l odd): RZ, then RY, then RX
        
        Following the rotations, an entanglement block is applied based on (l mod 3):
            - If l mod 3 == 0: Star entanglement with qubit 0 as hub
            - If l mod 3 == 1: Ring entanglement (neighbor connectivity with wrap-around)
            - If l mod 3 == 2: Staircase entanglement (linear chain of adjacent qubits)
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,). Expected to be pre-normalized.
        """
        
        # Fixed offsets based on PCA-derived correlations
        c1: int = 5
        c2: int = 15
        c3: int = 25
        
        # Iterate over layers (using 0-indexing internally and converting to 1-indexed for computations)
        for layer in range(self.layers):
            layer_num: int = layer + 1  # 1-indexed layer counter
            
            # Apply rotations to each qubit
            for qubit in range(self.n_qubits):
                qubit_num: int = qubit + 1  # Convert to 1-indexed qubit number
                
                # Determine feature indices for each rotation using the cyclic mapping
                idx1: int = ((qubit_num + 2 * layer_num + c1) % 80)  # For first rotation slot
                idx2: int = ((qubit_num + 2 * layer_num + c2) % 80)  # For second rotation slot
                idx3: int = ((qubit_num + 2 * layer_num + c3) % 80)  # For third rotation slot
                
                # Apply rotations with order based on layer parity
                if (layer_num % 2) == 0:
                    # Even layers: RX -> RY -> RZ
                    qml.RX(phi=self.S * self.gamma * x[idx1], wires=[qubit])
                    qml.RY(phi=self.S * self.alpha  * x[idx2], wires=[qubit])
                    qml.RZ(phi=self.S * self.beta   * x[idx3], wires=[qubit])
                else:
                    # Odd layers: RZ -> RY -> RX
                    qml.RZ(phi=self.S * self.beta   * x[idx1], wires=[qubit])
                    qml.RY(phi=self.S * self.alpha  * x[idx2], wires=[qubit])
                    qml.RX(phi=self.S * self.gamma * x[idx3], wires=[qubit])
            
            # Apply the entanglement block for this layer
            rem: int = layer_num % 3
            
            if rem == 0:
                # Star entanglement: use qubit 0 as the hub connecting to all other qubits
                for target in range(1, self.n_qubits):
                    qml.CNOT(wires=[0, target])
            elif rem == 1:
                # Ring entanglement: each qubit is entangled with its next neighbor (with wrap-around)
                for qubit in range(self.n_qubits):
                    target: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, target])
            elif rem == 2:
                # Staircase entanglement: linear chain connectivity among adjacent qubits
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
