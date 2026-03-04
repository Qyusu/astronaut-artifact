import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualPatternCyclicReuploadingMapWithRedundantEncoding(BaseFeatureMap):
    """Dual Pattern Cyclic Re-uploading Map with Redundant Encoding feature map.

    This feature map redundantly encodes all 80 PCA-reduced features by cyclically permuting the assignment
    of features to qubits across multiple layers. In each of the 8 layers, every qubit undergoes three sequential
    rotations (RX, RY, and RZ) with rotation angles computed as linear functions of selected features and scaled by
    fixed PCA variance ratios. This overlapping structure ensures that each feature influences multiple qubits, thus
    capturing both local and global information. To create entanglement, after the rotations a ring configuration of
    CNOT gates is applied, immediately followed by a staircase configuration of CNOT gates, thereby establishing both
    local connectivity and global entanglement.

    The overall circuit architecture is given by:
        |Φ(x)⟩ = ∏ₗ₌₁⁸ [ U_stair^(l) U_ring^(l) ( ⨂₍j=1₎¹⁰ R_z(β · x_{f(l,j,3)}) R_y(α · x_{f(l,j,2)}) R_x(γ · x_{f(l,j,1)}) ) ] |0⟩^(⊗10)

    where f(l, j, k) is a cyclic mapping function for redundant and overlapping feature assignment.

    Args:
        n_qubits (int): Number of qubits to be used in the circuit.
        layers (int): Number of re-uploading layers. Default is 8.
        alpha (float): Scaling coefficient for the RY gate. Default is 1.0.
        beta (float): Scaling coefficient for the RZ gate. Default is 1.0.
        gamma (float): Scaling coefficient for the RX gate. Default is 1.0.
        gap (int): Gap parameter for cyclic feature indexing to induce redundancy. Default is 7.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, gap: int = 7) -> None:
        """Initialize the Dual Pattern Cyclic Re-uploading Map with Redundant Encoding feature map.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of re-uploading layers. Defaults to 8.
            alpha (float, optional): Scaling coefficient for the RY gate. Defaults to 1.0.
            beta (float, optional): Scaling coefficient for the RZ gate. Defaults to 1.0.
            gamma (float, optional): Scaling coefficient for the RX gate. Defaults to 1.0.
            gap (int, optional): Gap parameter for cyclic feature indexing. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.gap: int = gap

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the circuit for the Dual Pattern Cyclic Re-uploading Map with Redundant Encoding.

        The circuit applies 8 layers of data re-uploading. In each layer, the 80-dimensional input is cyclically
        mapped onto the 10 qubits such that each qubit undergoes three rotations:
            - RX with angle = gamma * x[f(l, j, 1)]
            - RY with angle = alpha  * x[f(l, j, 2)]
            - RZ with angle = beta   * x[f(l, j, 3)]
        where f(l, j, k) is a mapping function defined as:
            f(l, j, k) = (l * gap + j + (k - 1)) mod 80

        This is followed by a dual entanglement pattern per layer:
            1. A ring of CNOT gates connecting each qubit to its neighbor in a circular fashion.
            2. A staircase of CNOT gates connecting adjacent qubits linearly.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        def feature_index(layer: int, qubit: int, rot: int) -> int:
            # rot is 1 for RX, 2 for RY, and 3 for RZ
            return (layer * self.gap + qubit + (rot - 1)) % x.shape[0]
        
        # Iterate over each re-uploading layer
        for layer in range(self.layers):
            # Apply rotational encoding to each qubit
            for qubit in range(self.n_qubits):
                angle_rx: float = self.gamma * x[feature_index(layer, qubit, 1)]
                angle_ry: float = self.alpha * x[feature_index(layer, qubit, 2)]
                angle_rz: float = self.beta  * x[feature_index(layer, qubit, 3)]

                # Apply the three rotations in sequence: RX, then RY, then RZ
                qml.RX(phi=angle_rx, wires=[qubit])
                qml.RY(phi=angle_ry, wires=[qubit])
                qml.RZ(phi=angle_rz, wires=[qubit])
            
            # Apply ring entanglement pattern: each qubit is entangled with its neighbor in a circular manner
            for qubit in range(self.n_qubits):
                target: int = (qubit + 1) % self.n_qubits
                qml.CNOT(wires=[qubit, target])
            
            # Apply staircase entanglement pattern: entangle adjacent qubits in a linear chain
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
