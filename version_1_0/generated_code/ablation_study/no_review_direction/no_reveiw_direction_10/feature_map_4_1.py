import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OffsetAlignedHybridEntanglementMapWithGlobalScaling(BaseFeatureMap):
    """Offset-Aligned Hybrid Entanglement Map with Global Scaling.

    This feature map encodes an 80-dimensional pre-normalized input onto a quantum circuit with 10 qubits.
    The encoding uses a refined deterministic cyclic mapping function defined as:
        f(l, j, k) = ((j + l * offset_k) mod 80) + 1
    where the fixed offsets are chosen as:
        offset₁ = 7, offset₂ = 13, and offset₃ = 19.
    These offsets are coprime with 80, ensuring an even redistribution of the PCA features across the rotation slots.

    In each layer, every qubit undergoes three rotations. The rotation order depends on the parity of the layer (using 1-indexed layer numbers):
      - For even-numbered layers (l even): the rotations are applied in the order Rz, Rx, then Ry.
      - For odd-numbered layers (l odd):  the rotations are applied in the order Rx, Rz, then Ry.

    A global fixed scaling factor S is multiplied with the rotation angles to normalize feature contributions. The rotation angles are
    given by the corresponding PCA features scaled by S and by deterministic rotation coefficients (α for Ry, β for Rz, and γ
    for Rx). This ensures that the full encoding process is strictly linear and non-trainable.

    Following the rotation stage, a triple-cyclic entanglement block is applied based on the layer index modulo 3 (using 1-indexed layer numbers):
      - If (l mod 3) == 0: A ring entanglement is employed, where each qubit is entangled with its next neighbor (with the last qubit entangled with the first).
      - If (l mod 3) == 1: A staircase entanglement is applied, forming a linear chain among adjacent qubits.
      - If (l mod 3) == 2: A partial complete graph entanglement is used, where each qubit is entangled with the qubits at offsets 2 and 3.

    Args:
        n_qubits (int): Number of qubits (set to 10 for execution).
        layers (int): Number of re-uploading layers. Default is 8.
        alpha (float): Scaling factor for the Ry rotation. Default is 1.0.
        beta (float): Scaling factor for the Rz rotation. Default is 1.0.
        gamma (float): Scaling factor for the Rx rotation. Default is 1.0.
        S (float): Global fixed scaling factor applied to all rotation angles. Default is 1.0.
    """

    def __init__(self, n_qubits: int, layers: int = 8, alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0, S: float = 1.0) -> None:
        """Initialize the Offset-Aligned Hybrid Entanglement Map with Global Scaling.

        Args:
            n_qubits (int): Number of qubits.
            layers (int, optional): Number of re-uploading layers. Defaults to 8.
            alpha (float, optional): Scaling factor for the Ry rotation. Defaults to 1.0.
            beta (float, optional): Scaling factor for the Rz rotation. Defaults to 1.0.
            gamma (float, optional): Scaling factor for the Rx rotation. Defaults to 1.0.
            S (float, optional): Global scaling factor for all rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.S: float = S
        
        # Fixed offsets for the mapping function
        self.offset1: int = 7   # For Rx in odd layers
        self.offset2: int = 13  # For Ry in both layer orders
        self.offset3: int = 19  # For Rz in even layers and odd layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Offset-Aligned Hybrid Entanglement Map with Global Scaling.

        For each layer l (using 1-indexed layer number internally) and for each qubit j (using 1-indexed qubit number),
        three rotations are applied. The feature index for a given rotation is computed as:
            index = ((j + l * offset) mod 80)
        where offset is one of the fixed offsets (7, 13, or 19), chosen according to the rotation and layer order.

        The rotation order is defined as follows:
          - Even-numbered layers (l even):
                Rz with angle = S * β * x[index with offset = offset3]
                Rx with angle = S * γ * x[index with offset = offset1]
                Ry with angle = S * α * x[index with offset = offset2]
          - Odd-numbered layers (l odd):
                Rx with angle = S * γ * x[index with offset = offset1]
                Rz with angle = S * β * x[index with offset = offset3]
                Ry with angle = S * α * x[index with offset = offset2]

        After the rotation stage of each layer, an entanglement block is applied depending on the layer number modulo 3:
          - If (l mod 3) == 0: Ring entanglement (each qubit entangled with its next neighbor, last wraps to first).
          - If (l mod 3) == 1: Staircase entanglement (linear chain among adjacent qubits).
          - If (l mod 3) == 2: Partial complete graph entanglement (each qubit entangled with qubits at offsets 2 and 3).

        Args:
            x (np.ndarray): Input feature vector of shape (80,). Expected to be pre-normalized and scaled appropriately (e.g., to [0, 2π]).
        """
        
        # Loop over each re-uploading layer
        for layer in range(self.layers):
            # Define the 1-indexed layer number
            layer_num: int = layer + 1
            
            # Loop over each qubit
            for qubit in range(self.n_qubits):
                # Use 1-indexed qubit number for the mapping
                qubit_num: int = qubit + 1
                
                # Compute feature indices for the rotations
                idx_rx: int = ((qubit_num + layer_num * self.offset1) % 80)  # for Rx
                idx_ry: int = ((qubit_num + layer_num * self.offset2) % 80)  # for Ry
                idx_rz: int = ((qubit_num + layer_num * self.offset3) % 80)  # for Rz

                # Apply rotations based on layer parity
                if (layer_num % 2) == 0:  # Even layer: order Rz, Rx, then Ry
                    qml.RZ(phi=self.S * self.beta * x[idx_rz], wires=[qubit])
                    qml.RX(phi=self.S * self.gamma * x[idx_rx], wires=[qubit])
                    qml.RY(phi=self.S * self.alpha * x[idx_ry], wires=[qubit])
                else:  # Odd layer: order Rx, Rz, then Ry
                    qml.RX(phi=self.S * self.gamma * x[idx_rx], wires=[qubit])
                    qml.RZ(phi=self.S * self.beta * x[idx_rz], wires=[qubit])
                    qml.RY(phi=self.S * self.alpha * x[idx_ry], wires=[qubit])
            
            # Determine and apply the entanglement block based on layer number modulo 3
            mod_val: int = layer_num % 3
            
            if mod_val == 0:
                # Ring entanglement: each qubit entangles with its immediate neighbor; last qubit wraps to the first
                for qubit in range(self.n_qubits):
                    target: int = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, target])
            elif mod_val == 1:
                # Staircase entanglement: entangle adjacent qubits in a linear chain
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
            elif mod_val == 2:
                # Partial complete graph entanglement: each qubit entangles with qubits at offsets 2 and 3
                for qubit in range(self.n_qubits):
                    target1: int = (qubit + 2) % self.n_qubits
                    target2: int = (qubit + 3) % self.n_qubits
                    qml.CNOT(wires=[qubit, target1])
                    qml.CNOT(wires=[qubit, target2])
