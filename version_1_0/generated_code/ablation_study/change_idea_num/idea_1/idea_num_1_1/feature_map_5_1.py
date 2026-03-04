import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OverlappingAlternatingRotationMixedEntanglementFeatureMap(BaseFeatureMap):
    """Overlapping Alternating Rotation Mixed Entanglement Feature Map.

    This feature map divides the 80 input features into 5 blocks with controlled overlaps.
    The blocks are defined as follows:

      Block 1 (features x₁ to x₂₀):
        - For each qubit j (j = 1,...,10), apply an Rz rotation with angle 2π·S·x_j,
          followed by an Ry rotation with angle 2π·S·x_{10+j}.
        - Followed by a star entanglement layer (E_star), where a ControlledPhaseShift gate
          with modulated phase (π·β) is applied between the central qubit and every other qubit.

      Block 2 (features x₁₆ to x₃₅):
        - For each qubit j, apply an Ry rotation with angle 2π·S·x_{15+j} followed by an Rz rotation
          with angle 2π·S·x_{15+10+j}.
        - Followed by a ring entanglement layer (E_ring) implemented via sequential CNOTs forming a closed loop.

      Block 3 (features x₃₁ to x₅₀):
        - For each qubit j, apply an Rz rotation with angle 2π·S·x_{30+j} followed by an Ry rotation
          with angle 2π·S·x_{30+10+j}.
        - Followed by the star entanglement layer (E_star).

      Block 4 (features x₄₆ to x₆₅):
        - For each qubit j, apply an Ry rotation with angle 2π·S·x_{45+j} followed by an Rz rotation
          with angle 2π·S·x_{45+10+j}.
        - Followed by the ring entanglement layer (E_ring).

      Block 5 (features x₆₁ to x₈₀):
        - For each qubit j, apply an Rz rotation with angle 2π·S·x_{60+j} followed by an Ry rotation
          with angle 2π·S·x_{60+10+j}.
        - Followed by the star entanglement layer (E_star).

    Here, S is a fixed (non-trainable) static scaling factor and β is a modulation parameter applied
    to the entanglement gates in the star configuration to control the entanglement strength.
    The overall circuit is constructed by the sequential application of these five blocks:
      U(x) = U₅(x) U₄(x) U₃(x) U₂(x) U₁(x).
    """

    def __init__(self, n_qubits: int = 10, n_blocks: int = 5, static_scaling: float = 1.0, beta: float = 1.0) -> None:
        """Initialize the Overlapping Alternating Rotation Mixed Entanglement Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits to be used. Default is 10.
            n_blocks (int, optional): Number of blocks. Fixed to 5 for this feature map. Default is 5.
            static_scaling (float, optional): Fixed scaling factor S applied to the input features. Default is 1.0.
            beta (float, optional): Modulation parameter for star entanglement strength. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = n_blocks
        self.static_scaling: float = static_scaling
        self.beta: float = beta

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Overlapping Alternating Rotation Mixed Entanglement Feature Map.

        The 80-dimensional input vector x is segmented into 5 overlapping blocks according to the design:
          - Block 1: Uses features x[0:20] with rotation order Rz-Ry, followed by star entanglement.
          - Block 2: Uses features x[15:35] with rotation order Ry-Rz, followed by ring entanglement.
          - Block 3: Uses features x[30:50] with rotation order Rz-Ry, followed by star entanglement.
          - Block 4: Uses features x[45:65] with rotation order Ry-Rz, followed by ring entanglement.
          - Block 5: Uses features x[60:80] with rotation order Rz-Ry, followed by star entanglement.

        For rotations, each qubit j (0-indexed) in a block uses two features:
          - If the rotation order is Rz-Ry, then for qubit j: 
              angle1 = 2π·S·x[base + j] for Rz and angle2 = 2π·S·x[base + 10 + j] for Ry.
          - If the order is Ry-Rz, the order of operations is reversed.

        Entanglement patterns:
          - Star Entanglement (E_star): For blocks 1,3,5, apply a ControlledPhaseShift gate with phase π·β
            between qubit 0 and every other qubit.
          - Ring Entanglement (E_ring): For blocks 2 and 4, apply a cycle of CNOT gates connecting adjacent qubits
            and closing the loop from the last to the first qubit.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        # Loop over each block
        # Base index for each block is computed as: base = block_index * 15
        # This creates overlaps between consecutive blocks as per design.
        for block in range(self.n_blocks):
            base = block * 15
            # Determine rotation order based on block index:
            # Blocks 0, 2, 4: Rz then Ry
            # Blocks 1, 3: Ry then Rz
            for qubit in range(self.n_qubits):
                if block % 2 == 0:
                    # Rz-Ry order
                    angle1 = 2 * np.pi * self.static_scaling * x[base + qubit]
                    angle2 = 2 * np.pi * self.static_scaling * x[base + 10 + qubit]
                    qml.RZ(phi=angle1, wires=[qubit])
                    qml.RY(phi=angle2, wires=[qubit])
                else:
                    # Ry-Rz order
                    angle1 = 2 * np.pi * self.static_scaling * x[base + qubit]
                    angle2 = 2 * np.pi * self.static_scaling * x[base + 10 + qubit]
                    qml.RY(phi=angle1, wires=[qubit])
                    qml.RZ(phi=angle2, wires=[qubit])
            
            # Apply entanglement layer based on block type
            if block % 2 == 0:
                # Star entanglement (E_star): Apply ControlledPhaseShift with phase modulated by beta
                for target in range(1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=np.pi * self.beta, wires=[0, target])
            else:
                # Ring entanglement (E_ring): Apply sequential CNOTs forming a closed loop
                for qubit in range(self.n_qubits - 1):
                    qml.CNOT(wires=[qubit, qubit + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
