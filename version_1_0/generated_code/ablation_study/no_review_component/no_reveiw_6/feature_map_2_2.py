import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed can be added below this line


class SeedFeatureMap(BaseFeatureMap):
    """Multi-Permutation Interleaved Fourier Map feature map.

    This feature map implements a multi-permutation interleaved Fourier encoding strategy.
    The 80-dimensional input is split into 8 groups of 10 features. In each group, a first fixed
    permutation (Permutation A) is applied to redistribute features, and then each permuted feature
    is encoded onto a qubit via RX and RZ rotations with rotation angles set to π times the feature value.
    A controlled-phase (CPHASE) entangling layer in a circular (neighboring) topology is then applied.
    Next, a second fixed permutation (Permutation B) is applied to the same block and the features are
    re-embedded using the same RX and RZ rotations. Finally, a star entanglement is performed by connecting
    a designated central qubit to all other qubits using additional CPHASE gates.

    The overall operation for each block l is given by:
      U_star^(l) [⊗_{j=1}^{10} R_X(π * x_{σ^B_l(j)}) R_Z(π * x_{σ^B_l(j)})]
      · U_CP^(l) [⊗_{j=1}^{10} R_X(π * x_{σ^A_l(j)}) R_Z(π * x_{σ^A_l(j)})]
    where U_CP^(l) is a circular CPHASE entanglement and U_star^(l) is a star entanglement (central qubit to all others).

    Note: This design assumes the input dimension is a multiple of the number of qubits. For the given use case,
    the circuit is executed on a 10-qubit simulator with an input of size 80.
    """

    def __init__(self, n_qubits: int, cphase_angle: float = np.pi/4, 
                 permutation_A: list = None, permutation_B: list = None) -> None:
        """Initialize the Multi-Permutation Interleaved Fourier Map feature map.

        Args:
            n_qubits (int): Number of qubits. For the 80-dimensional input, this should divide 80 (e.g., 10).
            cphase_angle (float): The phase angle for the controlled-phase (CPHASE) gates. Default is π/4.
            permutation_A (list): A fixed permutation for the first embedding. If None and n_qubits==10,
                                  a default permutation is used.
            permutation_B (list): A fixed permutation for the second embedding. If None and n_qubits==10,
                                  a default permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cphase_angle: float = cphase_angle

        # Define default fixed permutations for 10 qubits if not provided
        if permutation_A is None:
            # Example fixed permutation: cyclic reordering
            self.permutation_A = [1, 3, 5, 7, 9, 0, 2, 4, 6, 8] if n_qubits == 10 else list(range(n_qubits))
        else:
            self.permutation_A = permutation_A

        if permutation_B is None:
            # Example fixed permutation: reverse cyclic reordering
            self.permutation_B = [8, 6, 4, 2, 0, 9, 7, 5, 3, 1] if n_qubits == 10 else list(range(n_qubits))
        else:
            self.permutation_B = permutation_B

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Multi-Permutation Interleaved Fourier Map feature map.

        The input x (of shape (80,)) is divided into blocks of size n_qubits. For each block:
          1. Permutation A is applied to reorder features followed by embedding with RX and RZ rotations.
          2. A circular entangling layer is applied using controlled-phase (CPHASE) gates between each qubit and its neighbor.
          3. Permutation B is applied and the features are re-uploaded using the same RX and RZ rotations.
          4. A star entanglement is performed by connecting a central qubit (qubit 0) to all other qubits using CPHASE gates.

        Args:
            x (np.ndarray): Input data sample with shape (80,); each element is normalized to [0, 1].
        """
        # Ensure the input length is a multiple of the number of qubits
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of the number of qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        # Process each block independently
        for block in range(n_blocks):
            # Extract features for the current block
            block_features: np.ndarray = x[block * self.n_qubits : (block + 1) * self.n_qubits]

            # --- First Embedding using Permutation A ---
            # Apply fixed Permutation A to the block features
            permuted_A = [block_features[idx] for idx in self.permutation_A]
            
            # Embed the permuted features into the quantum circuit using RX and RZ rotations
            for qubit in range(self.n_qubits):
                angle: float = np.pi * float(permuted_A[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

            # --- Local Circular Entanglement (Controlled-Phase) ---
            # Connect each qubit with its nearest neighbor in a circular fashion
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[qubit, next_qubit])

            # --- Second Embedding using Permutation B ---
            # Apply fixed Permutation B to the same block features
            permuted_B = [block_features[idx] for idx in self.permutation_B]
            
            # Re-upload the permuted features with the same RX and RZ rotations
            for qubit in range(self.n_qubits):
                angle: float = np.pi * float(permuted_B[qubit])
                qml.RX(phi=angle, wires=[qubit])
                qml.RZ(phi=angle, wires=[qubit])

            # --- Global Star Entanglement (Controlled-Phase) ---
            # Connect a central qubit (here qubit 0) with all other qubits
            for target in range(1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, target])
