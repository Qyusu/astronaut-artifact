import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TripleStagePermutedLadderFeatureMap(BaseFeatureMap):
    """
    Triple Stage Permuted Ladder Feature Map.

    This feature map encodes an 80-dimensional input vector (8 features per qubit for a total of 10 qubits) in three
    stages. In Stage 1, each qubit encodes 3 features using a cyclic permutation of rotation gates chosen from {RX, RY, RZ}.
    In Stage 2, each qubit encodes another 3 features using a fixed permutation order of rotations.
    In Stage 3, each qubit encodes the final 2 features using a binary selection of rotation order depending on qubit parity.
    Fixed ladder-type entanglers (sequential CNOT chains) are applied after Stages 1 and 2, and a ring entangler
    (cyclic CNOT structure) is applied after Stage 3 to create global correlations.

    The overall unitary is given by:
        U(x) = U_E^(3) [⊗_{q=1}^{10} U_R3^(q)(x)] U_E^(2) [⊗_{q=1}^{10} U_R2^(q)(x)] U_E^(1) [⊗_{q=1}^{10} U_R1^(q)(x)]
    where for each qubit q (using 0-indexing):
        U_R1^(q)(x) = R_{P1}^{(q)}(2π * x[q])   R_{P2}^{(q)}(2π * x[q + n_qubits])   R_{P3}^{(q)}(2π * x[q + 2*n_qubits])
        U_R2^(q)(x) = R_{Q1}^{(q)}(2π * x[q + 30]) R_{Q2}^{(q)}(2π * x[q + 40])   R_{Q3}^{(q)}(2π * x[q + 50])
        U_R3^(q)(x) = R_{R1}^{(q)}(2π * x[q + 60])   R_{R2}^{(q)}(2π * x[q + 70])
    and the entanglers are defined as:
        U_E^(1) = ∏_{q=1}^{9} CNOT(q, q+1)  [ladder entangler after Stage 1]
        U_E^(2) = ∏_{q=1}^{9} CNOT(q, q+1)  [ladder entangler after Stage 2]
        U_E^(3) = ∏_{q=1}^{10} CNOT(q, (q mod 10) + 1)  [ring entangler after Stage 3]

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input (8 features per qubit), n_qubits should be 10.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Triple Stage Permuted Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit for the Triple Stage Permuted Ladder Feature Map.

        The input x is an 80-dimensional vector arranged as follows:
          Stage 1 (3 features per qubit):
            - Feature for first rotation: indices 0 to n_qubits-1
            - Feature for second rotation: indices n_qubits to 2*n_qubits-1
            - Feature for third rotation: indices 2*n_qubits to 3*n_qubits-1
          Stage 2 (3 features per qubit):
            - Feature for first rotation: indices 30 to 30+n_qubits-1
            - Feature for second rotation: indices 40 to 40+n_qubits-1
            - Feature for third rotation: indices 50 to 50+n_qubits-1
          Stage 3 (2 features per qubit):
            - Feature for first rotation: indices 60 to 60+n_qubits-1
            - Feature for second rotation: indices 70 to 70+n_qubits-1

        Rotation orders:
          Stage 1: Cyclic permutation per qubit of [RX, RY, RZ].
          Stage 2: Fixed order [RZ, RX, RY] for all qubits.
          Stage 3: For even-indexed qubits, use [RZ, RX]; for odd-indexed qubits, use [RX, RZ].

        Entanglers:
          U_E^(1): Ladder entangler (sequential CNOT chain) after Stage 1.
          U_E^(2): Ladder entangler after Stage 2.
          U_E^(3): Ring entangler (cyclic CNOT chain) after Stage 3.

        Args:
            x (np.ndarray): Input feature vector with shape (80,).
        """
        expected_features: int = self.n_qubits * 8  # 8 features per qubit
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # ---------------------- Stage 1 ----------------------
        # Define cyclic permutation orders for rotation gates for Stage 1
        stage1_orders = [
            [qml.RX, qml.RY, qml.RZ],  # for qubits where index mod 3 == 0
            [qml.RY, qml.RZ, qml.RX],  # for qubits where index mod 3 == 1
            [qml.RZ, qml.RX, qml.RY]   # for qubits where index mod 3 == 2
        ]
        for qubit in range(self.n_qubits):
            rotation_order = stage1_orders[qubit % 3]
            # Compute rotation angles for Stage 1
            theta1: float = 2 * np.pi * x[qubit]                
            theta2: float = 2 * np.pi * x[qubit + self.n_qubits]         
            theta3: float = 2 * np.pi * x[qubit + 2 * self.n_qubits]     
            
            # Apply rotations in the permuted order
            rotation_order[0](phi=theta1, wires=[qubit])
            rotation_order[1](phi=theta2, wires=[qubit])
            rotation_order[2](phi=theta3, wires=[qubit])

        # Apply first ladder entangler: sequential CNOT chain (from qubit 0 to n_qubits-2)
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # ---------------------- Stage 2 ----------------------
        # Fixed permutation order for Stage 2: [RZ, RX, RY]
        stage2_order = [qml.RZ, qml.RX, qml.RY]
        for qubit in range(self.n_qubits):
            theta1: float = 2 * np.pi * x[qubit + 30]
            theta2: float = 2 * np.pi * x[qubit + 40]
            theta3: float = 2 * np.pi * x[qubit + 50]
            
            stage2_order[0](phi=theta1, wires=[qubit])
            stage2_order[1](phi=theta2, wires=[qubit])
            stage2_order[2](phi=theta3, wires=[qubit])

        # Apply second ladder entangler: sequential CNOT chain (from qubit 0 to n_qubits-2)
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
        
        # ---------------------- Stage 3 ----------------------
        # Binary rotation order based on qubit parity:
        # For even-indexed qubits: use [RZ, RX]
        # For odd-indexed qubits: use [RX, RZ]
        for qubit in range(self.n_qubits):
            theta1: float = 2 * np.pi * x[qubit + 60]
            theta2: float = 2 * np.pi * x[qubit + 70]
            if qubit % 2 == 0:
                qml.RZ(phi=theta1, wires=[qubit])
                qml.RX(phi=theta2, wires=[qubit])
            else:
                qml.RX(phi=theta1, wires=[qubit])
                qml.RZ(phi=theta2, wires=[qubit])

        # ---------------------- Ring Entangler ----------------------
        # Apply ring entangler: cyclic CNOT chain connecting each qubit to the next (with last connecting to first)
        for qubit in range(self.n_qubits):
            target: int = (qubit + 1) % self.n_qubits
            qml.CNOT(wires=[qubit, target])
