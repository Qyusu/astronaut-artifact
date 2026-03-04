import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformTripleStageLadderFeatureMap(BaseFeatureMap):
    """
    Uniform Triple Stage Ladder Feature Map.
    
    This feature map divides an 80-dimensional normalized input among n_qubits qubits (typically 10),
    assigning each qubit 8 features, which are re-uploaded in three stages:
      - Stage 1: 3 features per qubit with rotations in the order RX, RY, RZ.
      - Stage 2: 3 features per qubit with rotations in the order RY, RZ, RX.
      - Stage 3: 2 features per qubit with rotations in the order RX, RY. Optionally, a fixed RZ rotation with angle 0
        can be applied to improve phase consistency.
    
    After each stage, a ladder-type entangler is applied. This entangler is implemented as a sequential chain of
    CNOT gates connecting adjacent qubits. 
    
    The overall unitary applied is:

      U(x) = U_E^(3) [⊗_{q=1}^{n_qubits} U_{R3}^{(q)}(x)]
             U_E^(2) [⊗_{q=1}^{n_qubits} U_{R2}^{(q)}(x)]
             U_E^(1) [⊗_{q=1}^{n_qubits} U_{R1}^{(q)}(x)]

    where the rotation unitaries for qubit q are defined as:

      U_{R1}^{(q)}(x) = RX(2π * x[q])
                         · RY(2π * x[q + n_qubits])
                         · RZ(2π * x[q + 2*n_qubits])

      U_{R2}^{(q)}(x) = RY(2π * x[q + 30])
                         · RZ(2π * x[q + 40])
                         · RX(2π * x[q + 50])

      U_{R3}^{(q)}(x) = RX(2π * x[q + 60])
                         · RY(2π * x[q + 70])
                         [· RZ(0) if the fixed RZ is enabled]

    and each entangler is given by a ladder of CNOT gates:
      U_E^(k) = ∏_{q=0}^{n_qubits-2} CNOT(q, q+1), for k = 1,2,3.

    Args:
        n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
        use_fixed_rz_stage3 (bool, optional): If True, apply an additional fixed RZ rotation with angle 0 in Stage 3. Default is False.
    """

    def __init__(self, n_qubits: int, use_fixed_rz_stage3: bool = False) -> None:
        """Initialize the Uniform Triple Stage Ladder Feature Map.

        Args:
            n_qubits (int): Number of qubits.
            use_fixed_rz_stage3 (bool, optional): Flag to apply an extra fixed RZ rotation (angle 0) in Stage 3.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.use_fixed_rz_stage3: bool = use_fixed_rz_stage3

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Uniform Triple Stage Ladder Feature Map.
        
        The input x must be an 80-dimensional numpy array, where the features are arranged as:
          Stage 1:
            - Features for RX: indices 0 to n_qubits-1
            - Features for RY: indices n_qubits to 2*n_qubits-1
            - Features for RZ: indices 2*n_qubits to 3*n_qubits-1
          Stage 2:
            - Features for RY: indices 30 to 30+n_qubits-1
            - Features for RZ: indices 40 to 40+n_qubits-1
            - Features for RX: indices 50 to 50+n_qubits-1
          Stage 3:
            - Features for RX: indices 60 to 60+n_qubits-1
            - Features for RY: indices 70 to 70+n_qubits-1
            [Optionally, a fixed RZ rotation with angle 0 can be applied after these rotations]
        
        Raises:
            ValueError: If the input array does not have the expected number of features.
        """
        expected_features: int = self.n_qubits * 8  # 8 features per qubit
        if len(x) != expected_features:
            raise ValueError(f"Input dimension mismatch: expected {expected_features} features, got {len(x)} features.")

        # --------------------- Stage 1 ---------------------
        # Rotation sequence: RX, RY, RZ
        for qubit in range(self.n_qubits):
            angle_rx = 2 * np.pi * x[qubit]  
            angle_ry = 2 * np.pi * x[qubit + self.n_qubits]  
            angle_rz = 2 * np.pi * x[qubit + 2 * self.n_qubits]
            qml.RX(phi=angle_rx, wires=[qubit])
            qml.RY(phi=angle_ry, wires=[qubit])
            qml.RZ(phi=angle_rz, wires=[qubit])

        # Ladder entangler after Stage 1: sequential CNOT chain
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # --------------------- Stage 2 ---------------------
        # Rotation sequence: RY, RZ, RX
        for qubit in range(self.n_qubits):
            angle_ry = 2 * np.pi * x[qubit + 30]
            angle_rz = 2 * np.pi * x[qubit + 40]
            angle_rx = 2 * np.pi * x[qubit + 50]
            qml.RY(phi=angle_ry, wires=[qubit])
            qml.RZ(phi=angle_rz, wires=[qubit])
            qml.RX(phi=angle_rx, wires=[qubit])

        # Ladder entangler after Stage 2: sequential CNOT chain
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])

        # --------------------- Stage 3 ---------------------
        # Rotation sequence: RX, RY
        for qubit in range(self.n_qubits):
            angle_rx = 2 * np.pi * x[qubit + 60]
            angle_ry = 2 * np.pi * x[qubit + 70]
            qml.RX(phi=angle_rx, wires=[qubit])
            qml.RY(phi=angle_ry, wires=[qubit])
            # Optionally add a fixed RZ rotation with angle 0 for phase consistency
            if self.use_fixed_rz_stage3:
                qml.RZ(phi=0.0, wires=[qubit])

        # Ladder entangler after Stage 3: sequential CNOT chain
        for qubit in range(self.n_qubits - 1):
            qml.CNOT(wires=[qubit, qubit + 1])
