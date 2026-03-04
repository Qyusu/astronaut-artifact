import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedOverlappingBlockFeatureMapV5(BaseFeatureMap):
    """Optimized Overlapping Block Feature Map V5.

    This feature map is designed for a 10-qubit system and encodes an 80-dimensional input vector
    into a quantum circuit through overlapping blocks. The circuit proceeds as follows:

    1. Initialization: Apply Hadamard gates on all qubits to create a uniform superposition.

    2. Local Rotation Encoding (Block Encoding): For each qubit, two sets of rotations are applied:
       a. Primary Block: Each qubit is assigned 8 consecutive features (non-overlapping) that are
          encoded with rotations. For the k-th feature in the block (k = 1,...,8):
             - If k is odd, apply Rz with angle = π * x_{feature}.
             - If k is even, apply Ry with angle = π * x_{feature}.
          The primary block for qubit q (0-indexed) uses features with indices 8*q to 8*q+7.
       b. Overlapping Block: In parallel, an overlapping block of 4 features is encoded using Rx rotations.
          For qubit q, the overlapping block uses features determined by the index:
              ((8*(q+1) + j - 1) mod 80) for j = 1,...,4.
          Each overlapping feature is encoded with an Rx rotation with angle = π * x_{feature}.

    3. Intermediate Entanglement: Apply controlled-Z (CZ) gates connecting qubit q with qubit
       (q+2) mod 10, thereby coupling distant feature segments.

    4. Ring Entanglement: Apply CNOT gates in a ring topology, where each qubit q entangles with
       its immediate neighbor (q+1 mod 10), to mix adjacent information.

    5. Star Entanglement: Designate a central qubit (qubit 0) and entangle it with all other qubits via
       CNOT gates, ensuring robust global integration of the encoded features.

    The overall quantum circuit implements the unitary transformation:
      U(x) = U_star * U_ring * U_intermediate * [⊗_{q=1}^{10} block_q] 
    where block_q encodes both the overlapping (Rx) and primary (Rz/Ry) rotations for qubit q.

    Note: Further classical pre-processing (normalization, feature ordering, adaptive noise calibration, etc.)
    is assumed to be performed prior to feeding the input vector x into this circuit.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Optimized Overlapping Block Feature Map V5.

        Args:
            n_qubits (int): Number of qubits (should be 10 in the current setup).
            scale (float, optional): Scaling factor for the rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Overlapping Block Feature Map V5.

        The circuit follows these steps:
          1. Apply Hadamard gates on all qubits to initialize a uniform superposition.
          2. For each qubit q (from 0 to n_qubits-1):
             a. Overlapping Block: For j = 1 to 4, apply an Rx rotation using the feature at index
                ((8*(q+1) + j - 1) mod 80).
             b. Primary Block: For k = 1 to 8, apply a rotation using the feature at index
                (8*q + (k-1)). Use Rz if k is odd and Ry if k is even.
          3. Intermediate Entanglement: For each qubit q, apply a CZ gate between qubit q and qubit (q+2) mod n_qubits.
          4. Ring Entanglement: For each qubit q, apply a CNOT gate between qubit q and qubit (q+1) mod n_qubits.
          5. Star Entanglement: Use qubit 0 as the central qubit and apply a CNOT gate from qubit 0 to every 
             other qubit (q = 1 to n_qubits-1).

        Args:
            x (np.ndarray): Input data vector of shape (80,), with each element pre-normalized to [0.0, 1.0].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Initialization with Hadamard gates
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Local Rotation Encoding for each qubit
        for q in range(self.n_qubits):
            # Overlapping Block: 4 features encoded with RX rotations
            for j in range(1, 5):
                # Calculate index with modulo wrapping; converting q to 1-indexed by (q+1)
                feature_index = (8 * (q + 1) + j - 1) % 80
                angle = self.scale * x[feature_index]
                qml.RX(phi=angle, wires=[q])
            
            # Primary Block: 8 consecutive features encoded with RZ (for odd) and RY (for even)
            for k in range(1, 9):
                feature_index = 8 * q + (k - 1)
                angle = self.scale * x[feature_index]
                if k % 2 == 1:  # odd-indexed feature: use RZ
                    qml.RZ(phi=angle, wires=[q])
                else:  # even-indexed feature: use RY
                    qml.RY(phi=angle, wires=[q])
        
        # Step 3: Intermediate Entanglement via CZ gates between qubit q and (q+2) mod n_qubits
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CZ(wires=[q, target])
        
        # Step 4: Ring Entanglement using CNOT gates between neighboring qubits
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        
        # Step 5: Star Entanglement with qubit 0 as the central node
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
