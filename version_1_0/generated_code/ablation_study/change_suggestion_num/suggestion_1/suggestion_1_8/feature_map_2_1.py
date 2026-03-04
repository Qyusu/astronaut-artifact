import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added here if needed


class SeedFeatureMap(BaseFeatureMap):
    """Block-All-to-All Entangled Rotation Feature Map.

    The 80-dimensional input is divided into 10 blocks of 8 features so that each qubit encodes one block.
    For each qubit, a sequence of 8 rotations is applied with angles computed as θ = π · x, where the rotation
    axis alternates: RZ for odd-indexed features and RY for even-indexed features (1-indexed).
    After the single-qubit rotations, a full entanglement layer is applied using pairwise CNOT gates
    arranged into parallel layers to reduce the circuit depth.
    
    The overall unitary is given by U(x) = U_ent ( ⊗_{q=1}^{10} U_q(x) ) where U_q(x) = ∏_{k=1}^{8} R_{v(k)}(π·x_{8(q-1)+k}),
    and the entanglement unitary U_ent applies CNOT(q, p) for every q < p (reordered into parallel layers).
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Seed feature map class.

        Args:
            n_qubits (int): number of qubits (for the 10-qubit simulation, n_qubits should be 10).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the Block-All-to-All Entangled Rotation quantum circuit.

        The input 80-dimensional vector is segmented into 10 blocks of 8 features. For each qubit q (q = 0,...,9),
        a sequence of 8 rotation gates is applied. The rotation angles are θ = π*x, with the axis chosen as:
          - RZ for odd-indexed features (k=1,3,5,7)
          - RY for even-indexed features (k=2,4,6,8)
        After applying these rotations, the circuit applies an entanglement layer with full connectivity via CNOT gates.
        The CNOT gates are grouped into parallel layers using a round-robin scheduling algorithm which minimizes circuit depth.

        Args:
            x (np.ndarray): input data of shape (80,), each value in [0.0, 1.0].
        """
        # Apply single-qubit rotations based on the 80 features split into 10 blocks
        for qubit in range(self.n_qubits):
            block_start = qubit * 8
            for j in range(8):
                angle = np.pi * x[block_start + j]
                # For k=1,3,5,... (j+1 odd) use RZ, for k=2,4,6,... (j+1 even) use RY
                if (j + 1) % 2 == 1:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RY(phi=angle, wires=[qubit])
        
        # Apply full entanglement using all-to-all CNOT layers arranged in parallel
        # For an even number of qubits, we can decompose the complete graph into (n_qubits - 1) layers
        players = list(range(self.n_qubits))
        for _ in range(self.n_qubits - 1):
            pairs = []
            # Form disjoint pairs: pair the i-th and the (n_qubits-1-i)-th element
            for i in range(self.n_qubits // 2):
                control = players[i]
                target = players[-(i + 1)]
                # Ensure lower index is control
                if control > target:
                    control, target = target, control
                pairs.append((control, target))
            
            # Apply the CNOT gates for the current layer
            for control, target in pairs:
                qml.CNOT(wires=[control, target])
            
            # Rotate the players list for the next round using the round-robin method
            players = [players[0]] + [players[-1]] + players[1:-1]
        
        # End of feature map circuit
        return
