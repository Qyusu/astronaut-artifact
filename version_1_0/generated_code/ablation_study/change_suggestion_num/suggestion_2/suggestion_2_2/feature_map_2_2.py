import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Dual-Phase Patch Encoding with Nested Local and Global Entanglement feature map.

    This feature map partitions an 80-dimensional input vector into 10 patches (each of 8 features),
    with each patch uniquely assigned to a qubit. Encoding on each qubit is carried out in two phases:
    
    Phase 1 (Local Encoding):
        - The first 4 features of the patch are encoded using rotation gates in the order:
          Rx, Ry, Rz, Rx. The rotation angles are π times the corresponding feature values.
    
    An intermediate local entanglement layer is then introduced via a ring of CNOT gates connecting adjacent qubits.
    
    Phase 2 (Secondary Encoding):
        - The remaining 4 features of the patch are encoded using a different rotation sequence:
          Rz, Rx, Ry, Rz.
    
    Finally, a global entanglement layer is applied by using a complete graph of CZ gates to fully correlate all qubits.
    
    Note: Although the design is not inherently dependent on the number of qubits, the generated circuit
    will be executed on a 10-qubit simulator.
    """
    def __init__(self, n_qubits: int) -> None:
        """Initialize the Dual-Phase Patch Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for this design).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for Dual-Phase Patch Encoding with Nested Local and Global Entanglement.

        The 80-dimensional input vector is partitioned into 10 patches of 8 features each. For each qubit (patch):
            1. Phase 1 Encoding: The first 4 features are encoded using rotation gates in the order [Rx, Ry, Rz, Rx].
               Each rotation angle is π times the feature value.
            2. Local Entanglement: A ring of CNOT gates is applied between adjacent qubits to blend local information.
            3. Phase 2 Encoding: The remaining 4 features of the patch are encoded using rotations in the order [Rz, Rx, Ry, Rz].
            4. Global Entanglement: A complete graph of CZ gates is applied to entangle all qubits globally.

        Args:
            x (np.ndarray): Input data with shape (80,); each value normalized to the range [0, 1].
        """
        # Phase 1: Encode the first 4 features of each patch using the rotation order: Rx, Ry, Rz, Rx
        for q in range(self.n_qubits):
            patch_start = q * 8  # each patch has 8 features
            qml.RX(phi=np.pi * x[patch_start + 0], wires=[q])
            qml.RY(phi=np.pi * x[patch_start + 1], wires=[q])
            qml.RZ(phi=np.pi * x[patch_start + 2], wires=[q])
            qml.RX(phi=np.pi * x[patch_start + 3], wires=[q])

        # Nested Local Entanglement: Apply a ring of CNOT gates connecting adjacent qubits
        for q in range(self.n_qubits):
            next_q = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # Phase 2: Encode the remaining 4 features of each patch using the rotation order: Rz, Rx, Ry, Rz
        for q in range(self.n_qubits):
            patch_start = q * 8  # each patch has 8 features
            qml.RZ(phi=np.pi * x[patch_start + 4], wires=[q])
            qml.RX(phi=np.pi * x[patch_start + 5], wires=[q])
            qml.RY(phi=np.pi * x[patch_start + 6], wires=[q])
            qml.RZ(phi=np.pi * x[patch_start + 7], wires=[q])

        # Global Entanglement: Apply a complete graph of CZ gates among all pairs of qubits
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
