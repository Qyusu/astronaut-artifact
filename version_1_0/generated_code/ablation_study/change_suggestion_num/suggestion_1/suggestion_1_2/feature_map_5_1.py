import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Calibrated Modular Block Encoding with Simplified Entanglement feature map.

    In this design, the 80-dimensional input is evenly divided among 10 qubits (or generally n_qubits),
    so each qubit receives 8 features. These features are processed in two sequential rotation blocks:
    
      1. First Block: For each qubit, the first 4 features (from its designated 8 features) are encoded
         using an alternating sequence of Rz and Rx rotations with angles computed as (alpha * π * x).
         The sequence alternates such that for even-indexed features (0 and 2) Rz is used, and for odd-indexed
         features (1 and 3) Rx is applied.

      2. Local Entanglement Layer: A simplified local entanglement layer is applied immediately after the
         first block. Qubits are entangled in a nearest-neighbor ring configuration via CZ gates.

      3. Second Block: For each qubit, the remaining 4 features (features indices 4 to 7) are encoded using
         the same alternating rotation scheme (Rz for even-indexed features and Rx for odd-indexed ones).

      4. Final Global Entanglement Layer: A complete graph all-to-all CZ entanglement layer is applied to
         merge quantum information across all qubits.

    The overall circuit is given by:
      |Φ(x)⟩ = U_global^(final) [ ⨂_(i=1)^(n_qubits) ( ∏_(j=5)^(8) R_axis(j)(απ·x_(8(i-1)+j)) ) ] 
                U_local^(ring) [ ⨂_(i=1)^(n_qubits) ( ∏_(j=1)^(4) R_axis(j)(απ·x_(8(i-1)+j)) ) ] |0⟩^(⊗n)

    Note:
      - The input feature vector x must have a length equal to n_qubits * 8 (e.g., 80 for 10 qubits).
      - The scaling factor α (alpha) is a fixed calibration parameter set via hardware-informed simulations.
      - This implementation uses fixed, non-trainable rotations and CZ entanglement operations.
    """
    def __init__(self, n_qubits: int, alpha: float = 1.0) -> None:
        """Initialize the Calibrated Modular Block Encoding feature map.

        Args:
            n_qubits (int): Number of qubits in the system. For example, 10 for an 80-dimensional input.
            alpha (float, optional): Pre-calibrated scaling factor applied to rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Calibrated Modular Block Encoding with Simplified Entanglement.

        The 80-dimensional input is divided such that each of the n_qubits qubits receives 8 features.
        For each qubit:
          - The first 4 features are encoded using an alternating sequence of Rz and Rx rotations.
          - A local entanglement layer (nearest-neighbor CZ gates in a ring) is applied across qubits.
          - The remaining 4 features are encoded using the same rotation pattern.
        Finally, a global all-to-all entanglement layer via CZ gates merges the quantum information.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits*8,). For a 10-qubit system, this should be of length 80.
        """
        expected_length = self.n_qubits * 8
        if x.shape[0] != expected_length:
            raise ValueError(f"Input data dimension mismatch: expected {expected_length} features, got {x.shape[0]}.")
        
        # First Rotation Block: Encode the first 4 features for each qubit
        for i in range(self.n_qubits):
            base_index = 8 * i
            for j in range(4):
                angle = self.alpha * np.pi * x[base_index + j]
                # Alternate: even-index (0,2) use RZ; odd-index (1,3) use RX
                if j % 2 == 0:
                    qml.RZ(phi=angle, wires=[i])
                else:
                    qml.RX(phi=angle, wires=[i])
                    
        # Simplified Local Entanglement Layer: Nearest-neighbor ring of CZ gates
        for i in range(self.n_qubits):
            next_qubit = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, next_qubit])
            
        # Second Rotation Block: Encode the last 4 features for each qubit
        for i in range(self.n_qubits):
            base_index = 8 * i
            for j in range(4, 8):
                angle = self.alpha * np.pi * x[base_index + j]
                # Using the same alternating pattern:
                # For j even (i.e., j = 4,6) use RZ; for j odd (i.e., j = 5,7) use RX
                if j % 2 == 0:
                    qml.RZ(phi=angle, wires=[i])
                else:
                    qml.RX(phi=angle, wires=[i])
                    
        # Final Global Entanglement Layer: Complete all-to-all CZ entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map circuit
