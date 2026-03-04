import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Quantum feature map implementing Refined Tiered Block Encoding with Scaled Rotational Angles
    and Simplified Inter-block Entanglement.

    In this design, an 80-dimensional PCA-reduced input vector is distributed among 10 qubits (or more generally,
    n_qubits) such that each qubit encodes 8 features via two successive rotation blocks. For each qubit:
      - The first block (E^(1)) applies 4 fixed, non-trainable rotations using an alternating sequence of Rz and Rx gates.
      - A simplified local entanglement layer (U_local^(ring)) is then applied connecting qubits in a nearest-neighbor ring.
      - The second block (E^(2)) applies 4 additional rotations. Here, to diversify the encoding, the order of
        alternating gates is inverted (i.e. Rx followed by Rz) relative to the first block.
      - Finally, a global entanglement layer (U_global^(final)) using a full all-to-all CZ gate network
        aggregates the encoded information across all qubits.

    The circuit is defined as:

      |Φ(x)⟩ = U_global^(final) [ ⨂_(i=1)^(n_qubits) E_i^(2) ] U_local^(ring) [ ⨂_(i=1)^(n_qubits) E_i^(1) ] |0⟩^(⊗n_qubits),

    where for each qubit i (with 0-indexing):
      E_i^(1) = ∏_(j=0)^(3) R_{axis}(π · s · x_(8*i + j)), with Rz for even j and Rx for odd j.
      E_i^(2) = ∏_(j=4)^(7) R_{axis}(π · s · x_(8*i + j)), with Rx for even (j-4) and Rz for odd (j-4).

    Here, s is a fixed scaling parameter (set via offline calibration) that ensures the rotation
    angles are within an optimal range for the hardware.

    Note: The input dimension must be exactly 8 * n_qubits (80 for a 10-qubit system).
    """
    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """Initialize the Refined Tiered Block Encoding feature map.
        
        Args:
            n_qubits (int): Number of qubits in the circuit (e.g., 10 for an 80-dimensional input).
            scaling_factor (float, optional): Fixed non-trainable scaling parameter for rotation angles.
                                              The rotation angle is computed as π * scaling_factor * feature_value.
                                              Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Refined Tiered Block Encoding feature map.
        
        The circuit applies two successive blocks of rotational encodings per qubit, separated by a
        local entanglement layer (nearest-neighbor ring of CZ gates), and finalized by a global
        entanglement layer (all-to-all CZ gates).
        
        Args:
            x (np.ndarray): Input data vector of shape (8 * n_qubits,). For a 10-qubit system, this must be of length 80.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input dimension mismatch: expected {expected_dim} features, got {x.shape[0]}.")
        
        # First Block: Apply 4 rotations per qubit using an alternating sequence: [Rz, Rx, Rz, Rx]
        for qubit in range(self.n_qubits):
            for j in range(4):
                feat_idx = 8 * qubit + j
                angle = np.pi * self.scaling_factor * x[feat_idx]
                # For even index use Rz, for odd index use Rx
                if j % 2 == 0:
                    qml.RZ(phi=angle, wires=[qubit])
                else:
                    qml.RX(phi=angle, wires=[qubit])
        
        # Local Entanglement Layer: Nearest-neighbor ring of CZ gates
        for qubit in range(self.n_qubits):
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, next_qubit])
        
        # Second Block: Apply 4 additional rotations per qubit.
        # To diversify the encoding, we invert the alternating pattern: [RX, RZ, RX, RZ]
        for qubit in range(self.n_qubits):
            for j in range(4, 8):
                feat_idx = 8 * qubit + j
                angle = np.pi * self.scaling_factor * x[feat_idx]
                # For even (j-4) use RX, for odd (j-4) use RZ
                if (j - 4) % 2 == 0:
                    qml.RX(phi=angle, wires=[qubit])
                else:
                    qml.RZ(phi=angle, wires=[qubit])
        
        # Final Global Entanglement Layer: Complete all-to-all CZ entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
