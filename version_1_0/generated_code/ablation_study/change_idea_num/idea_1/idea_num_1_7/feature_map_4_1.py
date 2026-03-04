import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports can be added here if needed.


class SSERFMFeatureMap(BaseFeatureMap):
    """Staggered Sum-Enhanced Ring Feature Map (SSERFM).

    In SSERFM, the normalized 80-dimensional input is divided into 10 blocks (by default), each containing
    8 features, with each block mapped to a dedicated qubit. For local encoding, each qubit applies a sequence
    of rotation gates with angles set to 2π times the corresponding input features. The sequence of rotations
    is staggered across qubits. For example (using 1-indexing for qubits):
      - Qubit 1 uses: [RY, RX, RZ] repeated
      - Qubit 2 uses: [RX, RZ, RY] repeated
      - Qubit 3 uses: [RZ, RY, RX] repeated
      - and so on, cycling every 3 qubits.

    The entanglement layer is arranged in a ring structure with periodic boundary conditions (i.e., qubit 10
    entangles with qubit 1) using controlled-RZ (CRZ) gates. For each qubit j (1-indexed), the phase parameter
    is computed as:

        γ_j = 2π · (sum of the 8 features in block j)

    and a CRZ gate is applied between qubit j and qubit ((j mod N) + 1).

    Overall, the circuit is given by:

        |Φ(x)⟩ = U_ent ( ⨂₍j=1₎ᴺ U_rot^(j) ) |0⟩^(⊗N),

    where U_rot^(j) = ∏ₖ₌₁⁸ R_{G_{j,k}}(2π · x₍8(j-1)+k₎), with G_{j,k} chosen based on the staggered sequence.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """Initialize the SSERFM feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10. Must evenly divide 80.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"Number of qubits ({self.n_qubits}) must evenly divide 80 (received input dimension 80).")
        self.block_size: int = 80 // self.n_qubits  # Should be 8 for 10 qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the SSERFM feature map.

        The circuit applies a staggered sequence of rotation gates on each qubit based on its assigned
        block of 8 features. The rotation gate order is determined by the qubit index:
          - If (qubit_index + 1) mod 3 == 1: use [RY, RX, RZ]
          - If (qubit_index + 1) mod 3 == 2: use [RX, RZ, RY]
          - If (qubit_index + 1) mod 3 == 0: use [RZ, RY, RX]
        After the local rotations, an entanglement layer is applied via CRZ gates in a ring configuration.
        For each qubit j, the entangling phase is

            γ_j = 2π * (sum of the features in block j),

        and a CRZ gate is applied between qubit j and qubit ((j + 1) mod n_qubits).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input vector must be of length 80, got {x.shape[0]}.")

        # Local rotation layer: apply staggered rotations for each qubit
        for qubit in range(self.n_qubits):
            # Determine the 1-indexed qubit identifier
            j_index = qubit + 1
            # Determine rotation gate pattern based on qubit index modulo 3
            mod_val = j_index % 3
            if mod_val == 1:
                # For qubit 1, 4, 7, ...: pattern = [RY, RX, RZ]
                pattern = [qml.RY, qml.RX, qml.RZ]
            elif mod_val == 2:
                # For qubit 2, 5, 8, ...: pattern = [RX, RZ, RY]
                pattern = [qml.RX, qml.RZ, qml.RY]
            else:  # mod_val == 0
                # For qubit 3, 6, 9, ...: pattern = [RZ, RY, RX]
                pattern = [qml.RZ, qml.RY, qml.RX]

            # Extract the block of 8 features for this qubit
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]

            # Apply the staggered sequence of rotations using the determined pattern
            for k in range(self.block_size):
                angle = 2 * np.pi * block[k]
                # Select the rotation gate from the pattern cyclically
                rotation_gate = pattern[k % len(pattern)]
                rotation_gate(phi=angle, wires=qubit)

        # Entanglement layer: apply CRZ gates in a ring configuration
        for qubit in range(self.n_qubits):
            # Extract the block for the current qubit to compute the entangling phase
            start_idx = qubit * self.block_size
            end_idx = (qubit + 1) * self.block_size
            block = x[start_idx:end_idx]
            gamma = 2 * np.pi * np.sum(block)  # Sum-enhanced scaling

            # Determine the next qubit in a ring with periodic boundary
            next_qubit = (qubit + 1) % self.n_qubits
            qml.CRZ(phi=gamma, wires=[qubit, next_qubit])
