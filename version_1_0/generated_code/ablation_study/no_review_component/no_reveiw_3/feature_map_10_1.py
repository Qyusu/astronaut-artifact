import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class RefinedOverlapEncoderCascadedMap(BaseFeatureMap):
    """
    Refined Overlap Encoder with Cascaded Local-Global Entanglement.

    This feature map encodes an 80-dimensional input vector into a quantum state on a specified number of qubits (designed for 10 qubits) using a cyclic sliding window.
    For each qubit j (with j = 1,...,10), 10 features are selected using the index function:
        h(j,k) = (((j-1)*8 + k - 1) mod 80) + 1,  for k = 1,...,10.
    In Python (0-indexed) the corresponding index becomes:
        index = (((j-1)*8 + k - 1) mod 80).

    Each selected feature is embedded by applying an R_y rotation with angle π*x and an R_z rotation with angle (π/2)*x.

    Following the embedding, three layers of entanglement are applied:
      - Local Entanglement: Controlled-Z (CZ) gates between adjacent qubits in a ring (with cyclic boundary conditions).
      - Secondary Entanglement: Controlled-phase (CP) gates connecting next-nearest neighbors (i.e., qubit j and (j+2) mod n) with a fixed phase of π/10.
      - Global Entanglement: All-to-all controlled-phase (CP) gates between every pair of qubits with a fixed phase of π/12.

    Finally, a Hadamard gate is applied on every qubit for additional state mixing.

    The overall circuit is given by:
        Φ(x) = (⊗ H) · U_global · U_secondary · U_local · (⊗_(j=1)^(10) ∏_(k=1)^(10) [R_z((π/2)*x_{h(j,k)}) R_y(π*x_{h(j,k)})]) |0⟩^(⊗10),
    where the product order corresponds to sequential rotations on each qubit.
    """

    def __init__(self,
                 n_qubits: int,
                 secondary_phase: float = np.pi/10,
                 global_phase: float = np.pi/12) -> None:
        """Initialize the Refined Overlap Encoder with Cascaded Local-Global Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits (intended to be 10 for the 80-dimensional input).
            secondary_phase (float, optional): Fixed phase for the secondary entanglement (next-nearest neighbors). Defaults to π/10.
            global_phase (float, optional): Fixed phase for global all-to-all entanglement. Defaults to π/12.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.secondary_phase: float = secondary_phase
        self.global_phase: float = global_phase
        self.total_features: int = 80
        # Number of features to encode per qubit is 10
        self.features_per_qubit: int = 10
        # Sliding window offset as per the index function (overlap of 2 features between adjacent qubits):
        # h(j,k) = (((j-1)*8 + k - 1) mod 80) + 1  => offset = 8
        self.window_offset: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Refined Overlap Encoder with Cascaded Local-Global Entanglement.

        The circuit performs the following steps:
          1. Embeds features on each qubit using a cyclic sliding window. For qubit j (1-indexed), the features are
             selected as: index = (((j-1)*8 + k - 1) mod 80) for k = 1,...,10. Each feature value x is then encoded by
             applying an R_y rotation with angle π*x and an R_z rotation with angle (π/2)*x.
          2. Applies a local entanglement layer with CZ gates between adjacent qubits (with cyclic boundary conditions).
          3. Applies a secondary entanglement layer connecting next-nearest neighbors via controlled-phase gates with fixed
             phase π/10.
          4. Applies a global entanglement layer using all-to-all controlled-phase gates with fixed phase π/12.
          5. Applies a final Hadamard gate on every qubit to further mix the state.

        Args:
            x (np.ndarray): An 80-dimensional input vector with values normalized in [0, 1].
        """
        # Validate input dimensions
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must have {self.total_features} dimensions.")

        # Step 1: Feature Embedding via cyclic sliding window
        for j in range(1, self.n_qubits + 1):
            wire = j - 1  # Convert 1-indexed to 0-indexed
            for k in range(1, self.features_per_qubit + 1):
                # Compute the index according to h(j,k) = (((j-1)*8 + k - 1) mod 80) + 1
                # For 0-indexing in Python, use:
                index = (((j - 1) * self.window_offset + k - 1) % self.total_features)
                feature_value = x[index]
                # Apply R_y rotation with angle π * feature_value
                qml.RY(phi=np.pi * feature_value, wires=[wire])
                # Apply R_z rotation with angle (π/2) * feature_value
                qml.RZ(phi=(np.pi/2) * feature_value, wires=[wire])

        # Step 2: Local entanglement layer - CZ gates between adjacent qubits in a ring
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])

        # Step 3: Secondary entanglement layer - Controlled-Phase gates between next-nearest neighbors
        for j in range(self.n_qubits):
            qml.ControlledPhaseShift(phi=self.secondary_phase, wires=[j, (j + 2) % self.n_qubits])

        # Step 4: Global entanglement layer - All-to-all controlled-phase gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_phase, wires=[i, j])

        # Step 5: Final mixing layer - Apply Hadamard gate on every qubit
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])
