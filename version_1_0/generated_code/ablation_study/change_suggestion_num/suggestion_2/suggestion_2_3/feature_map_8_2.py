import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformSingleLayerWithExtendedRingEntanglement(BaseFeatureMap):
    """Uniform Single-Layer with Extended Ring Entanglement feature map.

    This feature map encodes an 80-dimensional input vector by dividing it into groups assigned to each qubit.
    For each qubit, the local encoding is performed by applying an RY rotation with an angle of π times the feature value,
    followed immediately by an RZ rotation with an angle of (π/2) times the feature value. After local encoding,
    a composite entanglement operation U_ent is applied, which contains two sets of CZ gates:
      - A standard ring connectivity connecting each qubit to its immediate neighbor.
      - An extended connectivity linking each qubit with the qubit three positions ahead (using modulo indexing).

    The overall circuit is given by:

      Φ(x) = U_ent [ ⨂₍ⱼ₌₁₎^(n_qubits) ∏ₖ₌₁^(group_size) ( RY(π·x) then RZ((π/2)·x) ) ] |0⟩^(⊗ n_qubits),

    where for n_qubits = 10, group_size = 8, and
      U_ent = ∏₍ⱼ₌₁₎^(n_qubits) CZ(j, (j+1) mod n_qubits) · ∏₍ⱼ₌₁₎^(n_qubits) CZ(j, (j+3) mod n_qubits).

    Note:
      - The input x must be an 80-dimensional NumPy array.
      - The number of qubits provided must evenly divide 80.
    """

    def __init__(self, n_qubits: int) -> None:
        """Initialize the Uniform Single-Layer with Extended Ring Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80.

        Raises:
            ValueError: If 80 is not evenly divisible by n_qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("The number of qubits must evenly divide 80.")
        self.group_size: int = 80 // self.n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Uniform Single-Layer with Extended Ring Entanglement feature map.

        The circuit consists of two main parts:
          1. Local Encoding: For each qubit, using its assigned group of features, apply an RY rotation with angle
             π * x followed by an RZ rotation with angle (π/2) * x for each feature.
          2. Composite Entanglement (U_ent): Apply controlled-Z (CZ) gates in two patterns:
             - Standard ring connectivity: each qubit is entangled with its immediate neighbor.
             - Extended connectivity: each qubit is entangled with the qubit three positions ahead (modulo n_qubits).

        Args:
            x (np.ndarray): Input data with shape (80,).

        Raises:
            ValueError: If the input data does not have 80 features.
        """
        # Validate the input size
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # ------------------- Local Encoding -------------------
        # Divide the 80 features into equally sized groups for each qubit
        for qubit in range(self.n_qubits):
            start_idx = qubit * self.group_size
            end_idx = start_idx + self.group_size
            for idx in range(start_idx, end_idx):
                # First apply RY rotation with angle π * x[idx]
                qml.RY(phi=np.pi * x[idx], wires=[qubit])
                # Then apply RZ rotation with angle (π/2) * x[idx]
                qml.RZ(phi=(np.pi / 2) * x[idx], wires=[qubit])

        # ------------------- Composite Entanglement (U_ent) -------------------
        # First set: Standard ring connectivity
        for qubit in range(self.n_qubits):
            neighbor = (qubit + 1) % self.n_qubits
            qml.CZ(wires=[qubit, neighbor])

        # Second set: Extended connectivity (linking qubits three positions apart)
        for qubit in range(self.n_qubits):
            partner = (qubit + 3) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
