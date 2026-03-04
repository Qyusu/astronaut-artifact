import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class ContiguousGroupingChainLocalEntanglementFeatureMap(BaseFeatureMap):
    """Contiguous Grouping with Chain Local Entanglement Feature Map.

    This feature map encodes 80 input features (PCA-reduced and normalized) into a quantum circuit
    for a given number of qubits (ideally 10). The 80 features are partitioned into 10 contiguous groups
    of 8 features each. For each qubit, the 8 features are encoded using rotation gates that follow a
    cyclic order of axes: Rx, Ry, Rz, repeating as necessary. The rotation angles on each qubit are given by
    alpha * π * x, where alpha is a fixed non-trainable scaling factor provided during initialization.

    After encoding the features on each qubit, a chain-based local entanglement layer is applied using
    CNOT gates that connect adjacent qubits (i.e., qubit 0->1, 1->2, ..., (N-2)->(N-1)).
    Finally, a global entanglement layer is applied by entangling every pair of qubits using CZ gates.

    Formula (using 1-indexing for rotations):
      |Φ(x)⟩ = U_global · U_local^{chain} · ⨂_{q=1}^{10} (∏_{j=1}^{8} R_{axis(j)}(α π x_{8(q-1)+j})) |0⟩^{⊗10},
    with axis(j) defined as:
      - R_x if j ≡ 1 (mod 3),
      - R_y if j ≡ 2 (mod 3),
      - R_z if j ≡ 0 (mod 3).
    """

    def __init__(self, n_qubits: int, scaling_factor: float = 1.0) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for an 80-dimensional input).
            scaling_factor (float, optional): Fixed non-trainable scaling factor for the rotation angles. Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling_factor: float = scaling_factor
        # Total number of input features must be 8 per qubit
        self.total_features: int = 8 * n_qubits

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Contiguous Grouping with Chain Local Entanglement feature map.

        The circuit encodes the input vector x (of shape (80,)) into rotations on each qubit and proceeds
        with a chain local entanglement layer followed by a complete graph global entanglement layer.

        For each qubit q (0-indexed):
          1. Extract 8 contiguous features: x[8*q] to x[8*q+7].
          2. Apply 8 rotation gates sequentially with angles: α * π * x, following the cyclical order:
             - If (j+1) % 3 == 1, apply RX;
             - If (j+1) % 3 == 2, apply RY;
             - If (j+1) % 3 == 0, apply RZ; where j=0,...,7.
          3. Apply chain local entanglement by connecting qubit i to qubit i+1 via CNOT for all i in [0, n_qubits-2].
          4. Apply global entanglement by applying CZ gates on all unique qubit pairs.

        Args:
            x (np.ndarray): Input data vector of shape (8 * n_qubits,). For a 10-qubit device, x should have shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        # Helper function to apply a rotation based on the rotation index (1-indexed)
        def apply_rotation(angle: float, rotation_index: int, wire: int) -> None:
            # Determine rotation axis according to (rotation_index mod 3):
            # if remainder is 1 -> RX, 2 -> RY, 0 -> RZ
            if rotation_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rotation_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:  # rotation_index % 3 == 0
                qml.RZ(phi=angle, wires=[wire])

        # Encode the features on each qubit
        for qubit in range(self.n_qubits):
            # Each qubit gets 8 contiguous features
            start_index = 8 * qubit
            for j in range(8):
                feature_index = start_index + j
                angle = self.scaling_factor * np.pi * x[feature_index]
                # j is 0-indexed; use (j+1) to determine cyclical order: 1->RX, 2->RY, 3->RZ, etc.
                rotation_index = j + 1
                apply_rotation(angle, rotation_index, qubit)

        # Chain Local Entanglement: apply CNOT gates sequentially between adjacent qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])

        # Global Entanglement: apply CZ gates between every pair of qubits (complete graph)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
