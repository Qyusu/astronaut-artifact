import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SequentialGlobalFeatureMapWithInterleavedCNOTLayers(BaseFeatureMap):
    """
    Sequential Global Feature Map with Interleaved CNOT Layers

    This feature map partitions an 80-dimensional input into 8 sequential layers mapped onto a 10-qubit system.
    Each layer encodes 10 features with rotations, followed by an all-to-all Controlled Phase (CP) entanglement layer
    and a cyclic CNOT layer in a ring topology.

    For layer l (l = 1, 2, ..., 8):
      - If l is odd, apply RY rotations on each qubit with angle π times the corresponding feature value.
      - If l is even, apply RZ rotations on each qubit with angle 2π times the corresponding feature value.
      - Next, apply an all-to-all CP entanglement layer, where each pair of qubits (i, j) with i < j undergoes a ControlledPhaseShift
        with a fixed phase (cp_phase).
      - Finally, apply a cyclic CNOT layer in which each qubit acts as a control for the next qubit in a ring (e.g., qubit i controls qubit (i+1) mod n_qubits).

    The overall unitary implemented can be expressed as:
      U(x) = ∏[l=1 to 8] ( (⊗[i=1 to 10] R_l(θ_{l,i})) · (∏[i<j] CP_{ij}) · (∏[i=1 to 10] CNOT_{i,(i+1) mod 10}) )

    where R_l is RY(for odd layers, θ = π * feature) or RZ(for even layers, θ = 2π * feature).
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the Sequential Global Feature Map with Interleaved CNOT Layers.

        Args:
            n_qubits (int): Number of qubits. For this feature map, it should be 10 for an 80-dimensional input.
            cp_phase (float, optional): The fixed phase angle for Controlled Phase entanglement gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        # The feature map consists of 8 sequential layers (80 features / 10 qubits per layer)
        self.n_layers: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sequential Global Feature Map with Interleaved CNOT Layers.

        The circuit applies 8 sequential layers. For each layer:
          1. A rotation block is applied where:
             - For odd-numbered layers, each qubit undergoes an RY rotation with angle π * x_value.
             - For even-numbered layers, each qubit undergoes an RZ rotation with angle 2π * x_value.
          2. An all-to-all Controlled Phase (CP) entanglement layer is applied across all qubit pairs.
          3. A cyclic CNOT layer is applied in a ring topology, where each qubit controls the next qubit.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values in [0.0, 1.0].
        """
        expected_dim: int = self.n_layers * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Iterate over each of the 8 sequential layers
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits

            # Apply the rotation block: RY for odd layers and RZ for even layers
            if (layer + 1) % 2 == 1:  # Odd layer (1, 3, 5, 7): use RY rotations
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:  # Even layer (2, 4, 6, 8): use RZ rotations
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Apply an all-to-all Controlled Phase (CP) entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Apply a cyclic CNOT layer in a ring topology
            for i in range(self.n_qubits):
                control = i
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[control, target])
