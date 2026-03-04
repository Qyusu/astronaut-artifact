import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SequentialGlobalInterleavedFeatureMap(BaseFeatureMap):
    """
    Sequential Global Interleaved Feature Map

    This feature map evenly partitions an 80-dimensional input into 8 sequential layers,
    each encoding 10 features—one per qubit in a 10-qubit register. In layers 1, 3, 5, and 7,
    the encoding is performed via RY rotations with angles computed as π multiplied by the feature value.
    In layers 2, 4, 6, and 8, RZ rotations are applied with angles computed as 2π multiplied by the feature value.
    Immediately following each rotation block, an all-to-all Controlled Phase (CP) entanglement layer
    is deployed to globally mix the quantum amplitudes and reinforce inter-qubit correlations.

    The overall unitary implemented is given by:

        U(x) = ∏[l=1 to 8] ( ⨂[i=1 to 10] R_l(θ_{l,i}) ) · ( ∏[i<j] CP_{ij} )

    where R_l is defined as:
        RY for odd layers with θ = π * feature
        RZ for even layers with θ = 2π * feature
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the Sequential Global Interleaved Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input, n_qubits should be 10.
            cp_phase (float, optional): The fixed phase angle for Controlled Phase entanglement gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        # The number of sequential layers is fixed to 8
        self.n_layers: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Sequential Global Interleaved Feature Map.

        The 80-dimensional input is divided into 8 layers of 10 features each.
        In layers 1,3,5,7 the encoding is implemented using RY rotations (angle = π * feature_value),
        while in layers 2,4,6,8 the encoding is executed via RZ rotations (angle = 2π * feature_value).
        Following each rotation block, an all-to-all CP entanglement layer is applied.

        Args:
            x (np.ndarray): Input data vector of dimension 80.
        """
        expected_dim: int = self.n_layers * self.n_qubits  # 8 layers * 10 features per layer = 80 features
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Iterate over each of the 8 sequential layers
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits

            # For odd layers (1, 3, 5, 7), use RY rotations; for even layers (2, 4, 6, 8), use RZ rotations
            if (layer + 1) % 2 == 1:
                # Odd layer: apply RY rotations with angles = π * feature_value
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:
                # Even layer: apply RZ rotations with angles = 2π * feature_value
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Immediately following the rotation block, apply an all-to-all CP entanglement layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
