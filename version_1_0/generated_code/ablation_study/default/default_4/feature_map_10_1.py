import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingAxisExtendedCyclicHybridFeatureMap(BaseFeatureMap):
    """Alternating Axis Extended Cyclic Hybrid Feature Map.

    This feature map segments an 80-dimensional PCA-reduced input into 8 sequential blocks (layers) of 10 features each.
    For each block j (j = 1,...,8):
      - If j is odd, each qubit is rotated using an R_y gate with an angle computed as:
            angle = α_j * π * x
      - If j is even, each qubit is rotated using an R_z gate with an angle computed as:
            angle = α_j * π * x
    Here, α_j is a block-specific scaling factor provided in alpha_list and determined offline using higher-order
    statistical measures (mean, variance, skewness, kurtosis).

    After the rotations in each block, a chain entanglement is applied using sequential CNOT gates connecting adjacent
    qubits (i.e., from qubit 0 to 1, 1 to 2, ..., 8 to 9). Additionally, fixed cyclic connections are inserted in blocks
    3, 6, and 8 (1-indexed) by applying an extra CNOT from the last qubit (qubit 9) to the first qubit (qubit 0).

    Finally, a global entanglement stage is applied, which consists of a chain of CNOT gates followed by a star topology
    where the hub qubit (qubit 0) is connected to every other qubit via CNOT gates. This combined operation, denoted as
    U_global^(hybrid), fuses the locally encoded blocks into a coherent global state.

    Overall, the quantum state is prepared as:
      |Φ(x)⟩ = U_global^(hybrid) × ∏_(j=1)^8 [ (∏_(i=0)^8 CNOT(wires=[i, i+1]) × δ_j) × (∏_(i=0)^9 R^(j)(phi = α_j * π * x[10*j + i - 10])) ] |0⟩^(⊗10)
    where:
      - R^(j) = R_y if j is odd and R_z if j is even;
      - δ_j = CNOT(wires=[9, 0]) if j ∈ {3, 6, 8} and the identity otherwise;
      - U_global^(hybrid) = (∏_(i=0)^8 CNOT(wires=[i, i+1])) × (∏_(i=1)^9 CNOT(wires=[0, i])).

    Parameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - n_layers (int): Number of layers (blocks). Default is 8.
      - alpha_list (list of float): Block-specific scaling factors [α₁, α₂, ..., α₈]. Default is [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0].
    """
    def __init__(self, n_qubits: int = 10, n_layers: int = 8, alpha_list: list = None) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        if alpha_list is None:
            self.alpha_list = [1.0 for _ in range(n_layers)]
        else:
            if len(alpha_list) != n_layers:
                raise ValueError(f"alpha_list must have {n_layers} elements, but got {len(alpha_list)}")
            self.alpha_list = alpha_list

        # Optional calibration phase placeholder (e.g., quantum process tomography, error mitigation)
        self._calibrate()

    def _calibrate(self) -> None:
        """Placeholder for a calibration routine to refine scaling factors based on hardware feedback.
        In practice, this could involve quantum process tomography and dynamic error mitigation strategies.
        """
        self.calibrated = True

    def feature_map(self, x: np.ndarray) -> None:
        expected_features = self.n_layers * self.n_qubits
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Process each block (layer)
        for layer in range(self.n_layers):
            block_start = layer * self.n_qubits
            # Determine rotation axis: use R_y for odd layers, R_z for even layers (1-indexed)
            for q in range(self.n_qubits):
                feature_index = block_start + q
                angle = self.alpha_list[layer] * np.pi * x[feature_index]
                if (layer + 1) % 2 == 1:
                    qml.RY(phi=angle, wires=q)
                else:
                    qml.RZ(phi=angle, wires=q)
            
            # Apply chain entanglement: sequential CNOTs connecting qubits 0→1, 1→2, …, 8→9
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            
            # Apply fixed cyclic connection in blocks 3, 6, and 8 (1-indexed)
            if (layer + 1) in {3, 6, 8}:
                qml.CNOT(wires=[self.n_qubits - 1, 0])
        
        # Final global entanglement stage:
        # First, chain entanglement across all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        # Then, star topology: connect hub qubit (0) to all other qubits
        for target in range(1, self.n_qubits):
            qml.CNOT(wires=[0, target])
