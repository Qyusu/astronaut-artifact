import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class TwoPhaseChainReuploadingFeatureMapV3(BaseFeatureMap):
    """Two-Phase Chain Reuploading Feature Map v3.

    This feature map partitions an 80-dimensional input into two groups of 40 features. In the first phase,
    the first 40 features are subdivided into 4 consecutive layers, each encoding 10 features via R_y rotations
    with an angle equal to π multiplied by the corresponding feature value. Following each layer's rotations, a
    chain entanglement is applied using CNOT gates to connect adjacent qubits (i.e., qubit 0 to 1, 1 to 2, ..., 8 to 9).
    The second phase repeats this procedure using the remaining 40 features. Finally, a global chain entanglement
    aggregates the information from both phases.

    The overall quantum circuit is given by:
      |Φ(x)⟩ = U_ent_final · \( \prod_{p=1}^{2} \prod_{j=1}^{4} \Big[ \Big(\prod_{i=1}^{9} CNOT(i,i+1)\Big) \n              \Big(\prod_{i=1}^{10} R_y(\pi \cdot x_{40(p-1)+10(j-1)+i})\Big) \Big] \) |0⟩^(\otimes 10)

    Default parameters:
      - n_qubits = 10
      - n_phases = 2
      - layers_per_phase = 4
      - Rotation scaling factor = π
    """

    def __init__(self, n_qubits: int = 10, n_phases: int = 2, layers_per_phase: int = 4, scale: float = np.pi) -> None:
        """Initialize the Two-Phase Chain Reuploading Feature Map v3.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            n_phases (int): Number of phases (two groups of features). Default is 2.
            layers_per_phase (int): Number of layers per phase. Default is 4.
            scale (float): Scaling factor for R_y rotations. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_phases = n_phases
        self.layers_per_phase = layers_per_phase
        self.scale = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Two-Phase Chain Reuploading Feature Map v3.

        The 80-dimensional input vector x is split into (n_phases * layers_per_phase) blocks, each of size n_qubits.
        For each phase and for each layer within that phase, the circuit performs the following steps:
          1. Apply an R_y rotation on each qubit, with the rotation angle computed as (scale * x_feature),
             where the feature is taken from the corresponding block of 10 values.
          2. Apply a chain entanglement by executing CNOT gates sequentially across adjacent qubits (from qubit 0 to 9).
        After processing both phases, a final global chain entanglement is applied to aggregate the information.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        expected_features = self.n_qubits * self.n_phases * self.layers_per_phase
        if x.shape[0] != expected_features:
            raise ValueError(f"Input data x must have {expected_features} features, but got {x.shape[0]}")

        # Process each phase (each phase corresponds to 40 features)
        for phase in range(self.n_phases):
            # Each phase is divided into layers_per_phase layers (4 layers, each with 10 features)
            for layer in range(self.layers_per_phase):
                # Apply R_y rotations for every qubit in the current layer
                for qubit in range(self.n_qubits):
                    # Calculate the index in x corresponding to the current phase, layer, and qubit
                    feature_index = phase * (self.layers_per_phase * self.n_qubits) + layer * self.n_qubits + qubit
                    angle = self.scale * x[feature_index]
                    qml.RY(phi=angle, wires=qubit)
                
                # Apply chain entanglement for the current layer: CNOT gates connecting adjacent qubits
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])

        # Final global chain entanglement across all qubits
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
