import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualMixerGlobalFeatureMapV2(BaseFeatureMap):
    """
    Optimized Dual Mixer Global Feature Map V2

    This feature map partitions an 80-dimensional, PCA-reduced feature vector into 8 sequential layers, each addressing 10 features on a 10-qubit system.
    For odd-numbered layers (1, 3, 5, 7): each qubit is rotated by an RY gate with an angle of π times the corresponding feature value.
    For even-numbered layers (2, 4, 6, 8): each qubit is rotated by an RZ gate with an angle of 2π times the feature value.
    Following the rotations in each layer, the circuit applies the following sequence of entangling operations:
      1. An all-to-all controlled-phase (CP) entanglement layer using qml.ControlledPhaseShift to establish global correlations.
      2. A cyclic CNOT chain connecting each qubit to its immediate neighbor, reinforcing local interactions.
      3. A second round of all-to-all CP entanglement to further mix the qubits.
      4. A shifted cyclic CNOT chain where each qubit controls the qubit two positions ahead, introducing an alternative local mixing pattern.

    The overall unitary transformation for the feature map is given by:
      U(x) = ∏[l=1 to 8] [ (⊗[i=1 to 10] R_l(θ_{l,i})) · (∏_{i<j} CP_{ij}) · (∏_{i=1}^{10} CNOT_{i,(i+1) mod 10}) · (∏_{i<j} CP_{ij}) · (∏_{i=1}^{10} CNOT_{i,(i+2) mod 10}) ].
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4, n_layers: int = 8) -> None:
        """Initialize the Optimized Dual Mixer Global Feature Map V2.

        Args:
            n_qubits (int): The number of qubits in the quantum circuit. Although the design is generic, it is intended to run on a 10-qubit simulator.
            cp_phase (float, optional): The fixed phase angle for the ControlledPhaseShift gates. Default is π/4.
            n_layers (int, optional): The number of layers for the feature map. Default is 8 (suitable for an 80-dimensional input with 10 features per layer).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = n_layers

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized Dual Mixer Global Feature Map V2.

        The 80-dimensional input vector is partitioned into 'n_layers' layers, each of which encodes 'n_qubits' features. 
        In each layer:
          - For odd-numbered layers (1-indexed), apply RY rotations with angles = π * x_i.
          - For even-numbered layers, apply RZ rotations with angles = 2π * x_i.
          - Apply an all-to-all ControlledPhaseShift (CP) entanglement layer.
          - Apply a cyclic CNOT chain where each qubit controls its immediate neighbor (target = (i+1) mod n_qubits).
          - Apply a second all-to-all CP entanglement layer.
          - Apply a shifted cyclic CNOT chain where each qubit controls the qubit two positions ahead (target = (i+2) mod n_qubits).

        Args:
            x (np.ndarray): Input data array with shape (n_layers * n_qubits,). Expected to be normalized in [0.0, 1.0].

        Raises:
            ValueError: If the input vector does not have the expected dimension.
        """
        expected_dim: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits
            
            # Step 1: Feature Encoding
            # For layers 1, 3, 5, ... (1-indexed odd): use RY with angle = π * feature value
            # For layers 2, 4, 6, ... (1-indexed even): use RZ with angle = 2π * feature value
            if (layer + 1) % 2 == 1:
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Step 2: First Global Entanglement using all-to-all CP network
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Step 3: Cyclic CNOT Chain for immediate neighbor interactions
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Step 4: Second Global Entanglement using all-to-all CP network
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Step 5: Shifted Cyclic CNOT Chain connecting each qubit to the qubit two positions ahead
            for i in range(self.n_qubits):
                target = (i + 2) % self.n_qubits
                qml.CNOT(wires=[i, target])
