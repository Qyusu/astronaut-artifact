import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class OptimizedDualMixerGlobalFeatureMap(BaseFeatureMap):
    """
    Optimized Dual Mixer Global Feature Map

    This feature map is designed to maximize feature mixing by applying two sequential global entanglement phases within each of its 8 layers. 
    Each layer processes 10 features on a 10-qubit system as follows:
      1. Feature Encoding:
         - For odd layers (1, 3, 5, 7): apply single-qubit RY rotations with angles = π * x_i.
         - For even layers (2, 4, 6, 8): apply single-qubit RZ rotations with angles = 2π * x_i.
      2. First Global Entanglement: Apply an all-to-all ControlledPhaseShift (CP) entanglement layer over all pairs of qubits.
      3. Local Connectivity: Apply a cyclic CNOT chain connecting each qubit to its neighbor in a ring topology.
      4. Second Global Entanglement: Apply another all-to-all CP entanglement layer to further boost global correlations.
      5. Qubit Shuffling: Conclude the layer with a cyclic SWAP chain on fixed adjacent pairs (i.e. pairs (0,1), (2,3), ..., (8,9)).

    The overall unitary for the feature map is given by:
      U(x) = Π[l=1 to 8] [ (⊗[i=1 to 10] R_l(θ_{l,i})) · (Π_{i<j} CP_{ij}) · (Π_{i} CNOT_{i,(i+1 mod 10)}) · (Π_{i<j} CP_{ij}) · (Π_{i=1}^{5} SWAP_{2i-1,2i}) ].
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the Optimized Dual Mixer Global Feature Map.

        Args:
            n_qubits (int): Number of qubits. This feature map is designed for 10-qubit systems (encoding 80 features overall).
            cp_phase (float, optional): The fixed phase angle for the ControlledPhaseShift gates. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8  # We partition the 80-dimensional input into 8 layers of 10 features each

    def feature_map(self, x: np.ndarray) -> None:
        """Constructs the quantum circuit for the Optimized Dual Mixer Global Feature Map.

        The circuit processes an 80-dimensional input by dividing it into 8 layers. In each layer:
          - A set of 10 features are encoded using single-qubit rotations (RY for odd layers, RZ for even layers).
          - An all-to-all ControlledPhaseShift (CP) entanglement is applied to mix features globally.
          - A cyclic CNOT chain reinforces local connectivity.
          - A second all-to-all CP entanglement layer further enhances global correlations.
          - A cyclic SWAP chain shuffles qubit positions, ensuring enhanced feature mixing.

        Args:
            x (np.ndarray): Input data of shape (80,), with values normalized in [0.0, 1.0].

        Raises:
            ValueError: If the input data does not have the expected dimension.
        """
        expected_dim: int = self.n_layers * self.n_qubits
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input data must be {expected_dim}-dimensional, but got {x.shape[0]}.")

        # Iterate over each of the 8 layers
        for layer in range(self.n_layers):
            start_idx = layer * self.n_qubits

            # Step 1: Feature Encoding with single-qubit rotations
            if (layer + 1) % 2 == 1:  # Odd layer: use RY rotations with angle = π * feature
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[start_idx + qubit]
                    qml.RY(phi=angle, wires=qubit)
            else:  # Even layer: use RZ rotations with angle = 2π * feature
                for qubit in range(self.n_qubits):
                    angle = 2 * np.pi * x[start_idx + qubit]
                    qml.RZ(phi=angle, wires=qubit)

            # Step 2: First Global Entanglement using all-to-all CP layers
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Step 3: Cyclic CNOT Chain for local connectivity
            for i in range(self.n_qubits):
                target = (i + 1) % self.n_qubits
                qml.CNOT(wires=[i, target])

            # Step 4: Second Global Entanglement using another all-to-all CP layer
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

            # Step 5: Cyclic SWAP Chain to shuffle qubit positions
            # Using fixed adjacent pairs: (0,1), (2,3), (4,5), (6,7), (8,9) (assuming n_qubits = 10)
            for i in range(0, self.n_qubits, 2):
                # Ensure that we do not exceed the available qubits
                if i + 1 < self.n_qubits:
                    qml.SWAP(wires=[i, i + 1])
