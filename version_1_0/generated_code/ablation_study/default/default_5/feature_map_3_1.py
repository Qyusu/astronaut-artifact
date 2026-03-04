import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SwappedDualAxisGlobalEntanglementMap(BaseFeatureMap):
    """Swapped Dual-Axis Global Entanglement Map feature map.

    This feature map partitions the 80 PCA-reduced input features into eight layers (each using 10 features)
    for a 10-qubit circuit. In each layer, every qubit is encoded by a two-step process:
      1. An RZ rotation is applied with an angle of (π/2) * x, where x is the corresponding normalized feature value.
      2. An RY rotation is applied with an angle of π * x.
    This swapped ordering (RZ then RY) projects the feature space along two orthogonal axes.

    After the rotations in each layer, local entanglement is established via a cyclic arrangement of CZ gates
    connecting adjacent qubits in a ring topology. Furthermore, every two layers a cross-group entanglement
    layer is introduced by partitioning the qubits into two groups (qubits 0–4 and 5–9) and applying CZ gates
    between each pair across these groups. Finally, a global all-to-all controlled-phase (CP) entanglement layer
    is applied, connecting every pair of qubits, which can be organized in parallel to mitigate circuit depth.

    This non-trainable, linear encoding ensures a fixed mapping from classical features into quantum states,
    while the entanglement structure is designed to capture both local and global correlations among the features.
    
    Formula:
      U(x) = [∏_{m=0}^{3} (∏_{l=2m}^{2m+1} ( ⨂_{i=1}^{10} ( RY(π·x_{10l+i}) RZ((π/2)·x_{10l+i}) ) · ∏_{i=1}^{10} CZ_{i, (i mod 10)+1} )
              · ∏_{i=1}^{5}∏_{j=6}^{10} CZ_{ij} ] · (∏_{i<j}^{10} CP_{ij})

    Note:
      - The input vector x is expected to be of length layers * n_qubits (default: 8 * 10 = 80).
      - The implementation assumes a 10-qubit system, but the design is independent of the number of qubits provided the
        input dimensionality is adjusted accordingly.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, cp_phase: float = np.pi/4, 
                 ry_multiplier: float = np.pi, rz_multiplier: float = np.pi/2) -> None:
        """Initialize the Swapped Dual-Axis Global Entanglement Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of layers. Must be even. Defaults to 8.
            cp_phase (float, optional): Phase angle used for all global CP entanglement gates. Defaults to π/4.
            ry_multiplier (float, optional): Multiplier for the RY rotation angle (default π).
            rz_multiplier (float, optional): Multiplier for the RZ rotation angle (default π/2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.cp_phase: float = cp_phase
        self.ry_multiplier: float = ry_multiplier
        self.rz_multiplier: float = rz_multiplier

        # Ensure that the number of layers is even, as cross-group entanglement is applied every two layers.
        if self.layers % 2 != 0:
            raise ValueError("The number of layers must be even for cross-group entanglement.")

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Swapped Dual-Axis Global Entanglement Map.

        The input x is expected to be a 1D numpy array of length (layers * n_qubits).
        For each of the 8 layers (indexed by l), each qubit i is rotated as follows:
            1. Apply an RZ rotation with angle = (π/2) * x[10*l + i].
            2. Apply an RY rotation with angle = π * x[10*l + i].
        Afterwards, local cyclic entanglement is created using CZ gates between adjacent qubits (a ring topology).
        Every two layers, a cross-group entanglement layer is applied by partitioning the qubits into two groups (0-4 and 5-9)
        and applying CZ gates between every qubit in the first group and every qubit in the second.
        Finally, a global all-to-all CP entanglement layer is applied, connecting every pair of qubits with a controlled-phase gate.

        Args:
            x (np.ndarray): Input feature vector of length (layers * n_qubits) (typically 80).
        """
        expected_length = self.layers * self.n_qubits
        if len(x) != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, got {len(x)}.")

        # Process layers in blocks of two
        num_blocks = self.layers // 2
        for m in range(num_blocks):
            # For each block, process two consecutive layers: l = 2*m and l = 2*m + 1
            for l in [2 * m, 2 * m + 1]:
                # Apply the dual-axis rotations for each qubit
                for qubit in range(self.n_qubits):
                    feature_index = l * self.n_qubits + qubit
                    feature_value = x[feature_index]
                    # First, apply RZ rotation: angle = (π/2) * feature_value
                    qml.RZ(phi=self.rz_multiplier * feature_value, wires=[qubit])
                    # Then, apply RY rotation: angle = π * feature_value
                    qml.RY(phi=self.ry_multiplier * feature_value, wires=[qubit])
                
                # Establish local cyclic entanglement with CZ gates in a ring topology
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CZ(wires=[qubit, next_qubit])
            
            # Apply cross-group entanglement for the two-layer block
            half = self.n_qubits // 2  # Partition qubits into two groups: 0..half-1 and half..n_qubits-1
            for i in range(half):
                for j in range(half, self.n_qubits):
                    qml.CZ(wires=[i, j])
        
        # Apply final global all-to-all CP entanglement layer
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])
