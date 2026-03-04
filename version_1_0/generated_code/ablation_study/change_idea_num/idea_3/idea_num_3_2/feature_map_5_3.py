import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualGlobalCPAndCyclicPermutationMap(BaseFeatureMap):
    """Dual Global CP and Cyclic Permutation Map feature map.

    This feature map embeds an 80-dimensional PCA-reduced input into a quantum state using only non-trainable, linear operations.
    The input is uniformly split into 8 groups (layers) of 10 features each. Each feature is robustly normalized via a fixed
    linear transformation f(x) = a*x + b, where the parameters a and b are determined from the 10th and 90th percentiles
    of the training data. The normalized features drive paired R_z and R_x rotations with angles computed as π · f(x),
    thereby encoding the data without introducing trainable parameters.

    For each layer, a local ring entanglement is applied to mix adjacent qubit states. After processing all layers,
    a hardware-tailored cyclic permutation operator reorders the qubits to better align with the device connectivity.
    Finally, two sequential global controlled-phase (CP) entanglement layers are applied over the complete qubit graph
    to enhance global correlations.

    The overall unitary mapping is given by:
        Φ(x) = U_global · U_cyclic · U_local |0⟩,
    where U_local represents the sequence of local encoding and ring entanglement operations, U_cyclic is the cyclic
    permutation operator, and U_global = U_CP^(global,2) · U_CP^(global,1) denotes the two successive global CP entanglement
    layers.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        a (float): Slope for the normalization function f(x) = a*x + b (default: 1.0).
        b (float): Intercept for the normalization function f(x) = a*x + b (default: 0.0).
        cp_phase (float): Phase angle for the global controlled-phase entanglement layers (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Dual Global CP and Cyclic Permutation Map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x) = a*x + b (default: 1.0).
            b (float): Intercept for f(x) = a*x + b (default: 0.0).
            cp_phase (float): Phase angle for global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # For a 10-qubit simulator, expect 8 layers
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi  # scaling factor for rotations

    def _apply_local_ring_entanglement(self) -> None:
        """Apply a fixed ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a hardware-tailored cyclic permutation operator that reorders the qubits in a cyclic pattern.

        This implementation performs a cyclic left shift by consecutively swapping adjacent qubits.
        """
        # Cyclic left shift: swap qubit 0 with 1, then 1 with 2, and so on until the last qubit.
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global controlled-phase entanglement layer on the qubit register.

        This operator applies a ControlledPhaseShift gate between every pair of distinct qubits, forming a complete graph
        entanglement structure.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dual Global CP and Cyclic Permutation Map.
        
        The 80-dimensional input vector is uniformly partitioned into 8 layers of 10 features each. In each layer:
          - Each feature (x_i) is normalized using f(x) = a*x + b.
          - Paired R_z and R_x rotations are applied with angles π·f(x).
          - A local ring entanglement is performed to mix adjacent qubits.
        After processing all layers, a cyclic permutation operator reorders the qubits, and two successive global CP
        entanglement layers are applied to enhance inter-qubit correlations.
        
        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")
        
        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Apply rotations for each qubit using the corresponding feature
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            
            # Apply local ring entanglement for this layer
            self._apply_local_ring_entanglement()
        
        # Apply the cyclic permutation operator to reorder qubits
        self._apply_cyclic_permutation()
        
        # Apply two successive global CP entanglement layers for enhanced global correlation
        self._apply_global_cp_entanglement()
        self._apply_global_cp_entanglement()
