import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SimplifiedCyclicGlobalCPMap(BaseFeatureMap):
    """Simplified Cyclic Global CP Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input uniformly into 8 layers (each consisting
    of 10 features). Each feature is robustly normalized using a fixed linear function f(x) = a*x + b, where
    a and b are derived from the 10th and 90th percentiles of the training data. The normalized features are
    then encoded into the quantum state via paired R_z and R_x rotations with angles π·f(x), ensuring a strictly
    non-trainable and linear encoding scheme.

    For each layer, a local ring entanglement is applied using cyclic CNOT gates to capture intra-group correlations.
    After processing all layers sequentially, a hardware-tailored cyclic permutation operator is applied to
    shuffle the qubits in a cyclic pattern, optimizing for native connectivity. Finally, a single global
    controlled-phase (CP) entanglement layer (implemented in a complete-graph style) is applied to reinforce
    inter-qubit correlations, thereby enhancing the overall kernel expressivity while maintaining minimal circuit
    depth.

    Overall, the unitary mapping is given by:
        Φ(x) = U_CP^(global) · P_cyclic · [ ⨂_{l=1}^{8} ( U_ring^(l) · ( ⨂_{q=1}^{10} R_z(π·f(x_{(l-1)*10+q})) · R_x(π·f(x_{(l-1)*10+q})) ) ) ] |0⟩,
    where f(x) = a*x + b.

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10). Must evenly divide 80.
        a (float): Slope for the normalization function f(x)=a*x+b (default: 1.0).
        b (float): Intercept for the normalization function f(x)=a*x+b (default: 0.0).
        cp_phase (float): Phase angle for the global CP entanglement layer (default: π/4).
    """

    def __init__(self, n_qubits: int = 10, a: float = 1.0, b: float = 0.0, cp_phase: float = np.pi/4) -> None:
        """Initialize the Simplified Cyclic Global CP Map feature map.

        Args:
            n_qubits (int): Number of qubits. Must evenly divide 80 (default: 10).
            a (float): Slope for f(x)=a*x+b (default: 1.0).
            b (float): Intercept for f(x)=a*x+b (default: 0.0).
            cp_phase (float): Phase angle for the global CP entanglement (default: π/4).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        if 80 % self.n_qubits != 0:
            raise ValueError(f"n_qubits ({self.n_qubits}) must evenly divide 80.")
        self.n_layers = 80 // self.n_qubits  # Expected to be 8 layers for a 10-qubit setup
        self.a = a
        self.b = b
        self.cp_phase = cp_phase
        self.feature_scale = np.pi

    def _apply_ring_entanglement(self) -> None:
        """Apply a fixed ring entanglement using cyclic CNOT gates on the current qubit register."""
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

    def _apply_cyclic_permutation(self) -> None:
        """Apply a cyclic permutation operator that reorders the qubits in a cyclic left shift fashion.

        This implementation performs a cyclic left shift by consecutively swapping adjacent qubits.
        """
        for i in range(self.n_qubits - 1):
            qml.SWAP(wires=[i, i + 1])

    def _apply_global_cp_entanglement(self) -> None:
        """Apply a global CP entanglement layer using ControlledPhaseShift gates between every pair of qubits."""
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Simplified Cyclic Global CP Map.

        The 80-dimensional input vector is divided into 8 layers (each consisting of 10 features). For each layer:
            - Each feature is normalized via f(x) = a*x + b and encoded through paired R_z and R_x rotations with
              angles π·f(x).
            - A local ring entanglement is applied using cyclic CNOT gates to promote intra-group correlations.
        After all layers are processed, a cyclic permutation operator reorders the qubits, followed by a single
        global CP entanglement layer (forming a complete graph) to enhance inter-qubit correlations.

        Args:
            x (np.ndarray): Input feature vector with 80 elements.
        """
        if x.shape[0] != 80:
            raise ValueError(f"Input feature vector must have 80 elements, but got {x.shape[0]}.")

        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Encode features and apply local operations in this layer
            for q in range(self.n_qubits):
                feature_index = layer * self.n_qubits + q
                normalized_value = self.a * x[feature_index] + self.b
                angle = self.feature_scale * normalized_value
                qml.RZ(phi=angle, wires=q)
                qml.RX(phi=angle, wires=q)
            # Apply local ring entanglement for the current layer
            self._apply_ring_entanglement()

        # Reorganize qubits using a cyclic permutation operator
        self._apply_cyclic_permutation()

        # Apply a single global CP entanglement layer over the entire qubit register
        self._apply_global_cp_entanglement()
