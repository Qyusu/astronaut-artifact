import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


# Additional imports can be added below if needed


class SimplifiedCyclicIntraLayerFeatureMap(BaseFeatureMap):
    """Simplified Cyclic Intra-layer Feature Map.

    This feature map organizes 80 normalized PCA features into 8 layers using a cyclic permutation.
    For each layer l (0 to 7) and qubit j (ranging from 1 to 10), the feature assigned is:
        x_index = (j - 1) * 8 + l         (in 0-indexed notation),
    corresponding to the one-indexed formula x[(j-1)*8 + (l+1)].

    Each qubit undergoes an RZ rotation followed by an RX rotation, with the rotation angle computed as
        effective_angle = γ * x_feature,
    where the adaptive scaling factor γ is determined solely from the standard deviation of the input x.
    Within each layer, an intra-layer entanglement block is applied, which consists of:
      - A ring of nearest-neighbor CNOT gates (including a wrap-around from the last to the first qubit), and
      - Additional next-nearest neighbor CNOT gates.

    The overall circuit is given by:
      Φ(x) = ∏ₗ₌₀⁷ [ ( ⨂ⱼ₌₁¹⁰ RZ(γ · x_{(j-1)*8+l}) RX(γ · x_{(j-1)*8+l}) ) · Ent_intra^(l) ] |0⟩,
    with γ = σ(x) (the standard deviation of x) and
      Ent_intra^(l) = (∏₍ⱼ₌₁₎⁹ CNOT(qⱼ, qⱼ₊₁) with wrap-around) ∙ (∏₍ⱼ₌₁₎⁸ CNOT(qⱼ, qⱼ₊₂)).

    Note: Although the design partitions the input into layers, the circuit is executed sequentially on a fixed
    set of qubits (default 10) via data reuploading.
    """

    def __init__(self, n_qubits: int = 10, n_layers: int = 8, gamma: float = 1.0) -> None:
        """Initialize the Simplified Cyclic Intra-layer Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Default is 10.
            n_layers (int, optional): Number of layers. The input feature vector length is expected to be n_qubits * n_layers (80 by default).
            gamma (float, optional): Multiplicative factor for the rotation angle scaling. The effective rotation angle is computed as gamma * σ(x) * feature value.
                By default gamma = 1.0, so that the adaptive scaling factor is σ(x).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.gamma: float = gamma

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Simplified Cyclic Intra-layer Feature Map.

        The feature vector x (with shape (n_qubits * n_layers,)) is assumed to contain 80 normalized PCA features.
        Its standard deviation is used to compute the adaptive scaling factor for the rotation angles.

        For each layer l (from 0 to n_layers - 1):
          1. For each qubit j (from 1 to n_qubits):
             a. Compute the feature index as: (j - 1) * n_layers + l
             b. Calculate angle = (gamma * σ(x)) * x[feature_index]
             c. Apply an RZ rotation followed by an RX rotation with the computed angle on qubit (j - 1)
          2. Apply intra-layer entanglement:
             a. Nearest-neighbor entanglement via CNOTs between qubits 0→1, 1→2, ..., (n_qubits - 2)→(n_qubits - 1), and a wrap-around CNOT from qubit (n_qubits - 1) to qubit 0.
             b. Next-nearest neighbor entanglement via CNOTs from qubits 0→2, 1→3, ..., (n_qubits - 3)→(n_qubits - 1).

        Args:
            x (np.ndarray): Input data sample with shape (n_qubits * n_layers,).
        """
        expected_length: int = self.n_qubits * self.n_layers
        if x.shape[0] != expected_length:
            raise ValueError(f"Input feature vector must have length {expected_length}, but got {x.shape[0]}.")

        # Compute the adaptive scaling factor based on the standard deviation of x
        std_val: float = np.std(x)
        effective_gamma: float = self.gamma * std_val

        # Process each layer sequentially
        for layer in range(self.n_layers):
            # Apply rotations on each qubit in the current layer
            for j in range(1, self.n_qubits + 1):
                # Compute feature index using cyclic permutation: (j-1)*n_layers + l
                feature_idx: int = (j - 1) * self.n_layers + layer
                angle: float = effective_gamma * x[feature_idx]
                # Apply RZ rotation followed by RX rotation; qubit index in device is (j-1)
                qml.RZ(phi=angle, wires=[j - 1])
                qml.RX(phi=angle, wires=[j - 1])

            # Apply intra-layer entanglement: nearest-neighbor ring
            for qubit in range(self.n_qubits - 1):
                qml.CNOT(wires=[qubit, qubit + 1])
            # Wrap-around CNOT from last qubit to first
            qml.CNOT(wires=[self.n_qubits - 1, 0])

            # Apply intra-layer entanglement: next-nearest neighbor connections
            for qubit in range(self.n_qubits - 2):
                qml.CNOT(wires=[qubit, qubit + 2])
