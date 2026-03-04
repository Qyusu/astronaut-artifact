import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CompositeDirectReuploadingFeatureMapWithSimplifiedEntanglement(BaseFeatureMap):
    """
    Composite Direct Re-uploading Feature Map with Simplified Entanglement

    This feature map groups 80 normalized PCA features into 4 composite layers (each with 20 features).
    Within each composite layer, two sequential sublayers are applied:
      - Sublayer 1: Each of the 10 qubits undergoes an R_z rotation with an angle given by π times its corresponding feature value.
                   This is immediately followed by an entanglement block (E_hyb) that combines local and non-local couplings.
      - Sublayer 2: Each qubit then undergoes an R_x rotation with an angle given by π times the next set of features,
                   followed by an identical entanglement block.

    The simplified entanglement block, E_hyb, is defined as the product of:
      - E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around).
      - E_mix: CZ gates connecting each qubit with its partner defined as (q+5) mod n_qubits.

    The overall circuit implements:
      Φ(x) = ∏ₗ₌₁⁴ { E_hyb [ ⨂₍q₌₁₎¹⁰ R_x(π · x₍20(l-1)+10+q₎) ] · E_hyb [ ⨂₍q₌₁₎¹⁰ R_z(π · x₍20(l-1)+q₎) ] } |0⟩^(⊗10)

    Expected input vector dimension: 80 (for 10 qubits and 4 composite layers).
    """

    def __init__(self, n_qubits: int = 10, composite_layers: int = 4, scaling: float = np.pi) -> None:
        """
        Initialize the Composite Direct Re-uploading Feature Map with Simplified Entanglement.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            composite_layers (int): Number of composite layers. Each layer uses 20 features. Default is 4 (for 80 features total).
            scaling (float): Fixed non-trainable scaling constant for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.composite_layers: int = composite_layers
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Composite Direct Re-uploading Feature Map with Simplified Entanglement.

        The input vector x is expected to have a length of composite_layers * 20 (i.e., 80 for default parameters).
        For each composite layer l (l = 0, 1, 2, 3):
          - The first 10 features of the layer are used for R_z rotations, followed by the entanglement block E_hyb.
          - The next 10 features are used for R_x rotations, followed by the entanglement block E_hyb.

        Args:
            x (np.ndarray): Input feature vector of shape (composite_layers * 20,). For default parameters, shape is (80,).

        Raises:
            ValueError: If the length of x does not match the expected size.
        """
        expected_length = self.composite_layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer
        for layer in range(self.composite_layers):
            base_index = layer * 20

            # Sublayer 1: R_z rotations using the first 10 features of the composite layer
            for qubit in range(self.n_qubits):
                feature_index = base_index + qubit
                theta = self.scaling * float(x[feature_index])
                qml.RZ(phi=theta, wires=[qubit])
            # Apply the simplified entanglement block (E_hyb)
            self._apply_simplified_entanglement()

            # Sublayer 2: R_x rotations using the next 10 features of the composite layer
            for qubit in range(self.n_qubits):
                feature_index = base_index + 10 + qubit
                theta = self.scaling * float(x[feature_index])
                qml.RX(phi=theta, wires=[qubit])
            # Apply the simplified entanglement block (E_hyb)
            self._apply_simplified_entanglement()

    def _apply_simplified_entanglement(self) -> None:
        """
        Apply the simplified entanglement block E_hyb, which consists of:
          1. E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around).
          2. E_mix: CZ gates connecting each qubit with its partner (q and (q+5) mod n_qubits).
        """
        # E_local: Ring of CZ gates (local coupling)
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # E_mix: Connect each qubit with its partner (to introduce non-local interaction)
        half = self.n_qubits // 2
        for qubit in range(half):
            partner = (qubit + half) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
