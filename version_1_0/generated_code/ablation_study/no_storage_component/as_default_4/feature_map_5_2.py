import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class MutualCorrelationGuidedDirectReuploadingWithRYAugmentation(BaseFeatureMap):
    """
    Mutual Correlation Guided Direct Re-uploading with R_y Augmentation

    This feature map implements a direct re-uploading scheme where an 80-dimensional
    PCA feature vector is divided into 8 sequential layers, each containing 10 features.
    The features are assumed to be preprocessed (e.g., normalized using min-max scaling) and
    reordered via a mutual correlation guided strategy so that each layer receives a complementary
    set of information. 

    In each layer (l = 1,...,8):
      - For odd-indexed layers (l = 1, 3, 5, 7): each qubit q undergoes an R_z rotation with an angle
        equal to π times the corresponding feature value, i.e.,
          U_{l,q} = R_z(π * x_{10(l-1)+q}).
      - For even-indexed layers (l = 2, 4, 6, 8): each qubit q first undergoes an R_x rotation followed
        immediately by an R_y rotation, both parameterized by the same angle π * x_{10(l-1)+q}:
          U_{l,q} = R_y(π * x_{10(l-1)+q}) R_x(π * x_{10(l-1)+q}).
        (Note: In the circuit, the R_x is applied before the R_y gate.)

    After applying the rotation(s) in each layer, a uniform entanglement block E is applied,
    which consists of:
      - E_local: a ring of CZ gates connecting adjacent qubits (with a wrap-around between the last
        and first qubits), and
      - E_hybrid: CZ gates connecting each qubit q with its partner (q + 5) mod n_qubits.

    The overall circuit is given by:
      Φ(x) = ∏ₗ₌₁⁸ { E [ ⨂₍q₌₁₎¹⁰ Uₗ,q ] } |0⟩^(⊗10),
    which is used to compute the quantum kernel for QSVM classification.

    Default parameters:
      - n_qubits: 10
      - layers: 8 (80 features total)
      - scaling: π
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, scaling: float = np.pi) -> None:
        """
        Initialize the Mutual Correlation Guided Direct Re-uploading Feature Map with R_y Augmentation.

        Args:
            n_qubits (int): Number of qubits to be used in the circuit. Default is 10.
            layers (int): Number of layers; each layer processes n_qubits features. Default is 8 (for 80 features).
            scaling (float): Fixed non-trainable scaling constant applied to feature values (multiplied by π).
                             Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Mutual Correlation Guided Direct Re-uploading Feature Map with R_y Augmentation.
        
        The input vector x is expected to have a length equal to layers * n_qubits (i.e., 80 for default settings).
        For each layer l (where l = 1, 2, ..., 8):
          - For odd layers (l = 1, 3, 5, 7): apply an R_z rotation with angle = scaling * feature_value (π * x).
          - For even layers (l = 2, 4, 6, 8): apply an R_x rotation followed immediately by an R_y rotation using the
            same angle = scaling * feature_value.
        After the rotations in each layer, a uniform entanglement block E is applied, which consists of a local
        ring of CZ gates and hybrid CZ connections linking each qubit q with (q+5) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * n_qubits,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Loop over each of the 8 layers
        for layer in range(self.layers):
            base_index = layer * self.n_qubits
            # For layers with odd index (1-indexed): use R_z rotations
            if (layer + 1) % 2 == 1:
                for qubit in range(self.n_qubits):
                    angle = self.scaling * float(x[base_index + qubit])
                    qml.RZ(phi=angle, wires=[qubit])
            else:
                # For even-indexed layers: first apply an R_x rotation, then an R_y rotation
                for qubit in range(self.n_qubits):
                    angle = self.scaling * float(x[base_index + qubit])
                    qml.RX(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])

            # Apply the uniform entanglement block after the rotations
            self._apply_entanglement()

    def _apply_entanglement(self) -> None:
        """
        Apply the uniform entanglement block E, which is the product of:
          - E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around), and
          - E_hybrid: CZ gates connecting each qubit with its partner (q+5) mod n_qubits.
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply local entanglement: a ring of CZ gates connecting adjacent qubits, with a wrap-around
        connecting the last qubit to the first.
        """
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply hybrid entanglement: CZ gates connecting each qubit with its partner defined as
        (q+5) mod n_qubits. For a 10-qubit system, this connects qubit 0 with 5, 1 with 6, etc.
        """
        half = self.n_qubits // 2
        for q in range(half):
            partner = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, partner])
