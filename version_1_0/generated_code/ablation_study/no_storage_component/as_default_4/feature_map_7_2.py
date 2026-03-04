import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class QubitSpecificScalingWithHigherOrderClusteringAndTargetedEntanglement(BaseFeatureMap):
    """
    Qubit-Specific Scaling with Higher-Order Clustering and Targeted Entanglement

    This feature map implements a fixed, non-trainable quantum embedding for an 80-dimensional feature vector.
    The features are assumed to be pre-processed (e.g., via robust normalization and advanced clustering based
    on variance, mutual information, skewness, and kurtosis) and then partitioned into 8 sequential layers, each
    consisting of 10 features. For each composite layer l (with 1-indexing, l = 1,...,8) and each qubit q,
    a unique scaling constant βₗ,q is applied. These qubit-specific constants (provided via a scaling matrix)
    are derived offline (for example, from PCA eigenvalues and higher-order statistics) and normalized to
    ensure that the rotation angles remain within controlled bounds.

    The rotation operations are defined as follows:
      • For odd-numbered layers: each qubit q undergoes an R_z rotation with angle βₗ,q * x_{10(l-1)+q}.
      • For even-numbered layers:
            - If the layer is flagged as highly redundant, each qubit q is rotated by first applying an R_y gate
              followed by an R_x gate, both with angle βₗ,q * x_{10(l-1)+q}.
            - Otherwise, only an R_x rotation is applied with the angle βₗ,q * x_{10(l-1)+q}.

    After the rotation block in each layer, an entanglement operator E^(l) is applied. This operator is defined as:
      E^(l) = E_local * E_hybrid; and if the layer is flagged for higher redundancy, an additional
      entanglement pattern E_extra is incorporated, where:
         - E_local is a ring of CZ gates connecting adjacent qubits (with wrap-around),
         - E_hybrid connects each qubit q with its partner at (q+5) mod n_qubits, and
         - E_extra adds extra CZ gates connecting qubits at (q+3) mod n_qubits.

    The overall circuit is constructed as a product over the 8 layers:
      Φ(x) = ∏ₗ₌₁⁸ { E^(l)[ ⨂₍q₌₁₎¹⁰ Uₗ,q ] } |0⟩^(⊗10),
    where Uₗ,q is defined as above. This design intricately weaves qubit-specific, statistically informed rotations
    with a targeted entanglement pattern to enhance QSVM kernel expressivity.

    Default parameters assume a 10-qubit simulator, 8 layers (80 features), and a default scaling matrix with all
    elements set to π. The layers flagged for augmented operations can be specified via the 'flagged_layers' list
    (with layer numbers given in 1-indexing).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8,
                 scaling_matrix: Optional[np.ndarray] = None,
                 flagged_layers: Optional[List[int]] = None) -> None:
        """
        Initialize the Qubit-Specific Scaling with Higher-Order Clustering and Targeted Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of layers (each processing 10 features). Default is 8 (80 features total).
            scaling_matrix (Optional[np.ndarray]): A (layers x n_qubits) matrix containing the qubit-specific scaling
                constants βₗ,q. If None, a default matrix with all elements equal to π is used.
            flagged_layers (Optional[List[int]]): A list of composite layer numbers (1-indexed) for which the extra rotation
                (in even layers) and extra entanglement (E_extra) are applied. For even layers in this list,
                the gate sequence becomes R_y followed by R_x. If None, no layers are flagged by default.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers

        # Initialize the scaling matrix (βₗ,q) if not provided; shape should be (layers, n_qubits)
        if scaling_matrix is None:
            self.scaling_matrix = np.full((layers, n_qubits), np.pi)
        else:
            if scaling_matrix.shape != (layers, n_qubits):
                raise ValueError(f"scaling_matrix must have shape ({layers}, {n_qubits})")
            self.scaling_matrix = scaling_matrix

        # Set flagged layers for extra operations (only even layers can be flagged)
        if flagged_layers is None:
            self.flagged_layers = []
        else:
            # Ensure flagged_layers are within 1 and layers
            for l in flagged_layers:
                if l < 1 or l > layers:
                    raise ValueError(f"Flagged layer {l} is out of valid range 1 to {layers}")
            self.flagged_layers = flagged_layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input vector x is expected to have length layers * n_qubits (i.e., 80 for default parameters).
        For each layer l (1-indexed), the corresponding 10 features are mapped to the 10 qubits as follows:
          - If l is odd: apply R_z rotations with angle = βₗ,q * x_element.
          - If l is even:
                * If the layer is flagged (i.e., l is in self.flagged_layers):
                      apply R_y followed by R_x on each qubit with angle = βₗ,q * x_element.
                * Otherwise, apply only an R_x rotation with angle = βₗ,q * x_element.
        After the rotation block for each layer, an entanglement block E^(l) is applied. This block always comprises:
          - E_local: a ring of CZ gates connecting adjacent qubits,
          - E_hybrid: CZ gates connecting each qubit with its (q+5) mod n_qubits partner.
        Additionally, if the layer is flagged, an extra entanglement E_extra (CZ gates connecting qubits with (q+3) mod n_qubits)
        is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * n_qubits,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector does not have the expected length.
        """
        expected_length = self.layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each layer sequentially
        for layer in range(self.layers):
            base_index = layer * self.n_qubits
            layer_number = layer + 1  # Convert to 1-indexed layer number
            is_flagged = (layer_number in self.flagged_layers)

            # For each qubit in this layer
            for q in range(self.n_qubits):
                angle = self.scaling_matrix[layer, q] * float(x[base_index + q])
                if layer_number % 2 == 1:
                    # Odd layers: use R_z rotation
                    qml.RZ(phi=angle, wires=[q])
                else:
                    # Even layers: if flagged, apply R_y then R_x; otherwise, only R_x
                    if is_flagged:
                        qml.RY(phi=angle, wires=[q])
                        qml.RX(phi=angle, wires=[q])
                    else:
                        qml.RX(phi=angle, wires=[q])

            # Apply the entanglement block for this layer
            self._apply_entanglement(is_flagged)

    def _apply_entanglement(self, flagged: bool) -> None:
        """
        Apply the entanglement block for the current layer.
        The basic entanglement block consists of:
          • E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
          • E_hybrid: CZ gates connecting each qubit with its (q+5) mod n_qubits partner.
        If flagged is True, an additional entanglement component E_extra is applied, which adds CZ gates
        connecting qubits with (q+3) mod n_qubits.
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()
        if flagged:
            self._apply_extra_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a ring of CZ gates connecting adjacent qubits (with a wrap-around from the last to the first qubit).
        """
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply hybrid entanglement by connecting each qubit with its partner at (q + 5) mod n_qubits.
        """
        half = self.n_qubits // 2
        for q in range(half):
            partner = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, partner])

    def _apply_extra_entanglement(self) -> None:
        """
        Apply extra entanglement by connecting qubits with (q + 3) mod n_qubits.
        This extra connectivity is only applied in layers flagged as highly redundant.
        """
        for q in range(self.n_qubits):
            partner = (q + 3) % self.n_qubits
            if partner > q:
                qml.CZ(wires=[q, partner])
