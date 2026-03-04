import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class UniformLayerSpecificScalingReuploadingFeatureMap(BaseFeatureMap):
    """
    Uniform Layer-Specific Scaling Re-uploading Feature Map

    This feature map encodes an 80-dimensional (PCA-reduced) input that has been robustly normalized and outlier-clipped.
    The 80 features are partitioned into 8 sequential groups (layers) of 10 features each. For each group l,
    a layer-specific scaling constant αₗ is provided (typically derived from PCA eigenvalues and
    normalized by the maximum absolute eigenvalue in that group) to ensure that the rotation angles
    (αₗ × feature value) remain within a controlled range.

    Within each layer:
      - If the layer is odd (l = 1, 3, 5, 7), each qubit is rotated using an R_z gate with angle αₗ · x.
      - If the layer is even (l = 2, 4, 6, 8), each qubit is rotated using an R_x gate with angle αₗ · x.

    Following the rotation stage, a fixed entanglement block is applied which consists of:
      • E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
      • E_hybrid: CZ gates connecting each qubit with its partner at (q+5) mod 10.

    The overall circuit is given by:
      Φ(x) = ∏ₗ₌₁⁸ { E^(l)[ ⨂₍q₌₁₎¹⁰ Uₗ,q ] } |0⟩^(⊗10),
    where for each composite layer l:
      Uₗ,q =
         R_z(αₗ · x₍10(l-1)+q₎)  if l is odd,
         R_x(αₗ · x₍10(l-1)+q₎)  if l is even,
    and E^(l) = E_local · E_hybrid.

    Default parameters assume a 10-qubit simulator, 8 layers (80 features total), and a default scaling constant of π
    for each layer if not explicitly provided.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, scaling_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Uniform Layer-Specific Scaling Re-uploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of layers. Each layer encodes 10 features; default is 8 (for 80 features).
            scaling_list (Optional[List[float]]): A list of scaling constants [α₁, ..., α₈] for each layer.
                If None, each layer uses π as the scaling constant.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        if scaling_list is None:
            self.scaling_list = [np.pi] * layers
        else:
            if len(scaling_list) != layers:
                raise ValueError(f"scaling_list must have length equal to the number of layers ({layers})")
            self.scaling_list = scaling_list

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Uniform Layer-Specific Scaling Re-uploading Feature Map.

        The input vector x must have shape (layers * n_qubits,), i.e. (80,) for default parameters.
        The circuit is built layer-by-layer. For each layer l (1-indexed):
          - Extract 10 features from x corresponding to that layer.
          - Multiply each feature by the layer-specific scaling constant αₗ.
          - Apply R_z rotations in odd layers and R_x rotations in even layers.
          - After the rotations, apply an entanglement block consisting of a local ring of CZ gates and
            CZ gates connecting each qubit with its (q+5) mod n_qubits partner.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * n_qubits,). 

        Raises:
            ValueError: If the input vector does not have the expected length.
        """
        expected_length = self.layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each layer sequentially
        for layer in range(self.layers):
            base_index = layer * self.n_qubits
            alpha = self.scaling_list[layer]
            # For odd-numbered layers (1-indexed): use R_z; for even-numbered layers: use R_x
            if (layer + 1) % 2 == 1:
                for q in range(self.n_qubits):
                    angle = alpha * float(x[base_index + q])
                    qml.RZ(phi=angle, wires=[q])
            else:
                for q in range(self.n_qubits):
                    angle = alpha * float(x[base_index + q])
                    qml.RX(phi=angle, wires=[q])
            
            # Apply the entanglement block for this layer
            self._apply_entanglement()

    def _apply_entanglement(self) -> None:
        """
        Apply the entanglement block E^(l) = E_local · E_hybrid.

        E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around).
        E_hybrid: CZ gates connecting each qubit with its partner (q+5 mod n_qubits).
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a local entanglement operator: a ring of CZ gates connecting adjacent qubits with wrap-around.
        """
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply a hybrid entanglement operator: CZ gates connecting each qubit with its partner at (q+5) mod n_qubits.
        """
        half = self.n_qubits // 2
        for q in range(half):
            partner = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, partner])
