import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class CompositeReuploadingWithConditionalExtraEntanglementAndOffsetScaling(BaseFeatureMap):
    """
    Composite Re-uploading with Conditional Extra Entanglement and Offset Scaling

    This feature map encodes an 80-dimensional, robustly normalized PCA feature vector into a 10-qubit quantum state.
    The 80 features are partitioned into 4 composite layers (each with 20 features) using advanced clustering based
    on variance, mutual information, skewness, and kurtosis. In each composite layer:
      - The first sublayer encodes 10 features via R_z rotations:
            U^(l)_{1,q} = R_z((α_l + δ_l) * x_{20(l-1)+q})
      - The second sublayer encodes the next 10 features via R_x rotations:
            U^(l)_{2,q} = R_x((α_l + δ_l) * x_{20(l-1)+10+q})
    Here, α_l is the layer-specific scaling constant (derived from PCA eigenvalues) and δ_l is a small offset
    that is activated only if the variance in the layer is below a predefined threshold. In practice, δ_l is set to
    a fixed value δ for layers flagged as low-variance and 0 otherwise.

    After each sublayer, an entanglement block E^(l) is applied, which is composed of:
      • E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
      • E_hybrid: CZ gates connecting qubits with their partner at (q+5) mod 10,
      • E_extra: an additional entanglement block (CZ gates connecting qubits with (q+3) mod 10) that is
                   conditionally activated for layers flagged as highly redundant.

    The overall circuit is constructed as:
      Φ(x) = ∏ₗ₌₁⁴ { E^(l)[ ⨂ ( U^(l)_{2,q} ) ]  E^(l)[ ⨂ ( U^(l)_{1,q} ) ] } |0⟩^(⊗10),
    where for each composite layer l (1-indexed):
      If l is flagged as low-variance then δ_l = δ, otherwise δ_l = 0.
      Additionally, if layer l is flagged for high redundancy, extra entanglement (E_extra) is applied in E^(l).

    Default parameters assume a 10-qubit simulator, 4 composite layers (80 features total), a default scaling constant
    of π for each layer if not provided, a default offset δ of 0.1, and empty flag lists by default.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 4,
                 scaling_list: Optional[List[float]] = None,
                 offset: float = 0.1,
                 low_variance_layers: Optional[List[int]] = None,
                 redundant_layers: Optional[List[int]] = None) -> None:
        """
        Initialize the Composite Re-uploading with Conditional Extra Entanglement and Offset Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of composite layers; each layer encodes 20 features. Default is 4.
            scaling_list (Optional[List[float]]): List of scaling constants [α₁, ..., αₗ] for each composite layer.
                If None, each layer uses π by default.
            offset (float): The fixed offset δ to be added for layers with low variance. Default is 0.1.
            low_variance_layers (Optional[List[int]]): List of composite layer numbers (1-indexed) flagged as having
                low variance (for which δ is applied). If None, defaults to an empty list.
            redundant_layers (Optional[List[int]]): List of composite layer numbers (1-indexed) flagged as highly redundant
                (for which extra entanglement is applied). If None, defaults to an empty list.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.offset = offset

        if scaling_list is None:
            self.scaling_list = [np.pi] * layers
        else:
            if len(scaling_list) != layers:
                raise ValueError(f"scaling_list must have length equal to layers ({layers})")
            self.scaling_list = scaling_list

        if low_variance_layers is None:
            self.low_variance_layers = []
        else:
            for l in low_variance_layers:
                if l < 1 or l > layers:
                    raise ValueError(f"Low variance layer {l} is out of valid range 1 to {layers}")
            self.low_variance_layers = low_variance_layers

        if redundant_layers is None:
            self.redundant_layers = []
        else:
            for l in redundant_layers:
                if l < 1 or l > layers:
                    raise ValueError(f"Redundant layer {l} is out of valid range 1 to {layers}")
            self.redundant_layers = redundant_layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input vector x should have length (layers * 20) (i.e., 80 for default settings).
        For each composite layer l (1-indexed):
          - Sublayer 1: For q = 1,...,10, apply R_z rotation with angle = (αₗ + δₗ) * x_{20(l-1)+q},
                      where δₗ = δ if l is in low_variance_layers, else 0.
          - Apply the entanglement block E^(l), consisting of E_local, E_hybrid, and conditionally E_extra
            if l is in redundant_layers.
          - Sublayer 2: For q = 1,...,10, apply R_x rotation with angle = (αₗ + δₗ) * x_{20(l-1)+10+q}.
          - Apply the same entanglement block E^(l) again.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * 20,). For default settings, shape (80,).

        Raises:
            ValueError: If x does not have the expected length.
        """
        expected_length = self.layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        for layer in range(self.layers):
            base_index = layer * 20
            layer_number = layer + 1  # Convert to 1-indexed
            # Determine if offset δ is activated for this layer
            delta_l = self.offset if (layer_number in self.low_variance_layers) else 0
            effective_scaling = self.scaling_list[layer] + delta_l

            # Sublayer 1: Encode first 10 features using R_z rotations
            for q in range(self.n_qubits):
                angle = effective_scaling * float(x[base_index + q])
                qml.RZ(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 1
            self._apply_entanglement_block(layer_number)

            # Sublayer 2: Encode next 10 features using R_x rotations
            for q in range(self.n_qubits):
                angle = effective_scaling * float(x[base_index + 10 + q])
                qml.RX(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 2
            self._apply_entanglement_block(layer_number)

    def _apply_entanglement_block(self, layer_number: int) -> None:
        """
        Apply the entanglement block E^(l) for a composite layer.

        E^(l) = E_local · E_hybrid · \tilde{E}^{(l)}_{extra}, where \tilde{E}^{(l)}_{extra} is applied
        if the redundancy metric in layer l exceeds the threshold (i.e., if layer_number is in redundant_layers),
        and is the identity otherwise.

        E_local: Ring of CZ gates connecting adjacent qubits (with wrap-around).
        E_hybrid: CZ gates connecting each qubit with its (q+5) mod n_qubits partner.
        E_extra: CZ gates connecting qubits with (q+3) mod n_qubits.
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()
        if layer_number in self.redundant_layers:
            self._apply_extra_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply E_local: a ring of CZ gates connecting adjacent qubits, with wrap-around.
        """
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply E_hybrid: CZ gates connecting each qubit with its partner at (q+5) mod n_qubits.
        """
        half = self.n_qubits // 2
        for q in range(half):
            partner = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, partner])

    def _apply_extra_entanglement(self) -> None:
        """
        Apply E_extra: CZ gates connecting qubits with (q+3) mod n_qubits to enhance mixing in highly redundant layers.
        """
        for q in range(self.n_qubits):
            partner = (q + 3) % self.n_qubits
            if partner > q:
                qml.CZ(wires=[q, partner])
