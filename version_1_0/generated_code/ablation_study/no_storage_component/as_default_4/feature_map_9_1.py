import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class CompositeReuploadingWithConditionalExtraEntanglementAndOffsetScaling(BaseFeatureMap):
    """
    Composite Re-uploading with Conditional Extra Entanglement and Offset Scaling

    This feature map encodes an 80-dimensional input (robustly normalized PCA features) into a 10-qubit state
    by partitioning the features into 4 composite layers (each with 20 features). Within each composite layer,
    the 20 features are divided into two sequential sublayers:
      - Sublayer 1 encodes the first 10 features via R_z rotations.
      - Sublayer 2 encodes the next 10 features via R_x rotations.

    The rotation angles for each qubit in a given composite layer l (with 1-indexing) are computed as:
         effective_angle = (αₗ + δ) × feature
    where αₗ is the layer-specific scaling constant (derived from PCA eigenvalues and normalized by the maximum
    absolute eigenvalue of that layer) and δ is a small non-negative offset (to avoid negligible rotations
    in low-variance segments).

    After each sublayer, an entanglement block E^(l) is applied. This block always consists of:
      • E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
      • E_hybrid: CZ gates connecting qubits with their partner at (q+5) mod 10.
    Additionally, for composite layers flagged for high redundancy, an extra entanglement block E_extra is applied
    (using CZ gates connecting qubits with (q+3) mod 10). If the layer is not flagged, no extra entanglement is added.

    Finally, a global entanglement operator E_global is applied to mix the state across the layers.

    Overall, the circuit is constructed as:
      Φ(x) = E_global ∏ₗ₌₁⁴ { E^(l)[ ⨂₍q₌₁₎¹⁰ U^(l)₂,q ]  E^(l)[ ⨂₍q₌₁₎¹⁰ U^(l)₁,q ] } |0⟩^(⊗10),
    with
      U^(l)₁,q = R_z((αₗ+δ) × x_{20(l-1)+q}),
      U^(l)₂,q = R_x((αₗ+δ) × x_{20(l-1)+10+q}),
    and
      E^(l) = E_local · E_hybrid · (E_extra if layer l is flagged for high redundancy, else I).

    Default parameters assume a 10-qubit simulator, 4 composite layers (80 features total), a default scaling constant
    of π for each layer (if not provided), a default offset δ of 0.1, and by default no composite layer is flagged
    (flagged_layers = []).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, 
                 scaling_list: Optional[List[float]] = None, 
                 offset: float = 0.1, 
                 flagged_layers: Optional[List[int]] = None) -> None:
        """
        Initialize the Composite Re-uploading with Conditional Extra Entanglement and Offset Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of composite layers; each layer encodes 20 features. Default is 4.
            scaling_list (Optional[List[float]]): List of scaling constants [α₁, ..., α₄] for each composite layer.
                If None, each layer uses π by default.
            offset (float): A small positive offset δ added to each layer's scaling constant. Default is 0.1.
            flagged_layers (Optional[List[int]]): List of composite layer numbers (1-indexed) flagged for high redundancy
                (and thus extra entanglement). If None, defaults to an empty list.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.offset = offset

        if scaling_list is None:
            self.scaling_list = [np.pi] * layers
        else:
            if len(scaling_list) != layers:
                raise ValueError(f"scaling_list must have length equal to the number of layers ({layers})")
            self.scaling_list = scaling_list

        if flagged_layers is None:
            self.flagged_layers = []
        else:
            # Ensure flagged_layers are in the valid 1-indexed range
            for l in flagged_layers:
                if l < 1 or l > layers:
                    raise ValueError(f"Flagged layer {l} is out of valid range 1 to {layers}")
            self.flagged_layers = flagged_layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input vector x must have length (layers * 20) (i.e., 80 for default settings), where each composite
        layer l (1-indexed) uses:
          - Features x[20(l-1) + 1] to x[20(l-1) + 10] for sublayer 1 (R_z rotations), and
          - Features x[20(l-1) + 11] to x[20l] for sublayer 2 (R_x rotations).
        In each sublayer, the rotation angle for qubit q is computed as:
            angle = (αₗ + δ) × x_{index}
        After each sublayer, an entanglement block is applied. For composite layers flagged for high redundancy
        (i.e., if (l) is in flagged_layers), an extra entanglement block is added.
        Finally, a global entanglement operator is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * 20,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector does not have the expected length.
        """
        expected_length = self.layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer (1-indexed for clarity)
        for layer in range(self.layers):
            base_index = layer * 20
            # Compute the effective scaling constant for this layer: (αₗ + δ)
            effective_scaling = self.scaling_list[layer] + self.offset
            layer_number = layer + 1  # Convert to 1-indexed numbering
            # Flag if this composite layer is flagged for high redundancy
            is_flagged = (layer_number in self.flagged_layers)

            # Sublayer 1: Apply R_z rotations for the first 10 features
            for q in range(self.n_qubits):
                angle = effective_scaling * float(x[base_index + q])
                qml.RZ(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 1
            self._apply_entanglement(is_flagged)

            # Sublayer 2: Apply R_x rotations for the next 10 features
            for q in range(self.n_qubits):
                angle = effective_scaling * float(x[base_index + 10 + q])
                qml.RX(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 2
            self._apply_entanglement(is_flagged)

        # Apply final global entanglement to fully intermix the encoded state
        self._apply_global_entanglement()

    def _apply_entanglement(self, flagged: bool) -> None:
        """
        Apply the entanglement block for a composite layer.
        The entanglement block consists of:
          • E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
          • E_hybrid: CZ gates connecting each qubit with its partner at (q+5) mod n_qubits.
        If flagged is True, an extra entanglement component is also applied:
          • E_extra: CZ gates connecting qubits with (q+3) mod n_qubits.
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()
        if flagged:
            self._apply_extra_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply E_local: a ring of CZ gates connecting adjacent qubits with wrap-around.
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
        Apply E_extra: CZ gates connecting qubits with (q+3) mod n_qubits to enhance global mixing.
        """
        for q in range(self.n_qubits):
            partner = (q + 3) % self.n_qubits
            # To prevent duplicate symmetric gate applications, only apply if partner > q
            if partner > q:
                qml.CZ(wires=[q, partner])

    def _apply_global_entanglement(self) -> None:
        """
        Apply a global entanglement operator E_global that interconnects all qubits via an all-to-all CZ
        gate structure.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
