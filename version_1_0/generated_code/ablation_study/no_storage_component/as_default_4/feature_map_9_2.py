import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class SequentialCompositeReuploadingWithGlobalAllToAllMixingAndOffsetAdaptiveScaling(BaseFeatureMap):
    """
    Sequential Composite Re-uploading with Global All-to-All Mixing and Offset Adaptive Scaling

    This feature map embeds an 80-dimensional robustly normalized PCA feature vector into a 10-qubit quantum state.
    The 80 features are partitioned into 4 composite layers (each containing 20 features) using advanced
    clustering based on variance, mutual information, skewness, and kurtosis. Within each composite layer, the
    20 features are sequentially re-uploaded via two sublayers:
      • Sublayer 1: The first 10 features are encoded via R_z rotations, with rotation angles computed as
        (αₗ + δₗ) * feature, where αₗ is the layer-specific scaling constant (derived from PCA eigenvalues
        and normalized by the maximum absolute eigenvalue of that layer) and δₗ is an adaptive offset computed
        from intra-layer statistics.
      • Sublayer 2: The next 10 features are encoded via R_x rotations using the same scaled angles.

    After each sublayer, a fixed entanglement block is applied that consists of:
      - E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around),
      - E_hybrid: CZ gates connecting each qubit with its (q+5) mod 10 partner.

    Finally, a global all-to-all CZ entanglement operator is applied to intermix the quantum states across layers.

    The overall circuit is defined as:
      Φ(x) = E_global-all ∏ₗ₌₁⁴ { E^(l)[ ⨂₍q₌₁₎¹⁰ U^(l)₂,q ]  E^(l)[ ⨂₍q₌₁₎¹⁰ U^(l)₁,q ] } |0⟩^(⊗10),
    where for composite layer l (1-indexed):
      U^(l)₁,q = R_z((αₗ + δₗ) * x_{20(l-1)+q}),
      U^(l)₂,q = R_x((αₗ + δₗ) * x_{20(l-1)+10+q}),
    and
      E^(l) = E_local · E_hybrid,
      E_global-all = global all-to-all CZ entanglement.

    Default parameters assume a 10-qubit simulator, 4 composite layers (80 features total), a default scaling constant of
    π for each layer if not provided, and a default offset of 0.1 per layer.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, 
                 scaling_list: Optional[List[float]] = None, 
                 offset_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Sequential Composite Re-uploading with Global All-to-All Mixing and Offset Adaptive Scaling feature map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of composite layers; each layer encodes 20 features. Default is 4.
            scaling_list (Optional[List[float]]): A list of layer-specific scaling constants [α₁, ..., αₗ].
                If None, defaults to [π, π, ..., π] (length = layers).
            offset_list (Optional[List[float]]): A list of adaptive offset values [δ₁, ..., δₗ] for each layer.
                If None, defaults to [0.1, 0.1, ..., 0.1] (length = layers).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        
        if scaling_list is None:
            self.scaling_list = [np.pi] * layers
        else:
            if len(scaling_list) != layers:
                raise ValueError(f"scaling_list must have length equal to layers ({layers})")
            self.scaling_list = scaling_list

        if offset_list is None:
            self.offset_list = [0.1] * layers
        else:
            if len(offset_list) != layers:
                raise ValueError(f"offset_list must have length equal to layers ({layers})")
            self.offset_list = offset_list

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input vector x is expected to have length (layers * 20) (i.e., 80 for default settings).
        For each composite layer l (1-indexed), the first 10 features are encoded using R_z rotations (sublayer 1)
        and the next 10 are encoded using R_x rotations (sublayer 2), with rotation angles computed as
          (αₗ + δₗ) * feature.
        After each sublayer, an entanglement block (E_local · E_hybrid) is applied.
        Finally, a global all-to-all CZ entanglement operator is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * 20,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        for layer in range(self.layers):
            base_index = layer * 20
            # Compute the effective scaling constant for this layer: (αₗ + δₗ)
            effective_scaling = self.scaling_list[layer] + self.offset_list[layer]
            
            # Sublayer 1: Encode first 10 features using R_z rotations
            for q in range(self.n_qubits):
                angle = effective_scaling * float(x[base_index + q])
                qml.RZ(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 1
            self._apply_entanglement_block()

            # Sublayer 2: Encode next 10 features using R_x rotations
            for q in range(self.n_qubits):
                angle = effective_scaling * float(x[base_index + 10 + q])
                qml.RX(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 2
            self._apply_entanglement_block()

        # Apply global all-to-all entanglement operator
        self._apply_global_entanglement()

    def _apply_entanglement_block(self) -> None:
        """
        Apply the entanglement block E^(l) = E_local · E_hybrid for the current layer.

        E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around).
        E_hybrid: CZ gates connecting each qubit with its partner at (q+5) mod n_qubits.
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

    def _apply_global_entanglement(self) -> None:
        """
        Apply a global all-to-all entanglement operator that interconnects all qubits via CZ gates.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
