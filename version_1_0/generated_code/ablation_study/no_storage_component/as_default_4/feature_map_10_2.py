import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class CompositeReuploadingWithSimplifiedFixedScalingAndStandardEntanglement(BaseFeatureMap):
    """
    Composite Re-uploading with Simplified Fixed Scaling and Standard Entanglement

    This feature map encodes an 80-dimensional, robustly normalized PCA feature vector into a 10-qubit quantum state.
    The 80 features are partitioned into 4 composite layers (each with 20 features) using advanced multi-statistical
    clustering techniques that leverage variance, mutual information, skewness, and kurtosis. In each composite layer:
      • Sublayer 1 encodes the first 10 features via R_z rotations on the 10 qubits, with rotation angles given by
        αₗ × feature, where αₗ is a layer-specific scaling constant (derived from PCA eigenvalues and normalized
        relative to the maximum eigenvalue).
      • Sublayer 2 encodes the next 10 features via R_x rotations on the 10 qubits, using the same scaling.
    After each sublayer, a fixed entanglement block is applied, consisting of:
      - E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around), and
      - E_hybrid: CZ gates connecting each qubit with its partner at (q+5) mod 10.
    The overall circuit is constructed as:
      Φ(x) = ∏ₗ₌₁⁴ { E^(l)[ ⨂₍q₌₁₎¹⁰ U^(l)₂,q ]  E^(l)[ ⨂₍q₌₁₎¹⁰ U^(l)₁,q ] } |0⟩^(⊗10),
    where:
      U^(l)₁,q = R_z(αₗ × x_{20(l-1)+q}),
      U^(l)₂,q = R_x(αₗ × x_{20(l-1)+10+q}),
      E^(l) = E_local ⋅ E_hybrid.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, scaling_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Composite Re-uploading with Simplified Fixed Scaling and Standard Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of composite layers; each layer encodes 20 features (10 per sublayer).
                          Default is 4 (for 80 features total).
            scaling_list (Optional[List[float]]): A list of layer-specific scaling constants [α₁, ..., α₄].
                If None, each αₗ is set to π by default.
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

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the feature map.

        The input vector x must have shape (layers * 20,). For the default settings, x should be of shape (80,).
        For each composite layer l (1-indexed):
          - Sublayer 1: For each qubit q (0-indexed), apply R_z with angle = αₗ × x[20(l-1) + q].
          - Apply the entanglement block E^(l) = E_local ⋅ E_hybrid.
          - Sublayer 2: For each qubit q, apply R_x with angle = αₗ × x[20(l-1) + 10 + q].
          - Apply the entanglement block E^(l) again.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * 20,). For default settings, (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        for layer in range(self.layers):
            base_index = layer * 20
            alpha = self.scaling_list[layer]
            # Sublayer 1: R_z rotations
            for q in range(self.n_qubits):
                angle = alpha * float(x[base_index + q])
                qml.RZ(phi=angle, wires=[q])
            # Apply entanglement block
            self._apply_entanglement()
            # Sublayer 2: R_x rotations
            for q in range(self.n_qubits):
                angle = alpha * float(x[base_index + 10 + q])
                qml.RX(phi=angle, wires=[q])
            # Apply entanglement block
            self._apply_entanglement()

    def _apply_entanglement(self) -> None:
        """
        Apply the entanglement block E^(l) = E_local ⋅ E_hybrid.

        E_local: Ring of CZ gates connecting adjacent qubits (with wrap-around).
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
