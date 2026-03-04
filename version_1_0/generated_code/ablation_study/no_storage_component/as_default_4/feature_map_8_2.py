import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class CompositeDualSublayerReuploadingWithUniformAdaptiveScaling(BaseFeatureMap):
    """
    Composite Dual-Sublayer Re-uploading with Uniform Adaptive Scaling

    This feature map embeds an 80-dimensional, robustly normalized PCA feature vector into a 10-qubit quantum state.
    The 80 features are partitioned into 4 composite layers (each with 20 features) using advanced clustering techniques
    that leverage variance, mutual information, skewness, and kurtosis. Within each composite layer, the first 10
    features (sublayer 1) are encoded via R_z rotations and the next 10 features (sublayer 2) via R_x rotations.
    Each sublayer applies a uniform, layer-specific scaling constant αₗ (derived from aggregated PCA eigenvalues
    and normalized by the maximum absolute eigenvalue, with optional regularization) to control the rotation angles:
        - U^(l)_{1,q} = R_z(αₗ * x_{20(l-1)+q})
        - U^(l)_{2,q} = R_x(αₗ * x_{20(l-1)+10+q})
    After each sublayer, a fixed entanglement block E^(l) is applied, which comprises:
        • E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
        • E_hybrid: CZ gates connecting qubit q with its partner at (q+5) mod 10.
    Finally, a global entanglement operator E_global is applied to intermix the quantum states across composite layers.

    The overall circuit is defined as:
        Φ(x) = E_global ∏_{l=1}^{4} { E^(l)[ ⨂_{q=1}^{10} U^(l)_{2,q} ]  E^(l)[ ⨂_{q=1}^{10} U^(l)_{1,q} ] } |0⟩^(⊗10)

    Default parameters assume a 10-qubit simulator, 4 composite layers (80 features total), and a default scaling constant
    of π for each layer if not explicitly provided.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 4, scaling_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Composite Dual-Sublayer Re-uploading Feature Map with Uniform Adaptive Scaling.

        Args:
            n_qubits (int): Number of qubits in the circuit. Default is 10.
            layers (int): Number of composite layers; each layer encodes 20 features (10 for each sublayer). Default is 4.
            scaling_list (Optional[List[float]]): A list of scaling constants [α₁, α₂, α₃, α₄] for each composite layer.
                If None, each αₗ is set to π by default.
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
        Construct the quantum circuit for the Composite Dual-Sublayer Re-uploading Feature Map with Uniform Adaptive Scaling.

        The input vector x is expected to have a shape of (layers * 20,), i.e. (80,) for the default settings.
        For each composite layer l (1-indexed):
          • Sublayer 1 uses the first 10 features: for each qubit q, apply R_z with angle = αₗ * x_{20(l-1)+q}.
          • Apply an entanglement block E^(l) (local plus hybrid connectivity).
          • Sublayer 2 uses the next 10 features: for each qubit q, apply R_x with angle = αₗ * x_{20(l-1)+10+q}.
          • Apply the same entanglement block E^(l).
        After all composite layers are processed, a final global entanglement operator E_global is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (layers * 20,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer
        for layer in range(self.layers):
            base_index = layer * 20
            alpha = self.scaling_list[layer]

            # Sublayer 1: Apply R_z rotations to encode the first 10 features
            for q in range(self.n_qubits):
                angle = alpha * float(x[base_index + q])
                qml.RZ(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 1
            self._apply_entanglement()

            # Sublayer 2: Apply R_x rotations to encode the next 10 features
            for q in range(self.n_qubits):
                angle = alpha * float(x[base_index + 10 + q])
                qml.RX(phi=angle, wires=[q])
            # Apply entanglement block after Sublayer 2
            self._apply_entanglement()

        # Apply final global entanglement to consolidate the multi-layer encoding
        self._apply_global_entanglement()

    def _apply_entanglement(self) -> None:
        """
        Apply the entanglement block E^(l), consisting of:
          - E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
          - E_hybrid: CZ gates connecting each qubit q with its partner at (q+5) mod n_qubits.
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
        Apply a global entanglement operator E_global, which interconnects all qubits with an all-to-all CZ gate structure.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
