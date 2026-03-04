import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class AdaptiveScalingWithDiversifiedRotationsFeatureMap(BaseFeatureMap):
    """
    Enhanced Composite Re-uploading with Augmented Rotation and Adaptive Scaling

    This feature map encodes an 80-dimensional, PCA-reduced feature vector into a 10-qubit state across 4 composite layers.
    The 80 robustly normalized features are divided into 4 composite layers (each with 20 features), and each composite layer
    is further split into two sublayers:
      • Sublayer 1: Uses 10 features to encode information via R_z rotations on each qubit. In composite layer 2, an augmented
        rotation is applied by following the R_z gate with an R_y gate, both parameterized by a layer-specific adaptive
        scaling constant α₂ (instead of fixed π).
      • Sublayer 2: Uses the remaining 10 features to encode information via R_x rotations on each qubit (with fixed π scaling).
    After each sublayer, an entanglement block is applied that combines:
      - E_local: A ring of CZ gates connecting adjacent qubits (with wrap-around), and
      - E_hybrid: CZ gates connecting each qubit with its partner (q+5 mod 10).
    In composite layer 2, an extra entanglement stage E_extra (CZ gates connecting qubits with (q+4) mod 10) is also applied.
    Finally, a global entanglement operator E_global is applied to consolidate inter-layer correlations.

    Expected input dimension: 80 (for 10 qubits and 4 composite layers).
    """

    def __init__(self, n_qubits: int = 10, composite_layers: int = 4, scaling_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Adaptive Scaling with Diversified Rotations Feature Map.

        Args:
            n_qubits (int): Number of qubits in the circuit (default 10).
            composite_layers (int): Number of composite layers (each processing 20 features); default is 4 (for 80 features).
            scaling_list (Optional[List[float]]): List of layer-specific scaling constants [α₁, α₂, α₃, α₄] for the first sublayer
                rotations. For layers other than composite layer 2, a fixed π scaling is assumed. For composite layer 2 (the
                second layer, index 1 in 0-indexing), the adaptive scaling constant α₂ is used. If not provided, defaults to
                [π, π, π, π].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.composite_layers = composite_layers
        if scaling_list is None:
            self.scaling_list = [np.pi] * composite_layers
        else:
            if len(scaling_list) != composite_layers:
                raise ValueError(f"scaling_list must have length equal to composite_layers ({composite_layers})")
            self.scaling_list = scaling_list

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the feature map.

        The input vector x must have a length of composite_layers * 20 (i.e., 80 for default settings).
        For each composite layer l (1-indexed):
          • Sublayer 1 uses features x[20*(l-1)] to x[20*(l-1)+9]:
              - For composite layers other than 2, apply R_z rotations with angle = π * feature.
              - For composite layer 2, apply augmented rotations: first R_z then R_y, both with angle = α₂ * feature
                (where α₂ is self.scaling_list[1]).
          • An entanglement block E is applied after Sublayer 1, where for composite layer 2 the block includes extra
            CZ gates (E_extra) in addition to the standard local and hybrid connectivity.
          • Sublayer 2 uses features x[20*(l-1)+10] to x[20*l-1] to apply R_x rotations with angle = π * feature.
          • The same entanglement block E is applied after Sublayer 2.
        Finally, a global entanglement operator E_global is applied to consolidate correlations across layers.

        Args:
            x (np.ndarray): Input feature vector of shape (composite_layers * 20,). For default settings, shape (80,).

        Raises:
            ValueError: If x does not have the expected length.
        """
        expected_length = self.composite_layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer
        for layer in range(self.composite_layers):
            base = layer * 20

            # Sublayer 1: Encode first 10 features
            # For composite layer 2 (1-indexed) i.e., layer index 1 in 0-indexing, use augmented rotation
            if layer == 1:
                adaptive_scale = self.scaling_list[layer]
                for q in range(self.n_qubits):
                    angle = adaptive_scale * float(x[base + q])
                    qml.RZ(phi=angle, wires=[q])
                    qml.RY(phi=angle, wires=[q])
            else:
                for q in range(self.n_qubits):
                    angle = np.pi * float(x[base + q])
                    qml.RZ(phi=angle, wires=[q])

            # Apply entanglement block after Sublayer 1
            if layer == 1:
                self._apply_entanglement(flagged=True)
            else:
                self._apply_entanglement(flagged=False)

            # Sublayer 2: Encode next 10 features using R_x rotations (always with π scaling)
            for q in range(self.n_qubits):
                angle = np.pi * float(x[base + 10 + q])
                qml.RX(phi=angle, wires=[q])

            # Apply entanglement block after Sublayer 2
            if layer == 1:
                self._apply_entanglement(flagged=True)
            else:
                self._apply_entanglement(flagged=False)

        # Apply the final global entanglement operator
        self._apply_global_entanglement()

    def _apply_entanglement(self, flagged: bool = False) -> None:
        """
        Apply the entanglement block E = E_local * E_hybrid, and if flagged (composite layer 2), also include E_extra.
        
        E_local: A ring of CZ gates between adjacent qubits (with wrap-around).
        E_hybrid: CZ gates connecting qubit q with (q+5) mod n_qubits.
        E_extra: Additional CZ gates connecting qubits q with (q+4) mod n_qubits (applied only if flagged).
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()
        if flagged:
            self._apply_extra_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a local ring of CZ gates connecting adjacent qubits (with wrap-around).
        """
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply hybrid entanglement by connecting each qubit with its partner (q + 5) mod n_qubits.
        """
        half = self.n_qubits // 2
        for q in range(half):
            partner = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, partner])

    def _apply_extra_entanglement(self) -> None:
        """
        Apply extra entanglement by connecting qubits with (q + 4) mod n_qubits (to enhance global mixing),
        used only in flagged composite layers.
        """
        for q in range(self.n_qubits):
            partner = (q + 4) % self.n_qubits
            if partner > q:
                qml.CZ(wires=[q, partner])

    def _apply_global_entanglement(self) -> None:
        """
        Apply a global entanglement operator E_global that consolidates the local operations across composite layers.
        Here implemented as an all-to-all CZ connectivity among the qubits.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
