import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class AdaptiveCompositeReuploadingWithExtendedHybridEntanglement(BaseFeatureMap):
    """
    Adaptive Composite Re-uploading with Extended Hybrid Entanglement

    This feature map implements a fixed, non-trainable quantum embedding for an 80-dimensional PCA-reduced
    and robustly normalized feature vector. The 80 features are organized into 4 composite layers (each with 20 features).
    Each composite layer is divided into two sequential sublayers:
      • Sublayer 1 encodes the first 10 features using R_z rotations. For composite layer 2 (i.e. when l = 2
        in 1-indexing), an augmented rotation is applied: each qubit undergoes an R_z rotation followed by an R_y rotation,
        with the rotation angles computed as αₗ · x, where αₗ is a layer-specific adaptive scaling constant (derived from PCA eigenvalues
        and normalized by explained variance ratios).
      • Sublayer 2 encodes the remaining 10 features using R_x rotations (with angle = αₗ · x).
    After each sublayer, an entanglement block E^(l) is applied. This block is composed of:
      - E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
      - E_hybrid: CZ gates connecting qubits q with (q+5) mod n_qubits,
      - E_extra: (optionally) CZ gates connecting qubits q with (q+3) mod n_qubits, activated for composite layers
        that meet redundancy criteria (as determined externally via robust statistics).
    Finally, a global entanglement operator E_global is applied to fully integrate the multi-layer encoding.

    The overall circuit is given by:
      Φ(x) = E_global ∏_{l=1}^{4} { E^(l)[ ⊗_{q=1}^{10} ( U^(l)_{2,q}  U^(l)_{1,q} ) ] } |0>^(⊗10),
    where for composite layer l (1-indexed):
      U^(l)_{1,q} =
          R_z(αₗ · x_{20(l-1)+q}),                          if l ≠ 2,
          R_y(α₂ · x_{20+q}) R_z(α₂ · x_{20+q}),               if l = 2,
      U^(l)_{2,q} = R_x(αₗ · x_{20(l-1)+10+q}).
    The entanglement operator for layer l is defined as
      E^(l) = E_local · E_hybrid · Ẽ^(l)_extra,
    where Ẽ^(l)_extra is set to E_extra (CZ gates connecting qubits q and (q+3) mod n_qubits)
    if layer l is flagged as highly redundant, and is the identity otherwise.

    Default parameters assume 10 qubits, 4 composite layers (80 features total), a default scaling constant of π
    for each layer (if not overridden), and by default composite layer 2 is flagged for augmented rotation
    and extra entanglement (i.e. redundant).
    """

    def __init__(self, n_qubits: int = 10, composite_layers: int = 4,
                 scaling_list: Optional[List[float]] = None,
                 redundant_layers: Optional[List[int]] = None) -> None:
        """
        Initialize the Adaptive Composite Re-uploading with Extended Hybrid Entanglement feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit. Default is 10.
            composite_layers (int): Number of composite layers; each layer processes 20 features. Default is 4.
            scaling_list (Optional[List[float]]): List of layer-specific scaling constants [α₁, α₂, ..., α₄].
                For layers not flagged for adaptive scaling, a fixed π scaling is assumed. If None, defaults to [π, π, π, π].
            redundant_layers (Optional[List[int]]): List of composite layer numbers (1-indexed) that are deemed highly
                redundant and require extra entanglement (E_extra). If None, defaults to [2].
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

        if redundant_layers is None:
            # By default, flag composite layer 2 (i.e. layer number 2) for extra entanglement
            self.redundant_layers = [2]
        else:
            self.redundant_layers = redundant_layers

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the Adaptive Composite Re-uploading with Extended Hybrid Entanglement feature map.

        The input vector x must have length composite_layers * 20 (i.e., 80 for default settings).
        For each composite layer l (1-indexed):
          Sublayer 1 (features indices 20*(l-1) to 20*(l-1)+9):
            - For l == 2, apply augmented rotation: for each qubit q, use angle = α₂ * x and apply R_z followed by R_y.
            - For other layers, apply R_z rotations with angle = αₗ * x.
          An entanglement block E^(l) is applied after Sublayer 1.
          Sublayer 2 (features indices 20*(l-1)+10 to 20*l - 1):
            - Apply R_x rotations with angle = αₗ * x for each qubit.
          An entanglement block E^(l) is applied after Sublayer 2.
        After processing all composite layers, a final global entanglement operator E_global is applied.

        Args:
            x (np.ndarray): Input feature vector of shape (composite_layers * 20,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.composite_layers * 20
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each composite layer
        for layer in range(self.composite_layers):
            base = layer * 20
            # Determine the layer-specific scaling constant
            alpha = self.scaling_list[layer]
            layer_number = layer + 1  # 1-indexed composite layer number
            # Check if this layer is flagged as redundant
            flagged = (layer_number in self.redundant_layers)

            # Sublayer 1: use first 10 features
            if layer_number == 2:
                # For composite layer 2 use augmented rotation: R_z followed by R_y
                for q in range(self.n_qubits):
                    angle = alpha * float(x[base + q])
                    qml.RZ(phi=angle, wires=[q])
                    qml.RY(phi=angle, wires=[q])
            else:
                # For other layers, apply standard R_z rotation
                for q in range(self.n_qubits):
                    angle = alpha * float(x[base + q])
                    qml.RZ(phi=angle, wires=[q])

            # Apply entanglement block after Sublayer 1
            self._apply_entanglement(flagged)

            # Sublayer 2: use next 10 features with R_x rotation
            for q in range(self.n_qubits):
                angle = alpha * float(x[base + 10 + q])
                qml.RX(phi=angle, wires=[q])

            # Apply entanglement block after Sublayer 2
            self._apply_entanglement(flagged)

        # Apply final global entanglement to integrate features across composite layers
        self._apply_global_entanglement()

    def _apply_entanglement(self, flagged: bool) -> None:
        """
        Apply the entanglement block E^(l) = E_local * E_hybrid * Ẽ_extra, where Ẽ_extra is applied only if flagged is True.

        E_local: Ring of CZ gates connecting adjacent qubits (with wrap-around).
        E_hybrid: CZ gates connecting each qubit with its partner (q + 5 mod n_qubits).
        E_extra: Extra CZ gates connecting qubits with (q + 3 mod n_qubits), applied if flagged is True.
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()
        if flagged:
            self._apply_extra_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a ring of CZ gates connecting adjacent qubits (with wrap-around).
        """
        for q in range(self.n_qubits - 1):
            qml.CZ(wires=[q, q + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply hybrid entanglement by connecting each qubit with its partner: (q + 5) mod n_qubits.
        """
        half = self.n_qubits // 2
        for q in range(half):
            partner = (q + 5) % self.n_qubits
            qml.CZ(wires=[q, partner])

    def _apply_extra_entanglement(self) -> None:
        """
        Apply extra entanglement by connecting qubits with (q + 3) mod n_qubits.
        This extra entanglement is activated for composite layers that are flagged as highly redundant.
        """
        for q in range(self.n_qubits):
            partner = (q + 3) % self.n_qubits
            # To avoid duplicate symmetric gates, ensure we apply only once
            if partner > q:
                qml.CZ(wires=[q, partner])

    def _apply_global_entanglement(self) -> None:
        """
        Apply a global entanglement operator that interconnects all qubits via an all-to-all CZ gate structure.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
