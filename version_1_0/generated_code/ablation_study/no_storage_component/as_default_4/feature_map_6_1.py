import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import Optional, List


class AdaptiveScalingWithDiversifiedRotationsFeatureMap(BaseFeatureMap):
    """
    Adaptive Scaling with Diversified Rotations Feature Map

    This feature map encodes an 80-dimensional feature vector (assumed to be PCA-reduced,
    normalized, and reordered via a composite statistical strategy) into a 10-qubit quantum state
    across 8 sequential layers. Each layer processes 10 features using a fixed layer-specific scaling
    constant αₗ (typically derived from robust PCA eigenvalues). 

    For each layer l (with one-indexing, l = 1,...,8):
      - If the layer is not flagged as moderately redundant (i.e., l ∉ {3,5}):
          • For odd layers: apply R_z(αₗ * x) on each qubit.
          • For even layers: apply R_x(αₗ * x) on each qubit.
      - For flagged layers (l ∈ {3,5}):
          • For odd layers: apply R_z(αₗ * x) followed by an additional R_y(αₗ * x).
          • For even layers: apply R_x(αₗ * x) followed by an additional R_y(αₗ * x).

    After the rotation stage in each layer, an entanglement block is applied. In layers not flagged as
    moderately redundant, the entanglement block consists of:
          E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around),
          E_hybrid: CZ gates connecting qubit q with (q+5) mod n_qubits.
    In flagged layers (l ∈ {3,5}), an extra entanglement stage E_extra is added, which applies additional
    CZ gates connecting qubit q with (q+4) mod n_qubits.

    The overall circuit is given by:
      Φ(x) = ∏ₗ₌₁⁸ [ E^(l)( ⨂₍q₌₁₎¹⁰ Uₗ,q ) ] |0⟩^(⊗10),
    where
      Uₗ,q =
         R_z(αₗ * x_{10(l-1)+q})             for l ∉ {3,5} and l odd,
         R_x(αₗ * x_{10(l-1)+q})             for l ∉ {3,5} and l even,
         R_y(αₗ * x_{10(l-1)+q}) R_z(αₗ * x_{10(l-1)+q})  for l ∈ {3,5} and l odd,
         R_y(αₗ * x_{10(l-1)+q}) R_x(αₗ * x_{10(l-1)+q})  for l ∈ {3,5} and l even,
    and the entanglement operators are defined as:
         E^(l) = E_local · E_hybrid               for l ∉ {3,5},
         E^(l) = E_local · E_hybrid · E_extra       for l ∈ {3,5},
    with E_local as a ring of CZ gates connecting adjacent qubits, E_hybrid connecting qubits with (q+5) mod 10,
    and E_extra connecting qubits with (q+4) mod 10.

    Default parameters assume a 10-qubit device (n_qubits=10), 8 layers, and a default scaling constant of π for
    each layer if not specified otherwise.
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, scaling_list: Optional[List[float]] = None) -> None:
        """
        Initialize the Adaptive Scaling with Diversified Rotations Feature Map.

        Args:
            n_qubits (int): Number of qubits to use. Default is 10.
            layers (int): Number of layers. Each layer processes n_qubits features. Default is 8 (total 80 features).
            scaling_list (Optional[List[float]]): A list of scaling constants [α₁, α₂, …, α₈] for each layer.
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
        Construct the quantum circuit for the Adaptive Scaling with Diversified Rotations Feature Map.

        The input vector x must have a length of layers * n_qubits (i.e., 80 for default settings).
        For each layer l (1-indexed), the corresponding 10 features are processed with a rotation gate(s)
        parameterized by the layer-specific scaling constant αₗ and the feature values.
        After the rotations, an entanglement block is applied, which includes extra CZ connections for layers
        3 and 5 (flagged as moderately redundant).

        Args:
            x (np.ndarray): Input feature vector of shape (layers * n_qubits,). For default settings, shape (80,).

        Raises:
            ValueError: If the input vector x does not have the expected length.
        """
        expected_length = self.layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each layer
        for layer in range(self.layers):
            base_index = layer * self.n_qubits
            alpha = self.scaling_list[layer]
            # Convert to 1-indexed layer number
            l_num = layer + 1
            # Define flagged layers (moderate redundancy) as layers 3 and 5
            flagged = (l_num == 3 or l_num == 5)
            # Determine if the current layer is odd or even (1-indexed)
            is_odd = (l_num % 2 == 1)

            for q in range(self.n_qubits):
                feature = float(x[base_index + q])
                angle = alpha * feature
                if flagged:
                    # For flagged layers, apply primary rotation then append an R_y gate
                    if is_odd:
                        # Primary rotation is R_z for odd layers
                        qml.RZ(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
                    else:
                        # Primary rotation is R_x for even layers
                        qml.RX(phi=angle, wires=[q])
                        qml.RY(phi=angle, wires=[q])
                else:
                    # For non-flagged layers, use a single rotation gate
                    if is_odd:
                        qml.RZ(phi=angle, wires=[q])
                    else:
                        qml.RX(phi=angle, wires=[q])

            # Apply the entanglement block for this layer
            if flagged:
                self._apply_local_entanglement()
                self._apply_hybrid_entanglement()
                self._apply_extra_entanglement()
            else:
                self._apply_local_entanglement()
                self._apply_hybrid_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply a ring of CZ gates connecting adjacent qubits with wrap-around.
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
        Apply extra entanglement by connecting each qubit with the qubit at (q + 4) mod n_qubits.
        This stage is used in layers flagged as moderately redundant (layers 3 and 5) to enhance global mixing.
        """
        for q in range(self.n_qubits):
            partner = (q + 4) % self.n_qubits
            # To avoid duplicate gate applications, only apply if partner > q
            if partner > q:
                qml.CZ(wires=[q, partner])
