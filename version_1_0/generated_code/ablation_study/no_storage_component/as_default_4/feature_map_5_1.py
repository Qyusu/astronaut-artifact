import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CorrelationAwareEnhancedReuploadingFeatureMap(BaseFeatureMap):
    """
    Correlation-Aware Enhanced Re-uploading Feature Map

    This feature map partitions an 80-dimensional input (reordered by combined variance and mutual correlation analysis)
    into 8 sequential layers, each receiving 10 features. In most layers, a single rotation is applied per qubit:
      - For layers other than 5: if the layer is odd (in 1-indexing) then an R_z rotation is applied, and if even then an R_x rotation is applied.
      - In layer 5, the encoding is enhanced by appending an extra R_y rotation after the standard R_z rotation, using the same feature value.

    After the rotation stage in each layer, an entanglement block is applied. For layers other than 5, the block comprises:
      - E_local: a ring of CZ gates connecting adjacent qubits, and
      - E_hybrid: CZ gates connecting each qubit with its partner (q+5 mod n_qubits).
    In layer 5, an additional entanglement stage E_extra is applied, which adds CZ gates connecting qubits with (q+4) mod n_qubits,
    further enhancing global mixing.

    The overall circuit is given by:
      Φ(x) = ∏ₗ₌₁⁸ { E^(l) [ ⨂₍q₌₁₎¹⁰ Uₗ,₍q₎ ] } |0⟩^(⊗10),
    where
      Uₗ,₍q₎ =
         R_z(π·x₍10(l-1)+q₎)                  for l ≠ 5 and l odd,
         R_x(π·x₍10(l-1)+q₎)                  for l ≠ 5 and l even,
         R_y(π·x₍40+q₎) R_z(π·x₍40+q₎)         for l = 5 (i.e., the fifth layer),
    and the entanglement blocks are defined as follows:
      E^(l) = E_local · E_hybrid    for l ≠ 5,
      E^(5) = E_local · E_hybrid · E_extra.

    Default parameters assume 10 qubits and an input vector of length 80 (8 layers × 10 features per layer).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, scaling: float = np.pi) -> None:
        """
        Initialize the Correlation-Aware Enhanced Re-uploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of layers. For an 80-dimensional input with 10 features per layer, default is 8.
            scaling (float): Fixed non-trainable scaling constant applied to feature values. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Correlation-Aware Enhanced Re-uploading Feature Map.

        The 80-dimensional input x is expected to be grouped into 8 layers (each with 10 features).
        For each layer (l = 1, 2, ..., 8):
          - If l ≠ 5:
              • For odd layers (l odd): apply R_z rotations with angle = π * x[10*(l-1)+q].
              • For even layers (l even): apply R_x rotations with angle = π * x[10*(l-1)+q].
          - If l = 5: apply a two-stage rotation for each qubit:
              • First, apply R_z with angle = π * x[40+q] (since 10*(5-1) = 40),
              • Then, apply R_y with the same angle.
        After the rotations, an entanglement block is applied in every layer:
          - For l ≠ 5, the block is E_local followed by E_hybrid.
          - For l = 5, the block is E_local, then E_hybrid, and finally E_extra.

        Args:
            x (np.ndarray): Input feature vector of shape (80,). 

        Raises:
            ValueError: If the input vector does not have the expected length.
        """
        expected_length = self.layers * self.n_qubits  # 8 * 10 = 80
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Loop over each layer (0-indexed: layer 0 corresponds to l=1, layer 7 to l=8)
        for layer in range(self.layers):
            base_index = layer * self.n_qubits
            # For layer 5 (i.e., when layer index == 4 in 0-indexing), use enhanced double rotation
            if layer == 4:
                for qubit in range(self.n_qubits):
                    angle = self.scaling * float(x[base_index + qubit])
                    # First apply R_z then R_y
                    qml.RZ(phi=angle, wires=[qubit])
                    qml.RY(phi=angle, wires=[qubit])
            else:
                # For layers other than 5, choose rotation based on layer number (1-indexed)
                # Odd layers (1-indexed): use R_z, Even layers: use R_x
                if (layer + 1) % 2 == 1:
                    rotation_gate = qml.RZ
                else:
                    rotation_gate = qml.RX

                for qubit in range(self.n_qubits):
                    angle = self.scaling * float(x[base_index + qubit])
                    rotation_gate(phi=angle, wires=[qubit])

            # Apply the entanglement block for this layer
            self._apply_entanglement(layer)

    def _apply_entanglement(self, layer: int) -> None:
        """
        Apply the entanglement block for a given layer.

        For layers other than 5 (layer index != 4), the block consists of:
            E_local: a ring of CZ gates connecting adjacent qubits,
            E_hybrid: CZ gates connecting qubit q with (q+5) mod n_qubits.

        For layer 5 (layer index == 4), an additional extra entanglement stage is applied:
            E_extra: CZ gates connecting qubit q with (q+4) mod n_qubits.

        Args:
            layer (int): The current layer index (0-indexed).
        """
        self._apply_local_entanglement()
        self._apply_hybrid_entanglement()
        if layer == 4:
            self._apply_extra_entanglement()

    def _apply_local_entanglement(self) -> None:
        """
        Apply local entanglement: a ring of CZ gates connecting adjacent qubits with wrap-around.
        """
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

    def _apply_hybrid_entanglement(self) -> None:
        """
        Apply hybrid entanglement: CZ gates connecting each qubit with its partner (q + 5) mod n_qubits.
        """
        half = self.n_qubits // 2
        for qubit in range(half):
            partner = (qubit + 5) % self.n_qubits
            qml.CZ(wires=[qubit, partner])

    def _apply_extra_entanglement(self) -> None:
        """
        Apply extra entanglement: additional CZ gates connecting qubits with (q + 4) mod n_qubits,
        applied only in layer 5 to enhance global feature mixing.
        """
        for qubit in range(self.n_qubits):
            partner = (qubit + 4) % self.n_qubits
            # To avoid duplicating symmetric gates, apply only when partner > qubit
            if partner > qubit:
                qml.CZ(wires=[qubit, partner])
