import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AlternatingSingleGateReuploadingFeatureMap(BaseFeatureMap):
    """
    Alternating Single-Gate Re-uploading Feature Map

    This feature map divides the 80-dimensional input into 8 disjoint groups of 10 features each. In each layer,
    every qubit is assigned a single feature value that sets the rotation angle for a gate. The rotation gate used
    alternates depending on the layer: R_z is applied in odd layers and R_x in even layers, with the angle computed as
    π multiplied by the feature value. After the rotations in each layer, a simplified entanglement block is applied,
    which consists of a local ring of CZ gates connecting adjacent qubits, followed by hybrid entanglement connecting each
    qubit with the one indexed (q+5) mod 10.

    The overall circuit is given by:
      Φ(x) = (∏_{l=1}^{8} E_{hyb}[ ⨂_{q=1}^{10} R_{α(l)}(π · x_{10(l-1)+q}) ]) |0⟩^(⊗10),
    where α(l) = R_z for odd layers and R_x for even layers, and
      E_{hyb} = E_{local} · E_{mix}
    with E_{local} being a ring of adjacent CZ gates and E_{mix} connecting qubit q with (q+5) mod 10.

    Expected input dimension: 80 (for 10 qubits and 8 layers).
    """

    def __init__(self, n_qubits: int = 10, layers: int = 8, scaling: float = np.pi) -> None:
        """
        Initialize the Alternating Single-Gate Re-uploading Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of layers. Each layer uses n_qubits features; default is 8 layers (total 80 features).
            scaling (float): Fixed non-trainable scaling constant for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.scaling: float = scaling

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Alternating Single-Gate Re-uploading Feature Map.

        The input vector x is expected to have length equal to layers * n_qubits (i.e., 80 for default parameters).
        For each layer l (1-indexed):
          - If l is odd, R_z rotations are applied to each qubit with angle = π * feature_value.
          - If l is even, R_x rotations are applied to each qubit with angle = π * feature_value.
        After applying the rotations in each layer, a simplified entanglement block is applied, which comprises:
          - A local ring of CZ gates connecting adjacent qubits (with wrap-around), and
          - Hybrid entanglement connecting each qubit with its partner (q+5 mod n_qubits).

        Args:
            x (np.ndarray): Input feature vector of shape (layers * n_qubits,). For default parameters, this is (80,).

        Raises:
            ValueError: If the input vector does not have the expected length.
        """
        expected_length = self.layers * self.n_qubits
        if x.shape[0] != expected_length:
            raise ValueError(f"Input vector length must be {expected_length}, but got {x.shape[0]}")

        # Process each layer
        for layer in range(self.layers):
            # Determine which rotation gate to use based on the (1-indexed) layer number
            # Odd layers: use R_z, Even layers: use R_x
            rotation_gate = qml.RZ if ((layer + 1) % 2 == 1) else qml.RX

            # Apply the rotations for each qubit in this layer
            for qubit in range(self.n_qubits):
                feature_index = layer * self.n_qubits + qubit
                angle = self.scaling * float(x[feature_index])
                rotation_gate(phi=angle, wires=[qubit])
            
            # Apply the simplified entanglement block after the rotations
            self._apply_simplified_entanglement()

    def _apply_simplified_entanglement(self) -> None:
        """
        Apply the simplified entanglement block consisting of:
          - E_local: a ring of CZ gates connecting adjacent qubits (with wrap-around), and
          - E_mix: CZ gates connecting each qubit with its partner defined as (q+5) mod n_qubits.
        """
        # E_local: Ring of CZ gates (local entanglement)
        for qubit in range(self.n_qubits - 1):
            qml.CZ(wires=[qubit, qubit + 1])
        qml.CZ(wires=[self.n_qubits - 1, 0])

        # E_mix: Hybrid entanglement connecting each qubit with (q+5) mod n_qubits
        half = self.n_qubits // 2
        for qubit in range(half):
            partner = (qubit + half) % self.n_qubits
            qml.CZ(wires=[qubit, partner])
