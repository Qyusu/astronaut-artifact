import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class PrimeOffsetAlternatingEntanglerFeatureMapV4(BaseFeatureMap):
    """Prime Offset Alternating Entangler Feature Map v4.

    This feature map encodes an 80-dimensional PCA-reduced input over 8 layers. Each layer performs 10-qubit rotations
    with a dynamic, prime-valued offset and a variable rotation sequence to facilitate non-linear feature mixing.

    For each layer l (1-indexed):
      - A dynamic offset δₗ is applied according to a four-value cycle:
          if l mod 4 = 1, then δₗ = 2
          if l mod 4 = 2, then δₗ = 3
          if l mod 4 = 3, then δₗ = 5
          if l mod 4 = 0, then δₗ = 7
      - The rotation sequence on each qubit follows a three-layer cyclic pattern:
          if l mod 3 = 1, then use the order: RZ → RX → RY
          if l mod 3 = 2, then use the order: RX → RY → RZ
          if l mod 3 = 0, then use the order: RY → RZ → RX
      - Each rotation angle is computed as 2πλ times the corresponding normalized feature value, where λ is a fixed scaling parameter.
      - An entangling block is applied after the rotations:
          * For odd-numbered layers, a ring topology entangler is used (connecting each qubit to its adjacent neighbor in a circular fashion).
          * For even-numbered layers, a ladder topology entangler is applied, which first entangles qubits in consecutive pairs
            and then connects adjacent pairs to simulate a ladder-like structure.

    The overall unitary U(x) is built as the product over these layers, and the kernel is computed as
    K(x,x') = |⟨0|U†(x') U(x)|0⟩|².
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0) -> None:
        """Initialize the Prime Offset Alternating Entangler Feature Map v4.

        Args:
            n_qubits (int): Number of qubits. (For an 80-dimensional input with 8 layers, use n_qubits=10.)
            reps (int, optional): Number of layers. Defaults to 8.
            lambda_scaling (float, optional): Scaling parameter λ for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit using dynamic prime offsets, alternating rotation sequences, and
        alternating entanglement patterns.

        The 80-dimensional input x is segmented into 8 layers of 10 features each. For each layer l (1-indexed):
          - A dynamic offset δₗ is determined by:
                δₗ = 2 if (l mod 4) == 1
                δₗ = 3 if (l mod 4) == 2
                δₗ = 5 if (l mod 4) == 3
                δₗ = 7 if (l mod 4) == 0
          - The rotation sequence is selected based on l mod 3:
                * If (l mod 3) == 1: apply rotations in the order RZ → RX → RY
                * If (l mod 3) == 2: apply rotations in the order RX → RY → RZ
                * If (l mod 3) == 0: apply rotations in the order RY → RZ → RX
          - For each qubit q in the layer, the feature index is computed as:
                index = ((l-1) * n_qubits + q + δₗ) mod 80
          - Each rotation angle is given by: angle = 2π * lambda_scaling * x[index]
          - After applying the qubit rotations, an entanglement block Uₑ is applied:
                * For odd layers: a ring entangler is used (CNOT between each qubit and its neighbor, with wrap-around).
                * For even layers: a ladder entangler is used: first, CNOT between qubits in consecutive pairs, then additional
                  CNOTs between the second qubit of a pair and the first qubit of the next pair.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        # Iterate over layers (1-indexed for clarity)
        for layer in range(self.reps):
            layer_index = layer + 1

            # Determine dynamic offset δₗ using a four-value cycle based on layer modulo 4
            if layer_index % 4 == 1:
                delta = 2
            elif layer_index % 4 == 2:
                delta = 3
            elif layer_index % 4 == 3:
                delta = 5
            else:  # layer_index % 4 == 0
                delta = 7

            # Determine rotation order based on a three-layer cycle using layer modulo 3
            if layer_index % 3 == 1:
                rotation_order = ['RZ', 'RX', 'RY']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RY', 'RZ', 'RX']

            # Apply rotations for each qubit in the current layer
            for qubit in range(self.n_qubits):
                # Compute feature index with modulo arithmetic
                feature_index = (layer * self.n_qubits + qubit + delta) % total_features
                angle = 2 * np.pi * self.lambda_scaling * x[feature_index]

                # Apply the three rotations in the defined order
                for gate in rotation_order:
                    if gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])
                    elif gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])

            # Apply entanglement based on layer parity
            if layer_index % 2 == 1:
                # Odd layer: Ring topology entangler
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
            else:
                # Even layer: Ladder topology entangler
                # First, entangle qubits in consecutive pairs (vertical rungs)
                for q in range(0, self.n_qubits, 2):
                    if q + 1 < self.n_qubits:
                        qml.CNOT(wires=[q, q + 1])
                # Second, entangle adjacent pairs horizontally (rungs connecting pairs)
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
