import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HybridPrimeOffsetExtendedEntanglerFeatureMapV4(BaseFeatureMap):
    """Hybrid Prime Offset & Extended Entangler Feature Map v4.

    This feature map divides an 80-dimensional PCA-reduced input into 8 sequential layers, each mapped onto a 10-qubit circuit.
    For each layer l (1-indexed):
      - A dynamic prime-based offset δ is applied according to a 4-value cycle:
          if l mod 4 == 1, then δ = 2
          if l mod 4 == 2, then δ = 7
          if l mod 4 == 3, then δ = 3
          if l mod 4 == 0, then δ = 5
      - The rotation sequence is determined by a three-stage cycle:
          if l mod 3 == 1, use the order: RY → RZ → RX
          if l mod 3 == 2, use the order: RX → RY → RZ
          if l mod 3 == 0, use the order: RZ → RX → RY
      - Each qubit in the layer is rotated with an angle computed as:
            angle = 2π * lambda_scaling * x[index]
        where index = ((l-1)*10 + q + δ) mod 80, with q being the qubit index (0-indexed).
      - Entanglement patterns:
          * For odd-numbered layers, an extended entangler U_{ring+nn} is applied, which combines a ring topology
            (each qubit is entangled with its immediate neighbor in a cyclic fashion) with next-nearest neighbor couplings.
          * For even-numbered layers, a ladder entangler U_{ladder} is implemented via consecutive pair
            couplings followed by horizontal connections between pairs.

    The overall unitary is constructed as the product of these layers resulting in the kernel
        K(x,x') = |⟨0|U†(x')U(x)|0⟩|².
    """

    def __init__(self, n_qubits: int, reps: int = 8, lambda_scaling: float = 1.0) -> None:
        """Initialize the Hybrid Prime Offset & Extended Entangler Feature Map v4.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-dimensional input split into 8 layers).
            reps (int, optional): Number of layers in the feature map. Defaults to 8.
            lambda_scaling (float, optional): Fixed scaling parameter λ for the rotation angles. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.lambda_scaling: float = lambda_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum feature map circuit with dynamic prime offsets, rotation sequences, and entanglement patterns.
        
        The 80-dimensional input x is divided sequentially into 8 layers, each handling 10 features. For each layer l (1-indexed):
          - Determine the dynamic offset δ using the pattern:
                δ = 2 if l mod 4 == 1
                δ = 7 if l mod 4 == 2
                δ = 3 if l mod 4 == 3
                δ = 5 if l mod 4 == 0
          - Select the rotation order based on l mod 3:
                If l mod 3 == 1: order = [RY, RZ, RX]
                If l mod 3 == 2: order = [RX, RY, RZ]
                If l mod 3 == 0: order = [RZ, RX, RY]
          - For each qubit in the layer, calculate the feature index as:
                index = ((l-1) * n_qubits + qubit + δ) mod 80
            and the corresponding rotation angle:
                angle = 2π * lambda_scaling * x[index]
          - Apply the rotations in the specified order on each qubit.
          - Apply the entangler:
                * For odd layers, use an extended entangler combining a ring topology with next-nearest neighbor couplings:
                    - Ring: apply CNOT gates between each qubit and its immediate neighbor (with wrap-around).
                    - Next-nearest: apply CNOT gates between each qubit and the qubit two positions ahead (with wrap-around).
                * For even layers, use a ladder entangler:
                    - First, entangle consecutive pairs (vertical connections).
                    - Then, entangle adjacent pairs horizontally.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        total_features = self.n_qubits * self.reps
        if len(x) != total_features:
            raise ValueError(f"Input x must have length {total_features}, but got {len(x)}.")

        for layer in range(self.reps):
            layer_index = layer + 1

            # Determine the dynamic offset δ based on a prime-based pattern (mod 4)
            if layer_index % 4 == 1:
                delta = 2
            elif layer_index % 4 == 2:
                delta = 7
            elif layer_index % 4 == 3:
                delta = 3
            else:  # layer_index % 4 == 0
                delta = 5

            # Determine the rotation order based on a three-stage cycle (mod 3)
            if layer_index % 3 == 1:
                rotation_order = ['RY', 'RZ', 'RX']
            elif layer_index % 3 == 2:
                rotation_order = ['RX', 'RY', 'RZ']
            else:  # layer_index % 3 == 0
                rotation_order = ['RZ', 'RX', 'RY']

            # Apply single-qubit rotations for each qubit in this layer
            for qubit in range(self.n_qubits):
                # Compute the feature index with modulo arithmetic
                feature_index = (layer * self.n_qubits + qubit + delta) % total_features
                angle = 2 * np.pi * self.lambda_scaling * x[feature_index]

                # Apply rotations in the specified order
                for gate in rotation_order:
                    if gate == 'RY':
                        qml.RY(phi=angle, wires=[qubit])
                    elif gate == 'RZ':
                        qml.RZ(phi=angle, wires=[qubit])
                    elif gate == 'RX':
                        qml.RX(phi=angle, wires=[qubit])

            # Apply the entanglement block
            if layer_index % 2 == 1:
                # Odd layer: Extended entangler with ring and next-nearest neighbor couplings
                # Ring entangler: Connect each qubit to its immediate neighbor (with cyclic wrap-around)
                for qubit in range(self.n_qubits):
                    next_qubit = (qubit + 1) % self.n_qubits
                    qml.CNOT(wires=[qubit, next_qubit])
                # Next-nearest neighbor coupling: Connect each qubit to the qubit two positions ahead
                for qubit in range(self.n_qubits):
                    nn_qubit = (qubit + 2) % self.n_qubits
                    qml.CNOT(wires=[qubit, nn_qubit])
            else:
                # Even layer: Ladder entangler
                # First, entangle consecutive pairs (vertical connections)
                for q in range(0, self.n_qubits, 2):
                    if q + 1 < self.n_qubits:
                        qml.CNOT(wires=[q, q + 1])
                # Then, entangle adjacent pairs horizontally
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CNOT(wires=[q, q + 1])
