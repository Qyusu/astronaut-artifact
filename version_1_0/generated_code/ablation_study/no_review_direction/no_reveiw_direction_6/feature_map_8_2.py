import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class DynamicallyGroupedAdaptiveHybridRotationAlternateParallelEntanglementFeatureMap(BaseFeatureMap):
    """
    Dynamically Grouped Adaptive Hybrid Rotation with Alternate Parallel Entanglement Feature Map

    This feature map divides an 80-dimensional PCA-reduced input into 8 layers (l = 0,...,7) using a round-robin
    assignment across qubits. For each layer, the 10 qubits (ideally, as the simulator uses 10 qubits) encode features
    from the input via two rotation gates. For each qubit j in layer l, the rotation angle is computed as:

         angle = s_l * s_{l,j} * π * x[8*j+l]

    where s_l is a layer-specific scaling factor and s_{l,j} is a qubit-specific scaling factor obtained offline.
    The rotation ordering (choice between RZ followed by RX or RX followed by RZ) is precomputed based on a
    sensitivity analysis and remains fixed. 

    After the single-qubit rotations per layer, dynamic entanglement is applied consisting of two groups:
      1. Local entanglement comprising:
           a. Circular entanglement (CNOT from qubit j to qubit (j+1) mod n_qubits)
           b. Star-pattern entanglement (CNOT from the hub qubit, default qubit 0, to all other qubits)
      2. A parallelized offset entanglement block using fixed offsets {5, 7, 9} (CNOT from qubit j to qubit (j+offset) mod n_qubits)

    Optionally, a Bit Flip Tolerance mechanism can be activated to apply an additional entanglement block for increased
    resilience against minor measurement errors.

    The complete circuit for input x is given by:
      Φ(x) = ∏ (over layers l) [ U_dynamic · ( ⨂ (over qubits j) R_{η(l,j)}(angle) R_{θ(l,j)}(angle) ) ]
    where U_dynamic = U_circ · U_star · U_offset, with the sub-blocks defined above.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 bit_flip_tolerance: bool = False,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None) -> None:
        """
        Initialize the Dynamically Grouped Adaptive Hybrid Rotation with Alternate Parallel Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input with 8 layers, this should be 10.
            n_layers (int, optional): Number of layers; default is 8.
            hub (int, optional): Qubit index used as the hub in star-pattern entanglement; default is 0.
            bit_flip_tolerance (bool, optional): If True, an extra entanglement block is added to improve tolerance to bit flip errors; default is False.
            layer_scaling (Optional[List[float]], optional): List of scaling factors (one per layer). Defaults to 1.0 for each layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): 2D list (n_layers x n_qubits) containing qubit-specific scaling factors. Defaults to 1.0 for all qubits.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): A 2D list specifying the rotation order for each qubit in each layer,
                e.g. ('RZ', 'RX') or ('RX', 'RZ'). Defaults to ('RZ', 'RX') for every qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        self.bit_flip_tolerance: bool = bit_flip_tolerance

        # Initialize layer-specific scaling factors
        if layer_scaling is None:
            self.layer_scaling: List[float] = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"Expected layer_scaling to have {n_layers} elements, got {len(layer_scaling)}")
            self.layer_scaling = layer_scaling

        # Initialize qubit-specific scaling factors for each layer
        if qubit_scaling_factors is None:
            self.qubit_scaling_factors: List[List[float]] = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(qubit_scaling_factors) != n_layers:
                raise ValueError(f"Expected qubit_scaling_factors to have {n_layers} layers, got {len(qubit_scaling_factors)}")
            for l in range(n_layers):
                if len(qubit_scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Layer {l} provided in qubit_scaling_factors should have {n_qubits} elements.")
            self.qubit_scaling_factors = qubit_scaling_factors

        # Initialize rotation orders for each qubit in each layer
        if rotation_orders is None:
            self.rotation_orders: List[List[Tuple[str, str]]] = [[('RZ', 'RX') for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"Expected rotation_orders to have {n_layers} layers, got {len(rotation_orders)}")
            for l in range(n_layers):
                if len(rotation_orders[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in rotation_orders should have {n_qubits} elements.")
                for order in rotation_orders[l]:
                    if order[0] not in ['RZ', 'RX'] or order[1] not in ['RZ', 'RX']:
                        raise ValueError(f"Invalid rotation order {order} in layer {l}. Allowed rotations are 'RZ' and 'RX'.")
            self.rotation_orders = rotation_orders

    def feature_map(self, x: np.ndarray) -> None:
        """
        Build the quantum circuit for the feature map based on an 80-dimensional input.

        The input vector x must have a shape of (n_qubits * n_layers, ). For each layer l (0 to n_layers-1) and each
        qubit j (0 to n_qubits-1), the feature at index (8*j + l) is encoded via two rotations with angles:
            angle = layer_scaling[l] * qubit_scaling_factors[l][j] * π * x[8*j+l]
        The two rotations are applied in the pre-specified order for that qubit. 

        Post single-qubit rotations, dynamic entanglement is applied:
          - Local entanglement:
              * Circular entanglement: CNOT from qubit j to qubit (j+1) mod n_qubits
              * Star-pattern entanglement: CNOT from the hub qubit to every other qubit
          - Parallelized offset entanglement: For each offset in {5, 7, 9}, a CNOT is applied from qubit j to qubit (j+offset) mod n_qubits

        Optionally, if bit_flip_tolerance is enabled, an additional star-pattern entanglement block is added.

        Note: A calibration step using simulated hardware noise profiles is recommended externally to fine-tune offsets
              and rotation sequences.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers, ).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        # Process each layer
        for l in range(self.n_layers):
            # Apply single-qubit rotations for the current layer
            for j in range(self.n_qubits):
                # Compute the index in a round-robin manner: x[8*j+l]
                feature_index = 8 * j + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]
                rot_order = self.rotation_orders[l][j]

                # First rotation as per precomputed order
                if rot_order[0] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rot_order[0] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rot_order[0]} for qubit {j} in layer {l}.")

                # Second rotation
                if rot_order[1] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rot_order[1] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rot_order[1]} for qubit {j} in layer {l}.")

            # Dynamic entanglement operations
            # Group 1: Local entanglement
            # Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Star-pattern entanglement: CNOT from hub to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # Group 2: Parallelized offset entanglement with fixed offsets {5, 7, 9}
            for offset in [5, 7, 9]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])

            # Optional Bit Flip Tolerance mechanism: Additional star-pattern entanglement
            if self.bit_flip_tolerance:
                for j in range(self.n_qubits):
                    if j != self.hub:
                        qml.CNOT(wires=[self.hub, j])

            # Calibration using hardware noise profiles is recommended externally
