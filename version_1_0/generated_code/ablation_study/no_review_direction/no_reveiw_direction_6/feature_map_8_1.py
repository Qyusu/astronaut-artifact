import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class ConfidenceEnhancedHybridRotationReducedOffsetEntanglementFeatureMap(BaseFeatureMap):
    """
    Confidence-Enhanced Hybrid Rotation with Reduced Offset Entanglement Feature Map

    This feature map divides an 80-dimensional input (e.g., PCA-reduced from MNIST) into 8 layers using a
    round-robin scheme. Each layer l (0 to 7) contains 10 qubits, where each qubit j gets the feature x[8*j + l].
    The encoding is done by applying two rotation gates (RZ and RX) on each qubit with a rotation angle computed as:

         angle = s_l * s_{l,j} * π * x[8*j + l]

    where s_l is a layer-specific scaling factor and s_{l,j} is a qubit-specific scaling factor, derived from offline
    covariance/variance analysis and refined with confidence intervals from ensemble metrics.

    The rotation ordering (choosing between RZ→RX and RX→RZ) for each qubit is precomputed based on
    sensitivity measures (e.g., skewness and kurtosis) and remains fixed during circuit execution.

    After the rotations, the circuit applies an entanglement stage composed of:
      - Circular entanglement (nearest-neighbor CNOTs): for each qubit j, a CNOT from qubit j to qubit (j+1) mod n_qubits.
      - Star-pattern entanglement: CNOTs from the hub qubit (default is qubit 0) to all other qubits.
      - Reduced offset entanglement: for offsets of 5 and 7, parallelized CNOTs from each qubit j to qubit (j+offset) mod n_qubits.

    The overall circuit for input x is given by:
      Φ(x) = ∏_{l=0}^{7} [ U_circ · U_star · U_red_off · ( ⨂_{j=0}^{9} R_{γ(l,j)}(angle) R_{δ(l,j)}(angle) ) ]

    where R_{γ(l,j)} and R_{δ(l,j)} denote the two rotations applied on qubit j in layer l, with the ordering
    determined by precomputed sensitivity measures.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None) -> None:
        """
        Initialize the Confidence-Enhanced Hybrid Rotation with Reduced Offset Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits. The design is independent of n_qubits, but expected to run on 10 qubits.
            n_layers (int, optional): Number of layers to partition the input. With an 80-dimensional vector, this should be 8.
            hub (int, optional): The hub qubit used in the star-pattern entanglement. Default is 0.
            layer_scaling (Optional[List[float]], optional): A list of scaling factors for each layer (length=n_layers).
                If not provided, defaults to 1.0 for every layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): A 2D list of scaling factors with shape
                (n_layers x n_qubits) for each qubit in each layer. If not provided, each factor defaults to 1.0.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): A 2D list with dimensions (n_layers x n_qubits),
                where each element is a tuple defining the rotation order for that qubit, e.g., ('RZ', 'RX') or ('RX', 'RZ').
                If not provided, the default order ('RZ', 'RX') is used for every qubit in every layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub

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
                    raise ValueError(f"Expected qubit_scaling_factors[{l}] to have {n_qubits} elements, got {len(qubit_scaling_factors[l])}")
            self.qubit_scaling_factors = qubit_scaling_factors

        # Initialize rotation orders for each qubit in each layer
        if rotation_orders is None:
            # Default: for every layer and every qubit, use ('RZ', 'RX')
            self.rotation_orders: List[List[Tuple[str, str]]] = [[('RZ', 'RX') for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"Expected rotation_orders to have {n_layers} layers, got {len(rotation_orders)}")
            for l in range(n_layers):
                if len(rotation_orders[l]) != n_qubits:
                    raise ValueError(f"Expected rotation_orders[{l}] to have {n_qubits} elements, got {len(rotation_orders[l])}")
                for order in rotation_orders[l]:
                    if order[0] not in ['RZ', 'RX'] or order[1] not in ['RZ', 'RX']:
                        raise ValueError(f"Invalid rotation order {order} in layer {l}. Allowed rotations are 'RZ' and 'RX'.")
            self.rotation_orders = rotation_orders

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The input x is expected to be a one-dimensional numpy array of length (n_qubits * n_layers), i.e. 80 elements for 10 qubits and 8 layers.
        For each layer l (0 to n_layers-1) and each qubit j (0 to n_qubits-1), the feature x[8*j + l] is encoded by applying two rotations
        with angles computed as:
            angle = layer_scaling[l] * qubit_scaling_factors[l][j] * π * x[8*j + l]
        The order of rotations (either RZ→RX or RX→RZ) is determined by the precomputed rotation_orders for that layer and qubit.

        After the single-qubit rotations, the following entanglement operations are applied:
          1. Circular entanglement: CNOT from qubit j to qubit (j+1) mod n_qubits for all j.
          2. Star-pattern entanglement: CNOT from the hub qubit (default 0) to every other qubit.
          3. Reduced offset entanglement: for offsets 5 and 7, apply in parallel CNOT from qubit j to qubit (j+offset) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        # Loop over each layer
        for l in range(self.n_layers):
            # Apply single-qubit rotations for each qubit in the current layer
            for j in range(self.n_qubits):
                # Compute the feature index in a round-robin manner: x[8*j + l]
                feature_index = j * self.n_layers + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]

                # Retrieve the rotation order for this qubit in layer l
                rot_order = self.rotation_orders[l][j]

                # Apply the first rotation
                if rot_order[0] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rot_order[0] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported first rotation {rot_order[0]} for qubit {j} in layer {l}.")

                # Apply the second rotation
                if rot_order[1] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rot_order[1] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported second rotation {rot_order[1]} for qubit {j} in layer {l}.")

            # Apply the entanglement blocks for the current layer
            # 1. Circular entanglement: nearest-neighbor CNOTs
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # 2. Star-pattern entanglement: from hub qubit to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # 3. Reduced offset entanglement: offsets 5 and 7
            for offset in [5, 7]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
