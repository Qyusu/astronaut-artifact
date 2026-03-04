import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class HybridAdaptiveScalingMergedOffsetEntanglementFeatureMap(BaseFeatureMap):
    """
    Hybrid Adaptive Scaling with Merged Offset Entanglement Feature Map.

    This feature map encodes an 80-dimensional input (from PCA reduction) into 8 layers using a round-robin scheme.
    For each layer l (0 <= l <= 7) and each qubit j (0 <= j <= n_qubits-1), the input feature x[8*j+l] is encoded using two rotations.
    The angle for rotations is computed as:
        angle = s_l * s_{l,j} * π * x[8*j+l]
    where s_l is the layer scaling factor and s_{l,j} is the qubit scaling factor for that layer, both determined offline.
    The rotation order (adaptive ordering) is specified by a tuple (γ, δ) for each qubit, indicating whether to apply RZ then RX or vice versa.

    After the adaptive rotation stage, a merged entanglement block is applied that consolidates three structures:
      1. Circular entanglement (nearest-neighbor CNOTs).
      2. Star-pattern entanglement (hub-based, with the hub qubit connecting to all others).
      3. Parallelized offset entanglement (CNOTs with offsets of 3, 5, 7, and 9, applied concurrently).

    The overall circuit is constructed as:
      Φ(x) = ∏_{l=0}^{7} [ U_merged · ( ⨂_{j=0}^{n_qubits-1} (R_{γ(l,j)}(s_l s_{l,j} π x_{8*j+l}) · R_{δ(l,j)}(s_l s_{l,j} π x_{8*j+l})) ) ]
    where U_merged = U_circ · U_star · U_offset, with U_circ, U_star and U_offset defined in the docstring.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None) -> None:
        """
        Initialize the Hybrid Adaptive Scaling with Merged Offset Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits used in the circuit (e.g., 10).
            n_layers (int, optional): Number of layers to partition the input. For an 80-dimensional input, n_layers should be 8.
            hub (int, optional): The hub qubit for the star-pattern entanglement (default is 0).
            layer_scaling (Optional[List[float]], optional): A list of scaling factors for each layer of length n_layers.
                    If None, a default scaling factor of 1.0 is used for every layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): A 2D list of scaling factors with shape (n_layers, n_qubits).
                    If None, a default scaling factor of 1.0 is used for each qubit in every layer.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): A 2D list of rotation orders with shape (n_layers, n_qubits).
                    Each element is a tuple (first_rotation, second_rotation) where allowed values are 'RZ' and 'RX'.
                    If None, the default order ('RZ', 'RX') is assigned to every qubit in every layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub

        # Initialize layer scaling factors
        if layer_scaling is None:
            self.layer_scaling = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"Expected layer_scaling to have {n_layers} elements, got {len(layer_scaling)}")
            self.layer_scaling = layer_scaling

        # Initialize qubit scaling factors
        if qubit_scaling_factors is None:
            # Default: 1.0 for each qubit in every layer
            self.qubit_scaling_factors = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(qubit_scaling_factors) != n_layers:
                raise ValueError(f"Expected qubit_scaling_factors to have {n_layers} layers, got {len(qubit_scaling_factors)}")
            for l in range(n_layers):
                if len(qubit_scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Expected qubit_scaling_factors[{l}] to have {n_qubits} elements, got {len(qubit_scaling_factors[l])}")
            self.qubit_scaling_factors = qubit_scaling_factors

        # Initialize rotation orders for each layer and qubit
        if rotation_orders is None:
            # Default rotation order: first RZ then RX for every qubit in every layer
            self.rotation_orders = [[('RZ', 'RX') for _ in range(n_qubits)] for _ in range(n_layers)]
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

        The input x is expected to be a 1D numpy array with length n_qubits * n_layers (80 for 10 qubits and 8 layers).
        For each layer l and qubit j, the feature x[8*j+l] is encoded via two single-qubit rotations with an angle:
            angle = layer_scaling[l] * qubit_scaling_factors[l][j] * π * x[8*j+l]
        The rotation order (adaptive ordering) is determined by the precomputed tuple (γ, δ) provided in rotation_orders.

        After applying the rotations for all qubits in a layer, a merged entanglement block is applied, which consists of:
          - Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits.
          - Star-pattern entanglement: CNOT from the hub qubit to every other qubit.
          - Parallelized offset entanglement: For each offset in {3, 5, 7, 9}, CNOT from qubit j to (j+offset) mod n_qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        # Loop over each layer
        for l in range(self.n_layers):
            # Apply adaptive single-qubit rotations for layer l
            for j in range(self.n_qubits):
                # Round-robin assignment: feature index = j * n_layers + l (i.e., x[8*j+l] for 8 layers)
                feature_index = j * self.n_layers + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]
                rotation_pair = self.rotation_orders[l][j]

                # Apply first rotation
                if rotation_pair[0] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rotation_pair[0] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rotation_pair[0]} at layer {l}, qubit {j}.")

                # Apply second rotation
                if rotation_pair[1] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rotation_pair[1] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rotation_pair[1]} at layer {l}, qubit {j}.")

            # Merged entanglement block for layer l
            # Circular entanglement: Connect each qubit with its nearest neighbor
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Star-pattern entanglement: Connect the hub qubit to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # Parallelized offset entanglement: Apply CNOTs with offsets 3, 5, 7, and 9
            for offset in [3, 5, 7, 9]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
