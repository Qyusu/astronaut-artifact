import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class LayerOptimizedHybridRotationStreamlinedEntanglementFeatureMap(BaseFeatureMap):
    """
    Layer-Optimized Hybrid Rotation with Streamlined Entanglement Feature Map

    This feature map takes an 80-dimensional input (obtained via PCA reduction) and distributes it
    into 8 layers using a round-robin assignment such that each layer l contains features x[8*j+l]
    for j = 0, …, 9. For each layer, a two-tier hybrid scaling is applied where the rotation angle is
    determined by:
      angle = s_l * s_{l,j} * π * x[8*j+l]
    where s_l is a layer-specific scaling factor and s_{l,j} is a qubit-specific factor for that layer.

    Each layer uses a pre-optimized rotation sequencing decided via sensitivity analysis augmented with
    higher-order statistical metrics (skewness and kurtosis), resulting in a fixed rotation order per layer:
      first rotation: R_{η(l)}
      second rotation: R_{θ(l)}
    where the allowed gates are RZ and RX.

    After the single-qubit rotations, a streamlined entanglement is applied which consists of:
      - Circular entanglement: nearest-neighbor CNOTs (qubit j -> qubit (j+1) mod n_qubits).
      - Star-pattern entanglement: CNOTs from a designated hub qubit (default qubit 0) to all others.
      - Parallelized offset entanglement with offsets 5 and 7: for each offset and each qubit j, a CNOT is applied
        from qubit j to qubit (j+offset) mod n_qubits.

    The overall circuit is given by:
      Φ(x) = ∏_{l=0}^{7} [ U_offset(5,7) · ( ⨂_{j=0}^{n_qubits-1} R_{η(l)}(angle) · R_{θ(l)}(angle) ) ]
    where the rotations are performed with the computed angles and U_offset(5,7) represents the stream-lined
    entanglement block described above.
    """

    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[Tuple[str, str]]] = None) -> None:
        """
        Initialize the Layer-Optimized Hybrid Rotation with Streamlined Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the target simulator).
            n_layers (int, optional): Number of layers to partition the input. For an 80-dimensional vector,
                                      this should be 8.
            hub (int, optional): The hub qubit for the star-pattern entanglement. Default is 0.
            layer_scaling (Optional[List[float]], optional): A list of layer-specific scaling factors of length n_layers.
                                                             If None, a default value of 1.0 is used for each layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): A 2D list of scaling factors with dimensions
                                                             (n_layers x n_qubits). If None, each factor defaults to 1.0.
            rotation_orders (Optional[List[Tuple[str, str]]], optional): A list of tuples of length n_layers, where
                                                             each tuple defines the rotation order for that layer,
                                                             e.g., ('RZ', 'RX') or ('RX', 'RZ').
                                                             If None, the default order ('RZ', 'RX') is used for every layer.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub

        # Initialize layer scaling factors
        if layer_scaling is None:
            self.layer_scaling: List[float] = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"Expected layer_scaling to have {n_layers} elements, got {len(layer_scaling)}")
            self.layer_scaling = layer_scaling

        # Initialize qubit scaling factors
        if qubit_scaling_factors is None:
            self.qubit_scaling_factors: List[List[float]] = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(qubit_scaling_factors) != n_layers:
                raise ValueError(f"Expected qubit_scaling_factors to have {n_layers} layers, got {len(qubit_scaling_factors)}")
            for l in range(n_layers):
                if len(qubit_scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Expected qubit_scaling_factors[{l}] to have {n_qubits} elements, got {len(qubit_scaling_factors[l])}")
            self.qubit_scaling_factors = qubit_scaling_factors

        # Initialize rotation orders per layer
        if rotation_orders is None:
            # Default rotation order for each layer: first RZ then RX
            self.rotation_orders: List[Tuple[str, str]] = [('RZ', 'RX') for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"Expected rotation_orders to have {n_layers} elements, got {len(rotation_orders)}")
            for order in rotation_orders:
                if order[0] not in ['RZ', 'RX'] or order[1] not in ['RZ', 'RX']:
                    raise ValueError(f"Invalid rotation order {order}. Allowed rotations are 'RZ' and 'RX'.")
            self.rotation_orders = rotation_orders

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the feature map.

        The input x should be a one-dimensional numpy array of length n_qubits * n_layers (80 for 10 qubits and 8 layers).
        For each layer l and qubit j, the feature x[8*j+l] is encoded via two rotations with calculated angle:
            angle = layer_scaling[l] * qubit_scaling_factors[l][j] * π * x[8*j+l]
        The rotation sequence for the entire layer is given by the pre-optimized order specified in rotation_orders for that layer.

        After applying the single-qubit rotations for all qubits in the layer, a streamlined entanglement block is applied,
        which includes:
          - Circular entanglement (nearest-neighbor CNOTs),
          - Star-pattern entanglement (CNOTs from the hub to all other qubits), and
          - Parallelized offset entanglement with offsets 5 and 7.

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * n_layers,).
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        # Loop over each layer
        for l in range(self.n_layers):
            # Retrieve the rotation order for this layer
            rotation_order = self.rotation_orders[l]

            # Apply single-qubit rotations for each qubit in the layer
            for j in range(self.n_qubits):
                # Compute the feature index in a round-robin manner: x[8*j+l]
                feature_index = j * self.n_layers + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]

                # Apply the first rotation based on the layer-optimized order
                if rotation_order[0] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rotation_order[0] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rotation_order[0]} in layer {l}.")

                # Apply the second rotation based on the layer-optimized order
                if rotation_order[1] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rotation_order[1] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rotation_order[1]} in layer {l}.")

            # Apply the streamlined entanglement block for the current layer
            # 1. Circular entanglement: nearest-neighbor CNOTs
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # 2. Star-pattern entanglement: hub-based CNOTs
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # 3. Parallelized offset entanglement with offsets 5 and 7
            for offset in [5, 7]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
