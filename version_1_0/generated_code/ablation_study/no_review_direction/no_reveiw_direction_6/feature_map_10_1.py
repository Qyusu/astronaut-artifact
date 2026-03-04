import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class HybridReducedOffsetOptimizedCalibrationFeatureMap(BaseFeatureMap):
    """Hybrid Reduced Offset with Optimized Calibration Feature Map.

    This feature map partitions an 80-dimensional input (obtained via PCA reduction) into 8 layers using a round-robin scheme.
    For each layer l (0 ≤ l ≤ 7) in a 10-qubit system, qubit j encodes the feature x[8*j + l].
    Each qubit undergoes two rotations with angles computed as:
      angle = (s_l * s_(l,j)) * π * x[8*j + l]
    where s_l is a layer-specific scaling factor and s_(l,j) is a qubit-specific modifier derived from offline covariance analysis and refined with ensemble metrics.
    The rotation ordering (either RZ→RX or RX→RZ) is set adaptively using precomputed sensitivity data.

    Entanglement is implemented in three stages:
      1. Circular entanglement: nearest-neighbor CNOTs in a ring structure.
      2. Star-pattern entanglement: hub-based CNOTs from a designated hub qubit (default 0) to every other qubit.
      3. Parallel offset entanglement: CNOT blocks with offsets {5, 7, 9} are applied from each qubit to (j+offset) mod 10.

    The overall circuit per layer is given by:
      Φ(x) = U_circ · U_star · U_offset^(sel) · ( ⨂_{j=0}^{9} [ R_{γ(l,j)}(angle) R_{δ(l,j)}(angle) ] )
    """
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None
                ) -> None:
        """Initialize the Hybrid Reduced Offset with Optimized Calibration feature map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input partitioned into 8 layers, typically n_qubits = 10.
            n_layers (int, optional): Number of layers; must be 8 for an 80-dimensional input. Defaults to 8.
            hub (int, optional): Qubit index used as the hub for star-pattern entanglement. Defaults to 0.
            layer_scaling (Optional[List[float]], optional): Layer-specific scaling factors (length = n_layers).
                   Defaults to 1.0 for each layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): Qubit-specific scaling factors for each layer (shape = n_layers x n_qubits).
                   Defaults to 1.0 for each qubit in every layer.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): Specifies the rotation order for each qubit in each layer.
                   Each element is a tuple, for example ('RZ', 'RX') or ('RX', 'RZ').
                   Defaults to ('RZ', 'RX') for all qubits in all layers.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        if n_layers != 8:
            raise ValueError(f"n_layers must be 8 for an 80-dimensional input, got {n_layers}.")
        
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        
        # Initialize layer-specific scaling factors; default to 1.0 for each layer if not provided
        if layer_scaling is None:
            self.layer_scaling: List[float] = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"Expected layer_scaling to have {n_layers} elements, got {len(layer_scaling)}.")
            self.layer_scaling = layer_scaling
        
        # Initialize qubit-specific scaling factors; default to 1.0 for every qubit in every layer
        if qubit_scaling_factors is None:
            self.qubit_scaling_factors: List[List[float]] = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(qubit_scaling_factors) != n_layers:
                raise ValueError(f"Expected qubit_scaling_factors to have {n_layers} layers, got {len(qubit_scaling_factors)}.")
            for l in range(n_layers):
                if len(qubit_scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in qubit_scaling_factors must have {n_qubits} elements.")
            self.qubit_scaling_factors = qubit_scaling_factors
        
        # Initialize rotation orders for each qubit in each layer; default to ('RZ', 'RX') if not provided
        if rotation_orders is None:
            self.rotation_orders: List[List[Tuple[str, str]]] = [[('RZ', 'RX') for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"Expected rotation_orders to have {n_layers} layers, got {len(rotation_orders)}.")
            for l in range(n_layers):
                if len(rotation_orders[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in rotation_orders must have {n_qubits} elements.")
                for order in rotation_orders[l]:
                    if order[0] not in ['RZ', 'RX'] or order[1] not in ['RZ', 'RX']:
                        raise ValueError(f"Invalid rotation order {order} in layer {l}. Allowed orders: ('RZ','RX') or ('RX','RZ').")
            self.rotation_orders = rotation_orders
        
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the feature map using an 80-dimensional input.
        
        The input vector x (of shape (n_qubits * 8,)) is partitioned into 8 layers in a round-robin manner.
        In each layer l (l = 0,...,7) and for each qubit j (j = 0,...,n_qubits-1), the feature x[8*j+l] is encoded via two rotation gates. 
        The rotation angle is computed as:
            angle = (layer_scaling[l] * qubit_scaling_factors[l][j]) * π * x[8*j+l]
        The rotation order (either RZ→RX or RX→RZ) is specified by rotation_orders for each qubit.
        
        After encoding, entanglement is applied in three stages:
          1. Circular entanglement: CNOT from each qubit j to (j+1) mod n_qubits.
          2. Star-pattern entanglement: CNOT from the hub qubit to every other qubit.
          3. Parallel offset entanglement: CNOT gates with offsets {5, 7, 9} from qubit j to (j+offset) mod n_qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * 8,). For 10 qubits, x should have 80 elements.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected dimension {expected_dim}.")
        
        # Process each of the 8 layers
        for l in range(self.n_layers):
            # Apply single-qubit rotations for layer l
            for j in range(self.n_qubits):
                feature_index = 8 * j + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]
                order = self.rotation_orders[l][j]
                
                # Apply the first rotation as per the specified order
                if order[0] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif order[0] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {order[0]} for qubit {j} in layer {l}.")
                
                # Apply the second rotation
                if order[1] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif order[1] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {order[1]} for qubit {j} in layer {l}.")
            
            # Entanglement operations
            
            # 1. Circular entanglement: nearest-neighbor CNOTs in a ring
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # 2. Star-pattern entanglement: from hub qubit to all other qubits
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
            
            # 3. Parallel offset entanglement block: apply offsets {5, 7, 9}
            for offset in [5, 7, 9]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            
            # End of layer l
            # Optional diagnostic or calibration routines could be invoked here if needed.
