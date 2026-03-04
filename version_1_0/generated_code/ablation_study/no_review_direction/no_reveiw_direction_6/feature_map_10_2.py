import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class DynamicGroupingHardwareAwareFeatureMap(BaseFeatureMap):
    """Dynamic Grouping with Hardware-Aware Scheduling Feature Map.

    This feature map partitions an 80-dimensional input into 8 layers via a round-robin method.
    For a 10-qubit system, each layer l (0 ≤ l ≤ 7) encodes features on qubit j as x[8*j+l].
    Every qubit undergoes two rotation gates (RZ and RX) with angles computed as:

        angle = (s_l * s_{l,j}) * π * x[8*j+l]

    where s_l is the layer-specific scaling factor and s_{l,j} is a qubit-specific modifier (derived
    from offline covariance/variance analysis and hardware noise profiles). The rotation order (either
    RZ→RX or RX→RZ) is specified by sensitivity metrics.

    After feature encoding, entanglement is applied in two dynamically grouped blocks:
      1. Local entanglement: 
         - Circular (nearest-neighbor in a ring: CNOT from qubit j to (j+1) mod n_qubits) and
         - Star-pattern (CNOT from qubit 0 to all other qubits).
      2. Parallel offset entanglement:
         - A baseline offset block with offsets {5,7} is always applied.
         - An additional dynamic offset block with offsets {9,11} is applied conditionally per layer
           based on a hardware noise calibration indicator (χ_l), where χ_l = 1 if error rates 
           are below a set threshold, and 0 otherwise.

    The overall transformation per layer is given by:
      Φ(x) = U_circ · U_star · U_offset^(dyn) · ( ⨂_{j=0}^{9} [ R₍η(l,j)₎(angle) R₍θ(l,j)₎(angle) ] )
    """
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 baseline_offsets: Optional[List[int]] = None,
                 dynamic_offsets: Optional[List[int]] = None,
                 offset_flags: Optional[List[bool]] = None,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None
                ) -> None:
        """Initialize the Dynamic Grouping with Hardware-Aware Scheduling feature map.

        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input partitioned into 8 layers, 
                            typically n_qubits = 10.
            n_layers (int, optional): Number of layers; must be 8 for an 80-dimensional input. Defaults to 8.
            hub (int, optional): Qubit index used as the hub for star-pattern entanglement. Defaults to 0.
            baseline_offsets (Optional[List[int]], optional): Offsets for the baseline offset entanglement block.
                            Defaults to [5, 7].
            dynamic_offsets (Optional[List[int]], optional): Additional offsets for the dynamic offset block.
                            Defaults to [9, 11].
            offset_flags (Optional[List[bool]], optional): List of indicators (length = n_layers) for each layer
                            determining if dynamic offsets should be applied (True means apply). Defaults to True for all layers.
            layer_scaling (Optional[List[float]], optional): Layer-specific scaling factors. Defaults to 1.0 for each layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): Qubit-specific modifiers for each layer.
                            Defaults to 1.0 for every qubit in every layer.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): Rotation order for each qubit in each layer,
                            e.g., ('RZ', 'RX') or ('RX', 'RZ'). Defaults to ('RZ', 'RX') for all qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        if n_layers != 8:
            raise ValueError(f"n_layers must be 8 for an 80-dimensional input, got {n_layers}.")
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        
        # Set default offsets if not provided
        self.baseline_offsets: List[int] = baseline_offsets if baseline_offsets is not None else [5, 7]
        self.dynamic_offsets: List[int] = dynamic_offsets if dynamic_offsets is not None else [9, 11]
        
        # Set offset activation flags per layer
        if offset_flags is None:
            self.offset_flags: List[bool] = [True for _ in range(n_layers)]
        else:
            if len(offset_flags) != n_layers:
                raise ValueError(f"offset_flags must have {n_layers} elements, got {len(offset_flags)}.")
            self.offset_flags = offset_flags
        
        # Set layer-specific scaling factors
        if layer_scaling is None:
            self.layer_scaling: List[float] = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"layer_scaling must have {n_layers} elements, got {len(layer_scaling)}.")
            self.layer_scaling = layer_scaling
        
        # Set qubit-specific scaling factors for each layer
        if qubit_scaling_factors is None:
            self.qubit_scaling_factors: List[List[float]] = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(qubit_scaling_factors) != n_layers:
                raise ValueError(f"qubit_scaling_factors must have {n_layers} layers, got {len(qubit_scaling_factors)}.")
            for l in range(n_layers):
                if len(qubit_scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in qubit_scaling_factors must have {n_qubits} elements.")
            self.qubit_scaling_factors = qubit_scaling_factors
        
        # Set rotation orders for each qubit in each layer
        if rotation_orders is None:
            self.rotation_orders: List[List[Tuple[str, str]]] = [[('RZ', 'RX') for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"rotation_orders must have {n_layers} layers, got {len(rotation_orders)}.")
            for l in range(n_layers):
                if len(rotation_orders[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in rotation_orders must have {n_qubits} elements.")
                for order in rotation_orders[l]:
                    if order[0] not in ['RZ', 'RX'] or order[1] not in ['RZ', 'RX']:
                        raise ValueError(f"Invalid rotation order {order} in layer {l}. Allowed orders: ('RZ','RX') or ('RX','RZ').")
            self.rotation_orders = rotation_orders
        
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map using an 80-dimensional input.
        
        The input vector x (of shape (n_qubits * 8,)) is partitioned into 8 layers using a round-robin approach.
        In each layer l (0 ≤ l ≤ 7) and for each qubit j (0 ≤ j < n_qubits), the feature x[8*j+l] is encoded using
        two rotations. The rotation angle is computed as:
            angle = (layer_scaling[l] * qubit_scaling_factors[l][j]) * π * x[8*j+l]
        with the rotation order (either RZ→RX or RX→RZ) as specified in rotation_orders.
        
        After feature encoding, entanglement is applied in two blocks:
          1. Local entanglement:
             - Circular: Apply CNOT from qubit j to (j+1) mod n_qubits for all j.
             - Star-pattern: Apply CNOT from the hub qubit (default qubit 0) to every other qubit.
          2. Parallel offset entanglement:
             - Always apply baseline offsets from baseline_offsets (typically {5, 7}).
             - Conditionally, if offset_flags for the layer is True, apply additional offsets
               from dynamic_offsets (typically {9, 11}).
        
        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * 8,). For 10 qubits, x must have 80 elements.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected dimension {expected_dim}.")
        
        # Process each of the 8 layers
        for l in range(self.n_layers):
            # 1. Feature Encoding: Apply rotations for each qubit in layer l
            for j in range(self.n_qubits):
                feature_index = 8 * j + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]
                order = self.rotation_orders[l][j]
                
                # Apply the first rotation according to the specified order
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
            
            # 2. Entanglement Stage
            # Local entanglement
            # a. Circular entanglement: Apply CNOT from each qubit j to (j+1) mod n_qubits
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # b. Star-pattern entanglement: Apply CNOT from the hub qubit to every other qubit
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
            
            # Parallel offset entanglement block
            # a. Baseline offsets: Always applied using offsets from baseline_offsets
            for offset in self.baseline_offsets:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            
            # b. Dynamic offsets: Conditionally applied based on hardware noise calibration for layer l
            if self.offset_flags[l]:
                for offset in self.dynamic_offsets:
                    for j in range(self.n_qubits):
                        target = (j + offset) % self.n_qubits
                        qml.CNOT(wires=[j, target])
            
            # End of layer l. Additional calibration or scheduling routines could be inserted here if needed.
