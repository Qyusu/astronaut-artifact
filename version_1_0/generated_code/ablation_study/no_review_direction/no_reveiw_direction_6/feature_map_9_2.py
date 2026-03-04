import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class DynamicEntanglementGroupingHardwareAwareCalibrationFeatureMap(BaseFeatureMap):
    """Dynamic Entanglement Grouping with Hardware-Aware Calibration Feature Map.

    This feature map distributes an 80-dimensional input (obtained after PCA-reduction) into 8 layers using a round-robin scheme.
    For each layer l (l = 0,...,7) and each qubit j (j = 0,...,n_qubits-1), the feature x[8*j+l] is encoded via two rotations.
    The rotation angles are computed as (s_l * s_{l,j}) π x[8*j+l], where s_l and s_{l,j} are fixed, non-trainable scaling factors
    obtained offline and refined using robust statistical and hardware noise analyses. The order of rotations (either RZ then RX or RX then RZ)
    is predetermined based on higher-order statistical sensitivity assessments.

    Entanglement is applied in three stages:
      1. Circular entanglement: Nearest-neighbor CNOTs (from qubit j to (j+1) mod n_qubits).
      2. Star-pattern entanglement: Hub-based CNOTs (from a designated hub qubit to all other qubits).
      3. Dynamic offset entanglement: 
         - Primary offsets: Fixed offsets {5, 7} are applied.
         - Secondary offsets: Offsets {3, 11} are conditionally applied based on hardware noise thresholds.
           This is controlled by the parameter 'apply_secondary_offsets'.

    The overall circuit per layer is given by:
      Φ(x) = U_circ · U_star · U_offset^(dyn) · ( ⨂_{j=0}^{n_qubits-1} R_{η(l,j)}(s_l s_{l,j} π x[8*j+l]) R_{θ(l,j)}(s_l s_{l,j} π x[8*j+l]) )

    Note: Optional diagnostic and calibration routines may be incorporated externally to trigger adaptive adjustments in the grouping strategy.
    """
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 apply_secondary_offsets: bool = True,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None
                ) -> None:
        """Initialize the Dynamic Entanglement Grouping with Hardware-Aware Calibration Feature Map.
        
        Args:
            n_qubits (int): Number of qubits (for an 80-dimensional input with 8 layers, typically 10).
            n_layers (int, optional): Number of layers; must be 8 for an 80-dimensional input. Defaults to 8.
            hub (int, optional): Qubit index used as the hub in star-pattern entanglement. Defaults to 0.
            apply_secondary_offsets (bool, optional): If True, apply secondary offset entanglers with offsets {3, 11} based on hardware noise.
                                                      Defaults to True.
            layer_scaling (Optional[List[float]], optional): Scaling factors for each layer. If None, defaults to 1.0 for each layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): Qubit-specific scaling factors for each layer (n_layers x n_qubits).
                                                                           Defaults to 1.0 for every qubit.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): Specifies the rotation order for each qubit in each layer, e.g. ('RZ', 'RX') or ('RX', 'RZ').
                                                                               Defaults to ('RZ', 'RX') for all qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        if n_layers != 8:
            raise ValueError(f"n_layers must be 8 for an 80-dimensional input, got {n_layers}.")
        
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        self.apply_secondary_offsets: bool = apply_secondary_offsets
        
        # Initialize layer-specific scaling factors; default to 1.0 if not provided
        if layer_scaling is None:
            self.layer_scaling: List[float] = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"Expected layer_scaling to have {n_layers} elements, got {len(layer_scaling)}.")
            self.layer_scaling = layer_scaling
        
        # Initialize qubit-specific scaling factors (n_layers x n_qubits); default to 1.0 if not provided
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
        
        The input is divided into 8 layers using a round-robin scheme. For each layer l and qubit j, the feature x[8*j+l] is encoded via two rotations.
        The rotation angle is computed as:
            angle = (layer_scaling[l] * qubit_scaling_factors[l][j]) * π * x[8*j+l]
        The rotations are applied in the order specified by rotation_orders (either RZ then RX or RX then RZ).
        
        Entanglement is applied in the following stages for each layer:
          1. Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits.
          2. Star-pattern entanglement: CNOT from the hub qubit to every other qubit.
          3. Dynamic offset entanglement:
             - Primary block: Offsets {5, 7} are always applied.
             - Secondary block: Offsets {3, 11} are applied only if 'apply_secondary_offsets' is True.
            
        Args:
            x (np.ndarray): Input data vector of shape (n_qubits * 8,). For 10 qubits, x should have 80 elements.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match expected dimension {expected_dim}.")
        
        # Process each layer
        for l in range(self.n_layers):
            # Apply single-qubit rotations for layer l
            for j in range(self.n_qubits):
                feature_index = 8 * j + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]
                order = self.rotation_orders[l][j]
                
                # Apply the first rotation
                if order[0] == 'RZ':
                    qml.RZ(phi=angle, wires=j)
                elif order[0] == 'RX':
                    qml.RX(phi=angle, wires=j)
                else:
                    raise ValueError(f"Unsupported rotation {order[0]} for qubit {j} in layer {l}.")
                
                # Apply the second rotation
                if order[1] == 'RZ':
                    qml.RZ(phi=angle, wires=j)
                elif order[1] == 'RX':
                    qml.RX(phi=angle, wires=j)
                else:
                    raise ValueError(f"Unsupported rotation {order[1]} for qubit {j} in layer {l}.")
            
            # Entanglement operations
            # 1. Circular entanglement: nearest-neighbor connectivity
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # 2. Star-pattern entanglement: hub-based connectivity
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
            
            # 3. Dynamic offset entanglement
            # Primary group always applied: offsets {5, 7}
            for offset in [5, 7]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            
            # Secondary group: offsets {3, 11} applied conditionally
            if self.apply_secondary_offsets:
                for offset in [3, 11]:
                    for j in range(self.n_qubits):
                        target = (j + offset) % self.n_qubits
                        qml.CNOT(wires=[j, target])
            
            # Note: Additional diagnostic or adaptive recalibration routines could be inserted here externally.