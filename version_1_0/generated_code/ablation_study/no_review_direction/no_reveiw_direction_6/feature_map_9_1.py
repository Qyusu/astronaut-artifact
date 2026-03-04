import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class EnhancedMultiOffsetEntanglementAdvancedCalibrationFeatureMap(BaseFeatureMap):
    """Enhanced Multi-Offset Entanglement with Advanced Calibration Feature Map.
    
    This feature map divides an 80-dimensional input into 8 layers using a round-robin strategy so that for each layer l (l = 0,...,7)
    and each qubit j (j = 0,...,9), the feature x[8*j+l] is encoded. Each qubit undergoes two rotations (R_Z and R_X) with an angle computed as
        (s_l * s_{l,j}) * π * x[8*j+l],
    where s_l and s_{l,j} are fixed, non-trainable scaling factors derived offline via covariance and variance analyses and refined with ensemble metrics
    and hardware-specific noise characterization. Precomputed adaptive rotation ordering determines the optimal gate sequence for each qubit,
    typically either R_Z followed by R_X or vice versa.
    
    After the rotations, entanglement is applied in three stages:
      1. Circular entanglement: Applies a CNOT from qubit j to qubit (j+1) mod n_qubits.
      2. Star-pattern entanglement: Applies a CNOT from a designated hub qubit (default 0) to all other qubits.
      3. Enhanced offset entanglement: For fixed offsets in {3, 5, 7, 9, 11}, applies a CNOT from qubit j to qubit (j+offset) mod n_qubits.
    Optionally, if advanced calibration is enabled, an additional calibration entanglement block is applied to mitigate error propagation.
    
    The overall circuit is given by:
      Φ(x) = ∏_{l=0}^{7} [ U_circ · U_star · U_offset^(enh) · ( ⨂_{j=0}^{9} R_{γ(l,j)}(s_l s_{l,j} π x[8*j+l]) R_{δ(l,j)}(s_l s_{l,j} π x[8*j+l]) ) ]
    
    External calibration using simulated hardware noise profiles is recommended to fine-tune the predetermined offsets and rotation sequences.
    """
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 advanced_calibration: bool = False,
                 layer_scaling: Optional[List[float]] = None,
                 qubit_scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None) -> None:
        """Initialize the Enhanced Multi-Offset Entanglement with Advanced Calibration Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-dimensional input with 8 layers, this is typically 10.
            n_layers (int, optional): Number of layers; must be 8 for an 80-dimensional input. Defaults to 8.
            hub (int, optional): Qubit index to be used as the central hub in star-pattern entanglement. Defaults to 0.
            advanced_calibration (bool, optional): If True, applies an additional calibration entanglement block. Defaults to False.
            layer_scaling (Optional[List[float]], optional): Scaling factors for each layer. Defaults to 1.0 for each layer.
            qubit_scaling_factors (Optional[List[List[float]]], optional): Qubit-specific scaling factors for each layer. Defaults to 1.0 for every qubit.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): Defines the rotation ordering for each qubit in each layer,
                e.g. ('RZ', 'RX') or ('RX', 'RZ'). Defaults to ('RZ', 'RX') for all qubits.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        
        # Ensure that n_layers is 8 for the 80-dimensional input mapping
        if n_layers != 8:
            raise ValueError("n_layers must be 8 for an 80-dimensional input using round-robin assignment.")
        
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub
        self.advanced_calibration: bool = advanced_calibration
        
        # Initialize layer-specific scaling factors
        if layer_scaling is None:
            self.layer_scaling: List[float] = [1.0 for _ in range(n_layers)]
        else:
            if len(layer_scaling) != n_layers:
                raise ValueError(f"Expected layer_scaling to have {n_layers} elements, got {len(layer_scaling)}")
            self.layer_scaling = layer_scaling
        
        # Initialize qubit-specific scaling factors (n_layers x n_qubits)
        if qubit_scaling_factors is None:
            self.qubit_scaling_factors: List[List[float]] = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(qubit_scaling_factors) != n_layers:
                raise ValueError(f"Expected qubit_scaling_factors to have {n_layers} layers, got {len(qubit_scaling_factors)}")
            for l in range(n_layers):
                if len(qubit_scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in qubit_scaling_factors must have {n_qubits} elements.")
            self.qubit_scaling_factors = qubit_scaling_factors
        
        # Initialize rotation orders for each qubit in each layer
        if rotation_orders is None:
            self.rotation_orders: List[List[Tuple[str, str]]] = [[('RZ', 'RX') for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(rotation_orders) != n_layers:
                raise ValueError(f"Expected rotation_orders to have {n_layers} layers, got {len(rotation_orders)}")
            for l in range(n_layers):
                if len(rotation_orders[l]) != n_qubits:
                    raise ValueError(f"Layer {l} in rotation_orders must have {n_qubits} elements.")
                for order in rotation_orders[l]:
                    if order[0] not in ['RZ', 'RX'] or order[1] not in ['RZ', 'RX']:
                        raise ValueError(f"Invalid rotation order {order} in layer {l}. Allowed orders: ('RZ','RX') or ('RX','RZ').")
            self.rotation_orders = rotation_orders
        
    def feature_map(self, x: np.ndarray) -> None:
        """Build the quantum circuit for the feature map based on an 80-dimensional input.
        
        For each layer (l = 0,...,7) and each qubit (j = 0,...,n_qubits-1), the feature at index (8*j+l) is encoded using two rotations.
        The rotation angle is computed as:
            angle = (layer_scaling[l] * qubit_scaling_factors[l][j]) * π * x[8*j+l]
        The rotations are applied in the precomputed order for that qubit
        (either RZ then RX or RX then RZ).
        
        Entanglement is then applied in three stages:
          1. Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits
          2. Star-pattern entanglement: CNOT from the hub qubit to all other qubits
          3. Enhanced offset entanglement: For offsets in {3, 5, 7, 9, 11}, CNOT from qubit j to (j+offset) mod n_qubits
        Optionally, an additional calibration entanglement block is applied if advanced_calibration is enabled.
        
        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,). For 10 qubits, this should be (80,).
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")
        
        # Process each layer
        for l in range(self.n_layers):
            # Apply single-qubit rotations for layer l
            for j in range(self.n_qubits):
                feature_index = 8 * j + l
                angle = self.layer_scaling[l] * self.qubit_scaling_factors[l][j] * np.pi * x[feature_index]
                rot_order = self.rotation_orders[l][j]
                
                # First rotation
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
            
            # Entanglement operations
            # 1. Circular entanglement: nearest-neighbor connectivity
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # 2. Star-pattern entanglement: hub-based entanglement
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])
            
            # 3. Enhanced offset entanglement: fixed offsets in {3, 5, 7, 9, 11}
            for offset in [3, 5, 7, 9, 11]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
            
            # Optional: Additional calibration entanglement block
            if self.advanced_calibration:
                # Apply an extra calibration block with offset = 2
                for j in range(self.n_qubits):
                    target = (j + 2) % self.n_qubits
                    qml.CNOT(wires=[j, target])
        
        # External calibration using hardware noise profiles is recommended to fine-tune offsets and rotation sequences.
