import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List, Tuple, Optional


class QubitAdaptiveRotationSequencingFeatureMap(BaseFeatureMap):
    """
    Qubit-Adaptive Rotation Sequencing with Parallelized Offset Entanglement Block Feature Map.

    This feature map encodes an 80-dimensional input (obtained via PCA reduction) into 8 layers using a round-robin scheme. 
    In each layer l (l = 0,...,7), the feature x[8*j+l] is assigned to qubit j (j = 0,...,9). Each qubit is modulated by a predetermined 
    scaling factor s[l][j] that adjusts the rotation angles, and its rotation order is defined by an adaptive pair of rotations, 
    (γ(l,j), δ(l,j)), which specify whether to apply RZ followed by RX or vice versa. These parameters are determined offline via 
    sensitivity and variance analysis.

    Following the adaptive rotation stage, the entanglement process is consolidated into a single parallelized block defined as:
      U_parallel_off = U_circ x U_star x U_offset
    where:
      - U_circ is the circular entangler connecting each qubit to its nearest neighbor (CNOT from qubit j to (j+1) mod n_qubits),
      - U_star is the star-pattern entangler that connects a central hub qubit (default qubit 0) to all other qubits,
      - U_offset is a block of offset entanglers applied in parallel with offsets of 3, 5, 7, and 9 (mod n_qubits) to capture multi-scale correlations.

    The overall circuit implements these operations for each of the 8 layers, resulting in a composite feature mapping transformation.
    """
    def __init__(self,
                 n_qubits: int,
                 n_layers: int = 8,
                 hub: int = 0,
                 scaling_factors: Optional[List[List[float]]] = None,
                 rotation_orders: Optional[List[List[Tuple[str, str]]]] = None) -> None:
        """
        Initialize the Qubit-Adaptive Rotation Sequencing feature map.

        Args:
            n_qubits (int): Number of qubits in the quantum circuit (e.g., 10).
            n_layers (int, optional): Number of layers to partition the input. For an 80-dimensional input, n_layers should be 8.
            hub (int, optional): The hub qubit used in the star-pattern entanglement. Default is 0.
            scaling_factors (Optional[List[List[float]]], optional): A 2D list of scaling factors with shape (n_layers, n_qubits).
                      If None, a default scaling factor of 1.0 is used for all qubits and layers.
            rotation_orders (Optional[List[List[Tuple[str, str]]]], optional): A 2D list of rotation orders with shape (n_layers, n_qubits),
                      where each element is a tuple (first_rotation, second_rotation) with allowed values 'RZ' or 'RX'.
                      If None, each qubit in every layer is assigned the default order ('RZ', 'RX').
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = n_layers
        self.hub: int = hub

        # Initialize scaling factors for each layer and qubit
        if scaling_factors is None:
            # Default: use scaling factor of 1.0 for every qubit in every layer
            self.scaling_factors = [[1.0 for _ in range(n_qubits)] for _ in range(n_layers)]
        else:
            if len(scaling_factors) != n_layers:
                raise ValueError(f"Expected scaling_factors to have {n_layers} layers, got {len(scaling_factors)}")
            for l in range(n_layers):
                if len(scaling_factors[l]) != n_qubits:
                    raise ValueError(f"Expected scaling_factors[{l}] to have {n_qubits} elements, got {len(scaling_factors[l])}")
            self.scaling_factors = scaling_factors

        # Initialize rotation orders for each qubit in each layer
        if rotation_orders is None:
            # Default: use ('RZ', 'RX') for every qubit in every layer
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

        The 80-dimensional input is partitioned into layers using a round-robin assignment such that for each layer l and qubit j,
        the feature x[8*j+l] is encoded via two sequential rotations. The rotation angle for qubit j in layer l is computed as:
            angle = scaling_factors[l][j] * π * x[8*j+l]

        The rotation order for qubit j in layer l is defined by a pair (γ, δ),
        where the first rotation is applied as specified by γ and the second by δ. Allowed rotations are RZ and RX.

        After the rotation stage, the entanglement block is applied, comprising:
          1. Circular entanglement: CNOT from qubit j to (j+1) mod n_qubits.
          2. Star-pattern entanglement: CNOT from the hub qubit to every other qubit.
          3. Parallelized offset entanglement: For each offset in {3, 5, 7, 9}, apply CNOT from qubit j to (j+offset) mod n_qubits.
             (These offset entanglers are assumed to be executed concurrently if hardware scheduling permits.)

        Args:
            x (np.ndarray): Input data vector with shape (n_qubits * n_layers,), e.g., 80 for 10 qubits and 8 layers.
        """
        expected_dim = self.n_qubits * self.n_layers
        if x.shape[0] != expected_dim:
            raise ValueError(f"Input feature dimension {x.shape[0]} does not match the expected dimension {expected_dim}.")

        for l in range(self.n_layers):
            # Apply qubit-specific adaptive rotations for layer l
            for j in range(self.n_qubits):
                feature_index = j * self.n_layers + l  # Round-robin assignment: x[8*j+l]
                angle = self.scaling_factors[l][j] * np.pi * x[feature_index]
                rotation_pair = self.rotation_orders[l][j]

                # Apply the first rotation based on the adaptive order
                if rotation_pair[0] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rotation_pair[0] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rotation_pair[0]} at layer {l}, qubit {j}.")

                # Apply the second rotation based on the adaptive order
                if rotation_pair[1] == 'RZ':
                    qml.RZ(phi=angle, wires=[j])
                elif rotation_pair[1] == 'RX':
                    qml.RX(phi=angle, wires=[j])
                else:
                    raise ValueError(f"Unsupported rotation {rotation_pair[1]} at layer {l}, qubit {j}.")

            # Consolidated entanglement block for layer l
            # Block 1: Circular entanglement (nearest-neighbor connectivity)
            for j in range(self.n_qubits):
                target = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])

            # Block 2: Star-pattern entanglement (hub-based global connectivity)
            for j in range(self.n_qubits):
                if j != self.hub:
                    qml.CNOT(wires=[self.hub, j])

            # Block 3: Parallelized offset entanglement with offsets 3, 5, 7, and 9
            for offset in [3, 5, 7, 9]:
                for j in range(self.n_qubits):
                    target = (j + offset) % self.n_qubits
                    qml.CNOT(wires=[j, target])
