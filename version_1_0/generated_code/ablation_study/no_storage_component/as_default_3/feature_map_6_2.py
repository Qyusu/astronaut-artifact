import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class BlockBridgeAggregatedAlternatingFeatureMap(BaseFeatureMap):
    """Block-Bridge Aggregated Alternating Feature Map class.

    This feature map processes an 80-dimensional PCA-reduced MNIST input by partitioning the features into
    10 disjoint groups (each containing 8 features) so that each qubit uniquely encodes one group. In each reuploading
    layer, fixed R_z and R_y rotations are applied to each qubit with rotation angles computed as linear combinations
    of the respective group features, scaled by offline-calibrated factors. The circuit alternates its entanglement scheme
    over the layers: odd layers employ a ring topology to capture localized pairwise correlations, while even layers
    use a balanced binary tree structure to synthesize more global interactions.

    In the final aggregation stage, the 10 qubits are divided into two blocks (each of 5 qubits). Within each block, a
    balanced internal aggregation (via a balanced binary tree entanglement) fuses local information. Then, a bridging
    operation merges the two blocks: a fixed R_z rotation (with an offline-calibrated angle) is applied to offset systematic
    phase errors, followed by a fixed CNOT gate between representative qubits from each block.

    The overall unitary implemented is given by:
      |Φ(x)⟩ = [ R_z(θ_bridge) · CNOT ] · [ U_block · ∏_(l=1)^L U_ent^(l) ( ⨂_(q=1)^10 R_z(b^(l)_(q,z) ∑_(i∈G_q) x_i) R_y(b^(l)_(q,y) ∑_(i∈G_q) x_i) ) ] |0⟩,
    where G_q denotes the disjoint feature group for qubit q.

    Attributes:
        n_qubits (int): Number of qubits (default 10).
        layers (int): Number of reuploading layers in the circuit.
        weight_y (np.ndarray): Fixed coefficients for R_y rotations with shape (layers, n_qubits).
        weight_z (np.ndarray): Fixed coefficients for R_z rotations with shape (layers, n_qubits).
        bridge_angle (float): Calibration angle for the fixed R_z rotation during the bridging operation.
    """
    def __init__(self, n_qubits: int = 10, layers: int = 2,
                 weight_y: np.ndarray = None, weight_z: np.ndarray = None,
                 bridge_angle: float = 0.0) -> None:
        """Initialize the Block-Bridge Aggregated Alternating Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            layers (int, optional): Number of reuploading layers. Defaults to 2.
            weight_y (np.ndarray, optional): Coefficients for R_y rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            weight_z (np.ndarray, optional): Coefficients for R_z rotations with shape (layers, n_qubits).
                                             Defaults to an array of ones.
            bridge_angle (float, optional): Fixed R_z rotation angle applied during the bridging operation.
                                            Defaults to 0.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.layers = layers
        self.bridge_angle = bridge_angle

        # Ensure that 80 features can be evenly partitioned among the qubits
        if 80 % self.n_qubits != 0:
            raise ValueError("n_qubits must evenly divide 80 for disjoint feature grouping.")
        self.group_size = 80 // self.n_qubits  # Each group contains 8 features

        # Set default fixed coefficients if not provided
        if weight_y is None:
            self.weight_y = np.ones((self.layers, self.n_qubits))
        else:
            if weight_y.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_y must have shape (layers, n_qubits)")
            self.weight_y = weight_y

        if weight_z is None:
            self.weight_z = np.ones((self.layers, self.n_qubits))
        else:
            if weight_z.shape != (self.layers, self.n_qubits):
                raise ValueError("weight_z must have shape (layers, n_qubits)")
            self.weight_z = weight_z

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Block-Bridge Aggregated Alternating Feature Map.

        The 80-dimensional input is split into 10 disjoint groups (each of size 8). For each layer l:
          1. Each qubit q is encoded by applying R_z and R_y rotations with angles computed as:
                 θ^(l)_(q,z) = weight_z[l, q] * (∑_(i in G_q) x_i),
                 θ^(l)_(q,y) = weight_y[l, q] * (∑_(i in G_q) x_i).
          2. An entanglement block is applied:
                 - If l is odd (1-indexed): a ring topology using CNOT gates connects each qubit with its neighbor.
                 - If l is even: a balanced binary tree entanglement is applied over all qubits.
        After processing all layers, a final aggregation stage is performed:
          3. The qubits are divided into two blocks (block1: qubits 0-4, block2: qubits 5-9).
             Within each block, a balanced binary tree entanglement aggregates local information.
          4. A bridging operation merges the two blocks: a fixed R_z rotation with angle bridge_angle is applied (to
             offset systematic phase errors), followed by a CNOT gate between representative qubits from block1 and block2.

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be of shape (80,).")

        # Process each reuploading layer
        for layer in range(self.layers):
            # Local encoding: apply R_z and R_y rotations on each qubit
            for q in range(self.n_qubits):
                start_idx = q * self.group_size
                end_idx = (q + 1) * self.group_size
                group_sum = float(np.sum(x[start_idx:end_idx]))
                theta_z = self.weight_z[layer, q] * group_sum
                theta_y = self.weight_y[layer, q] * group_sum
                qml.RZ(phi=theta_z, wires=[q])
                qml.RY(phi=theta_y, wires=[q])
            
            # Entanglement block for layer 'layer': alternating between ring and balanced binary tree
            effective_layer = layer + 1  # 1-indexed layer number
            if effective_layer % 2 == 1:
                # Odd layer: ring topology
                for q in range(self.n_qubits):
                    next_q = (q + 1) % self.n_qubits
                    qml.CNOT(wires=[q, next_q])
            else:
                # Even layer: balanced binary tree entanglement
                leaves = list(range(self.n_qubits))
                while len(leaves) > 1:
                    new_leaves = []
                    for i in range(0, len(leaves) - 1, 2):
                        control = leaves[i]
                        target = leaves[i + 1]
                        qml.CNOT(wires=[control, target])
                        new_leaves.append(control)
                    if len(leaves) % 2 == 1:
                        new_leaves.append(leaves[-1])
                    leaves = new_leaves
        
        # Final Aggregation Stage: Block-level internal aggregation and bridging
        # Divide qubits into two blocks: block1 (qubits 0-4) and block2 (qubits 5-9)
        block1 = list(range(0, self.n_qubits // 2))
        block2 = list(range(self.n_qubits // 2, self.n_qubits))

        # Aggregation within each block via balanced binary tree entanglement
        for block in [block1, block2]:
            leaves = block.copy()
            while len(leaves) > 1:
                new_leaves = []
                for i in range(0, len(leaves) - 1, 2):
                    control = leaves[i]
                    target = leaves[i + 1]
                    qml.CNOT(wires=[control, target])
                    new_leaves.append(control)
                if len(leaves) % 2 == 1:
                    new_leaves.append(leaves[-1])
                leaves = new_leaves
        
        # Bridging operation: merge the two aggregated blocks
        # Apply a fixed R_z rotation to the representative of block1 to offset phase errors
        rep_block1 = block1[0]
        rep_block2 = block2[0]
        qml.RZ(phi=self.bridge_angle, wires=[rep_block1])
        qml.CNOT(wires=[rep_block1, rep_block2])
