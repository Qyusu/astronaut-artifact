import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SeedFeatureMap(BaseFeatureMap):
    """
    Higher-Order Interaction Map with Alternating Entanglement Topologies and Weighted Higher-Order Rotations

    This feature map encodes an 80-dimensional input vector by first dividing it into 8 groups of 10 features each.
    The circuit is executed on a 10-qubit device over 10 successive layers. In each layer, a specific group is
    selected (cyclically, using layer modulo 8). For each qubit (mapped to one feature within the group), the following
    sequence is applied:
      - RX(alpha * f), RZ(beta * f), and RY(gamma * f), where f (the feature) is normalized from [0, 1] to [-π, π].
      - A higher-order encoding rotation is added via an RX gate, whose rotation angle is computed as a weighted sum
        of three selected features from the group. The selected feature indices for qubit j are: j, (j+3)%10, and (j+6)%10,
        with fixed weights provided by PCA analysis (default weights average the three features).

    Between layers, a dynamic, PCA-informed permutation operator reorders the qubits (applied on odd-indexed layers)
    so that qubits encoding highly correlated features are brought into proximity. Moreover, an alternating entanglement
    block is applied at the end of each layer: a ring (nearest-neighbor CZ gates) topology on even layers and a fully
    connected CZ entanglement on odd layers. This design ensures both local and global correlations are efficiently
    promoted in the quantum state.

    The overall circuit is given by:

      |Φ(x)⟩ = ∏_{l=0}^{9} [ P^(l) · U_ent^(alt,l) · ( ⊗_{j=1}^{10} ( RX(α·x_{group*10+j}) · RZ(β·x_{group*10+j}) ·
                  RY(γ·x_{group*10+j}) · RX(κ·(w_{j1} x_{idx1} + w_{j2} x_{idx2} + w_{j3} x_{idx3}) ) ) ] |0⟩^(⊗10)

    where the group is selected as (l mod 8) and the indices for the higher-order rotation are given by:
      idx1 = group*10 + j, idx2 = group*10 + ((j+3) mod 10), idx3 = group*10 + ((j+6) mod 10).
    """
    def __init__(self, n_qubits: int, 
                 alpha: float = np.pi/4, 
                 beta: float = np.pi/4, 
                 gamma: float = np.pi/4, 
                 kappa: float = np.pi/8, 
                 weights: np.ndarray = None) -> None:
        """
        Initialize the Higher-Order Interaction Map feature map.

        Args:
            n_qubits (int): Number of qubits (expected to be 10).
            alpha (float): Scaling factor for the RX rotation encoding the primary feature (default: π/4).
            beta (float): Scaling factor for the RZ rotation (default: π/4).
            gamma (float): Scaling factor for the RY rotation (default: π/4).
            kappa (float): Scaling factor for the higher-order RX rotation (default: π/8).
            weights (np.ndarray): A (n_qubits x 3) array of weights for the higher-order rotation. If None, defaults to
                                  uniform weights (each equal to 1/3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.num_layers: int = 10
        self.alpha: float = alpha
        self.beta: float = beta
        self.gamma: float = gamma
        self.kappa: float = kappa
        if weights is None:
            # Default: every qubit uses equal weights for its three selected features
            self.weights = np.ones((self.n_qubits, 3)) / 3.0
        else:
            self.weights = weights

        # Precomputed PCA-informed permutation operator for dynamic reordering (example for 10 qubits)
        if self.n_qubits == 10:
            self.pca_perm: List[int] = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
        else:
            self.pca_perm = list(range(self.n_qubits))

    def apply_pca_permutation(self) -> None:
        """
        Apply a PCA-informed permutation operator to reorder qubits using SWAP gates.

        The permutation is defined by self.pca_perm, which maps the new positions to original wire indices.
        This method computes the corresponding inverse permutation and decomposes it into cycles, applying SWAP gates
        for each cycle longer than one.
        """
        n = self.n_qubits
        target = self.pca_perm  # target new order: position i should receive qubit from wire target[i]
        inv_perm = [0] * n
        for new_pos, original in enumerate(target):
            inv_perm[original] = new_pos

        visited = [False] * n
        for i in range(n):
            if not visited[i]:
                cycle = []
                current = i
                while not visited[current]:
                    visited[current] = True
                    cycle.append(current)
                    current = inv_perm[current]
                if len(cycle) > 1:
                    # Implement the cycle by swapping the first qubit with each of the others in the cycle
                    for j in range(1, len(cycle)):
                        qml.SWAP(wires=[cycle[0], cycle[j]])

    def entanglement_block(self, layer: int) -> None:
        """
        Apply an alternating entanglement topology based on the layer index.

        For even layers, a ring (nearest-neighbor CZ gates) is applied. For odd layers, a fully connected
        arrangement (CZ gates between every distinct pair) is enacted.
        """
        if layer % 2 == 0:
            # Even layer: ring entanglement
            for i in range(self.n_qubits):
                next_q = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_q])
        else:
            # Odd layer: fully connected entanglement
            for i in range(self.n_qubits):
                for j in range(i + 1, self.n_qubits):
                    qml.CZ(wires=[i, j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Higher-Order Interaction Map with Alternating Entanglement Topologies and
        Weighted Higher-Order Rotations.

        The 80-dimensional input vector is divided into 8 groups of 10 features each. For each of the 10 layers (l = 0,...,9):
          - A group is selected as group_idx = l mod 8. Each qubit j (0 <= j < 10) encodes the feature x[group_idx*10 + j]
            via a sequence of rotations: RX, RZ, RY, with rotation angles scaled by alpha, beta, and gamma respectively (after normalization
            from [0, 1] to [-π, π]).
          - An additional RX gate is applied for higher-order encoding. Its rotation angle is computed as
            kappa multiplied by a weighted sum of three features selected from the same group. The selected indices are:
            j, (j+3)%10, and (j+6)%10, with weights provided by self.weights.
          - On odd layers, a dynamic PCA-informed permutation operator is applied to reorder qubits.
          - An entanglement block with an alternating topology is applied: ring entanglement on even layers and fully
            connected entanglement on odd layers.

        Args:
            x (np.ndarray): Input data sample with shape (80,).
        """
        for l in range(self.num_layers):
            # Select group based on layer index (0 <= group < 8)
            group_idx = l % 8
            group_start = group_idx * 10
            
            # Apply local rotations on each qubit using the corresponding feature in the group
            for qubit in range(self.n_qubits):
                # Retrieve and normalize the primary feature for this qubit
                feature = x[group_start + qubit]
                norm_feature = (feature - 0.5) * 2 * np.pi
                
                qml.RX(phi=self.alpha * norm_feature, wires=[qubit])
                qml.RZ(phi=self.beta * norm_feature, wires=[qubit])
                qml.RY(phi=self.gamma * norm_feature, wires=[qubit])
                
                # Higher-order rotation: select three features from the same group
                idx1 = group_start + qubit
                idx2 = group_start + ((qubit + 3) % 10)
                idx3 = group_start + ((qubit + 6) % 10)
                feat1 = (x[idx1] - 0.5) * 2 * np.pi
                feat2 = (x[idx2] - 0.5) * 2 * np.pi
                feat3 = (x[idx3] - 0.5) * 2 * np.pi
                weighted_angle = (self.weights[qubit, 0] * feat1 + 
                                  self.weights[qubit, 1] * feat2 + 
                                  self.weights[qubit, 2] * feat3)
                qml.RX(phi=self.kappa * weighted_angle, wires=[qubit])
            
            # Apply dynamic PCA-informed permutation on odd layers
            if l % 2 == 1:
                self.apply_pca_permutation()
            
            # Apply alternating entanglement block
            self.entanglement_block(layer=l)
