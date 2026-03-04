import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class RefinedAdaptiveStandardFeatureMap(BaseFeatureMap):
    """Refined Adaptive Standard Feature Map.
    
    This feature map adaptively segments an 80-dimensional normalized input into 8 overlapping layers using
a sliding window with variable strides. For each layer, 10 features are selected according to the assignment
    function (with 0-index adjustment):

        f(l, j) = (sum(strides[0:l]) + j)

    where strides is a list of layer-dependent stride values (length = layers - 1). Each selected feature
    is encoded using fixed R_Z and R_X rotations with rotation angles computed as

        angle = αₗ * π * x

    where αₗ is a layer-specific scaling factor determined offline. After encoding, a hierarchical compounded
    permutation operator is applied that first performs a cyclic shift, then an interleaving, and in selected
    layers an additional reversal, thus reordering the qubits to disrupt residual correlations and optimize
    performance under hardware connectivity constraints.

    Local entanglement is implemented via a hybrid scheme: in odd-numbered layers (1, 3, 5, 7) a sequential
    CNOT chain is applied, while in even-numbered layers (2, 4, 6, 8) a circular ControlledPhaseShift network
    is used. Furthermore, only layer 5 (1-indexed, i.e. index 4 in 0-indexing) incorporates a selective non-local
    entanglement module that applies a fixed set of long-range CPHASE gates between predetermined qubit pairs,
    capturing global correlations. All parameters (scaling factors, strides, permutation patterns, and entanglement
    parameters) are determined offline to ensure robustness under Lipschitz bound constraints.

    The overall circuit implements the transformation:

        Φ(x) = ∏ₗ₌₁⁸ [ U_{NL}^{(l)}  U_{ent}^{(l)}  U_{perm}^{(l)}  ( ⨂₍ⱼ₌₁¹⁰ R_Z(αₗ π x_{f(l,j)}) R_X(αₗ π x_{f(l,j)}) ) ],

    where U_{NL}^{(l)} = I for l ≠ 5, and for l = 5 it consists of a fixed set of long-range CPHASE connections.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 non_local_phase: float = np.pi/4,
                 non_local_pairs: Optional[dict] = None) -> None:
        """Initialize the Refined Adaptive Standard Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Layer-specific scaling factors αₗ (array of length 'layers').
                                                     If None, defaults to an array of ones.
            strides (List[int], optional): List of stride values sₖ (length layers - 1) for adaptive overlapping segmentation.
                                           The required input dimension becomes window_size + sum(strides). For 8 layers and an 80-
                                           dimensional input, a default is [10, 10, 10, 10, 10, 10, 10].
            layer_permutations (List[List[int]], optional): Compounded permutation patterns for each layer (each a list of
                                                              length n_qubits). Defaults are used if None and n_qubits==10
                                                              and layers==8.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift in the local entanglement stage.
                                               Default is π/4.
            non_local_phase (float, optional): Phase angle for long-range CPHASE in the non-local entanglement module.
                                               Default is π/4.
            non_local_pairs (dict, optional): Dictionary mapping layer numbers (1-indexed) to lists of qubit pairs for
                                              non-local entanglement. Defaults to a fixed set for layer 5 if None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.non_local_phase: float = non_local_phase
        self.window_size: int = 10  # Each layer encodes 10 features

        # Set scaling factors; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for adaptive overlapping segmentation; expected length is layers - 1
        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)  # Default: non-overlapping segments (10+70=80)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                if self.window_size + sum(strides) != 80:
                    raise ValueError(f"The sum of strides plus window size must equal 80 (got {self.window_size + sum(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute the required input dimension
        self.required_dim: int = self.window_size + sum(self.strides)  # Should be 80 by default

        # Set layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],            # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],            # Layer 2: interleaving
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],            # Layer 3: reversal
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],            # Layer 4: cyclic shift by 3
                    [2, 5, 8, 1, 4, 7, 0, 3, 6, 9],            # Layer 5: compounded permutation
                    [8, 6, 4, 2, 0, 1, 3, 5, 7, 9],            # Layer 6: cyclic shift by 6
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],            # Layer 7: identity
                    [5, 7, 9, 0, 2, 4, 6, 8, 1, 3]             # Layer 8: mixed permutation
                ]
            else:
                self.layer_permutations = [list(range(n_qubits)) for _ in range(layers)]
        else:
            if len(layer_permutations) != layers:
                raise ValueError(f"layer_permutations must be a list of {layers} permutations (got {len(layer_permutations)}).")
            for perm in layer_permutations:
                if len(perm) != n_qubits:
                    raise ValueError(f"Each permutation must have length equal to n_qubits ({n_qubits}).")
            self.layer_permutations = layer_permutations

        # Set non-local entanglement pairs for layer 5 (1-indexed) only
        if non_local_pairs is None:
            if n_qubits == 10 and layers == 8:
                self.non_local_pairs = {5: [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]}
            else:
                self.non_local_pairs = {}
        else:
            self.non_local_pairs = non_local_pairs

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The input x is a 1D numpy array representing the pre-ordered feature vector. Only the first
        {req} features are used. An error is raised if x has fewer features than required.
        
        For each layer l (0-indexed):
          - Extract a sliding window of 10 features starting at index sum(strides[0:l]).
          - Encode each feature via R_Z and R_X rotations with angle = scaling_factors[l] * π * x[f],
            where f = sum(strides[:l]) + j for j in 0,...,9.
          - Apply a hierarchical compounded permutation operator U_perm^(l) via SWAP gates (using the layer-specific permutation).
          - Apply local entanglement: for odd-numbered layers (1,3,5,7) sequential CNOT and for even-numbered layers (2,4,6,8)
            a circular ControlledPhaseShift network is executed.
          - Additionally, if the layer number (1-indexed) is 5, apply a non-local entanglement module U_NL^(5)
            using fixed long-range CPHASE gates on predetermined qubit pairs.
        
        Args:
            x (np.ndarray): Input data array with length at least {req}.
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the required dimension from x
        x_used = x[:self.required_dim]
        
        # Process each layer sequentially
        for l in range(self.layers):
            # Compute base index for layer l through adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Data encoding - apply R_Z and R_X rotations for each of the 10 features
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply hierarchical compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: Apply local entanglement U_ent^(l)
            # Odd-numbered layers (1,3,5,7) use sequential CNOT; even-numbered layers (2,4,6,8) use circular CPHASE
            if (l + 1) % 2 == 1:
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])
            
            # Step 4: If this is layer 5 (1-indexed), apply non-local entanglement U_NL^(5)
            if (l + 1) in self.non_local_pairs:
                for (u, v) in self.non_local_pairs[l + 1]:
                    qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a compounded permutation to the qubit register using SWAP gates.
        
        The permutation is decomposed into cycles, and for each cycle a sequence of SWAP gates is applied
        to reorder the qubits as specified by the permutation.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation; for each index i,
                                       permutation[i] indicates the target position for the qubit originally at i.
        """
        visited = [False] * self.n_qubits
        for i in range(self.n_qubits):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = permutation[j]
                if len(cycle) > 1:
                    for k in range(len(cycle) - 1):
                        qml.SWAP(wires=[cycle[k], cycle[k + 1]])
