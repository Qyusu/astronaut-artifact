import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class HierarchicalEnhancedAdaptiveFeatureMap(BaseFeatureMap):
    """Hierarchical Enhanced Adaptive Feature Map.

    This feature map processes an 80-dimensional normalized input by segmenting it into 8 layers using an
    adaptive overlapping sliding window scheme with variable strides. For each layer l (1 ≤ l ≤ 8), 10 features
    are selected according to the assignment function

        f(l, j) = 1 + Σₖ₌₁^(l-1) sₖ + (j - 1),

    where sₖ are the variable strides provided offline. In each layer, the selected features are encoded
    using fixed rotations with angles computed as (αₗ * π * x), where αₗ is a layer-specific scaling factor.
    For layers other than layer 5, the rotation sequence is R_Z followed by R_X, whereas in layer 5 an extra
    R_Y rotation is inserted between R_Z and R_X. Immediately after the rotations, a hierarchical compounded
    permutation operator (combining a cyclic shift, interleaving, and in selected layers an additional reversal)
    is applied to reorder the qubit registers. Local entanglement is then introduced via a hybrid scheme:
      - For odd layers (1-indexed odd) a sequential CNOT chain is applied.
      - For even layers (1-indexed even) a circular ControlledPhaseShift network is executed.
    Uniquely, layer 5 also receives an additional non-local entanglement module that applies fixed long-range
    CPHASE connections among predetermined qubit pairs. All parameters (scaling factors, strides, permutation
    patterns, and entanglement phase angles) are determined offline under Lipschitz bound constraints to ensure
    robustness against input perturbations.

    Overall, the circuit implements the transformation:

      Φ(x) = ∏ₗ₌₁⁸ [ U_{NL}^{(l)} · U_{ent}^{(l)} · U_{perm}^{(l)} · ( ⨂₍ⱼ₌₁¹⁰ R^{(l)}(αₗ π x_{f(l,j)}) ) ],

    where for layer l:
      - f(l, j) = 1 + Σₖ₌₁^(l-1) sₖ + (j - 1) (adapted here to 0-indexing as f(l,j) = sum(strides[0:l]) + j),
      - R^{(l)} = R_Z R_X for l ≠ 5, and R_Z R_Y R_X for l = 5,
      - U_{perm}^{(l)} is a hierarchical compounded permutation operator,
      - U_{ent}^{(l)} = { sequential CNOT chain if l is odd, circular ControlledPhaseShift if l is even }, and
      - U_{NL}^{(l)} = I for l ≠ 5; for l = 5, U_{NL}^{(5)} applies fixed long-range CPHASE gates on a predetermined set E.

    Hyperparameters:
      - n_qubits (int): Number of qubits in the circuit. Default is 10.
      - layers (int): Number of layers. Default is 8.
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors αₗ (length must equal layers).
                                      If None, defaults to an array of ones.
      - strides (List[int]): List of stride values sₖ for k = 1,...,layers-1 (length = layers - 1).
                               The required input dimension is window_size + sum(strides), with a fixed window_size of 10.
                               Default is [10, 10, 10, 10, 10, 10, 10] (resulting in a required dimension of 80).
      - layer_permutations (List[List[int]]): List of compounded permutation patterns for each layer,
                                               each a list of length n_qubits. If None (and n_qubits==10 and layers==8), a
                                               default set is used.
      - entangler_phase (float): Phase angle for ControlledPhaseShift gates in the local (hybrid) entanglement stage.
                                 Default is π/4.
      - non_local_phase (float): Phase angle for non-local entanglement applied in layer 5.
                                 Default is π/4.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 non_local_phase: float = np.pi/4) -> None:
        """Initialize the Hierarchical Enhanced Adaptive Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors αₗ for each layer (length must equal layers).
                                                    If None, defaults to ones.
            strides (List[int], optional): List of stride values for adaptive overlapping segmentation (length = layers - 1).
                                           If None, defaults to [10] * (layers - 1).
            layer_permutations (List[List[int]], optional): Compounded permutation patterns for each layer.
                                                              Each must be a list of length n_qubits.
                                                              If None and n_qubits == 10 and layers == 8, a default set is generated.
            entangler_phase (float, optional): Phase for local entanglement (CPHASE in even layers). Default is π/4.
            non_local_phase (float, optional): Phase for non-local entanglement in layer 5. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.non_local_phase: float = non_local_phase
        self.window_size: int = 10  # Fixed window size per layer

        # Initialize scaling factors αₗ; default to ones
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for adaptive segmentation; expected length is layers - 1
        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute the required input dimension
        self.required_dim: int = self.window_size + sum(self.strides)  # Should be 80 by default

        # Initialize layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],            # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],            # Layer 2: interleaving
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],            # Layer 3: reversal
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],            # Layer 4: cyclic shift by 3
                    [9, 7, 5, 3, 1, 0, 2, 4, 6, 8],            # Layer 5: compounded (includes extra reversal)
                    [6, 7, 8, 9, 0, 1, 2, 3, 4, 5],            # Layer 6: cyclic shift by 6
                    [1, 3, 5, 7, 9, 0, 2, 4, 6, 8],            # Layer 7: interleaving
                    [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]             # Layer 8: cyclic shift by 2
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

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum feature map circuit.
        
        The input x is a 1D numpy array representing the pre-ordered feature vector. Only the first 'required_dim'
        features are used (default is 80). For each layer l (0-indexed):
          - A sliding window of 10 features is extracted starting at index sum(strides[0:l]).
          - Each feature is encoded using rotations with angles = scaling_factors[l] * π * x[f], where f = sum(strides[:l]) + j.
            For layer 5 (l == 4), the rotation sequence is R_Z, R_Y, R_X; for all other layers, it is R_Z, R_X.
          - A hierarchical compounded permutation operator is applied via SWAP gates using the layer-specific permutation.
          - Local entanglement is applied: sequential CNOT chain for odd (1-indexed) layers and circular CPHASE network for even layers.
          - Additionally, in layer 5 (l == 4), a non-local entanglement module is applied that
            introduces fixed long-range CPHASE gates on a predetermined set E.
        
        Args:
            x (np.ndarray): Input data array with length at least {req}.
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the first 'required_dim' features of x
        x_used = x[:self.required_dim]

        # Process each layer
        for l in range(self.layers):
            # Determine base index for layer l using the adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Data encoding
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                if (l + 1) == 5:  # Layer 5 (1-indexed): use R_Z, then R_Y, then R_X
                    qml.RZ(phi=angle, wires=[j])
                    qml.RY(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
                else:
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply hierarchical compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: Local entanglement U_ent^(l)
            if (l + 1) % 2 == 1:  # Odd-numbered layers (1,3,5,7): sequential CNOT chain
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:  # Even-numbered layers (2,4,6,8): circular ControlledPhaseShift network
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])
            
            # Step 4: In layer 5 (l == 4), apply additional non-local entanglement U_NL^(5)
            if (l + 1) == 5:
                self._apply_non_local_entanglement()

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a compounded permutation to the qubit register using SWAP gates.
        
        The permutation is decomposed into cycles. For each cycle, a series of SWAP gates is applied to reorder the
        qubits according to the given permutation pattern.
        
        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation. For each index i,
                                       permutation[i] specifies the target position for the qubit originally at i.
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

    def _apply_non_local_entanglement(self) -> None:
        """Apply the fixed non-local entanglement module U_NL for layer 5.
        
        This module introduces long-range controlled-phase connections among predetermined qubit pairs.
        The default set E of qubit pairs is chosen based on global correlation and hardware noise considerations:
            E = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        Each pair receives a ControlledPhaseShift gate with phase = non_local_phase.
        """
        E = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]
        for (u, v) in E:
            qml.ControlledPhaseShift(phi=self.non_local_phase, wires=[u, v])
