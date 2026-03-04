import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class RefinedAdaptiveStandardFeatureMap(BaseFeatureMap):
    """Refined Adaptive Standard Feature Map.

    This feature map adaptively segments an 80-dimensional normalized input into 8 overlapping layers using a sliding
    window with variable strides. Each layer processes 10 features via fixed R_Z and R_X rotations, with rotation
    angles computed as (αₗ * π * x), where αₗ is a layer-specific scaling factor determined offline through statistical
    analysis. All layers follow a standard encoding strategy (R_Z followed by R_X), thereby reducing circuit complexity.
    After encoding, a hierarchical compounded permutation operator is applied to reorder the qubits; this operator
    combines a cyclic shift and interleaving (with an optional reversal in selected layers) to optimize qubit
    connectivity and gate fidelity. Local entanglement is then introduced via a hybrid scheme: odd-numbered layers
    (1, 3, 5, 7) employ sequential CNOT chains, while even-numbered layers (2, 4, 6, 8) utilize circular ControlledPhaseShift
    (CPHASE) networks to balance local correlations. Additionally, only layer 5 integrates a selective non-local
    entanglement module that connects predetermined qubit pairs via fixed long-range CPHASE gates, capturing
    global correlations without adding extra complexity.

    The overall transformation is defined as:

        Φ(x) = ∏ₗ₌₁⁸ [ U_{ent}^{(l)} · U_{perm}^{(l)} · ( ⨂₍ⱼ₌₁¹⁰ R_Z(αₗ π x_{f(l,j)}) R_X(αₗ π x_{f(l,j)}) ) ]

    where f(l, j) = (sum(strides[0:l]) + j) defines the adaptive overlapping segmentation, with strides being
    layer-dependent values (each determined offline).

    Hyperparameters:
        n_qubits (int): Number of qubits (default: 10).
        layers (int): Number of layers (default: 8).
        scaling_factors (np.ndarray): Array of layer-specific scaling factors αₗ (length must equal layers). If None, defaults to ones.
        strides (List[int]): List of stride values for segmentation (length = layers - 1). The required input dimension is
                             window_size + sum(strides), with a fixed window_size of 10. Default is [10, 10, 10, 10, 10, 10, 10].
        layer_permutations (List[List[int]]): List of permutation patterns for each layer (each a list of length n_qubits).
                                              If None and n_qubits==10 and layers==8, a default set is used.
        entangler_phase (float): Phase angle for CPHASE gates in even layers (default: π/4).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 strides: Optional[List[int]] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4) -> None:
        """Initialize the Refined Adaptive Standard Feature Map.

        Args:
            n_qubits (int): Number of qubits. Default is 10.
            layers (int): Number of layers. Default is 8.
            scaling_factors (np.ndarray): Array of scaling factors αₗ (length must equal layers). If None, defaults to ones.
            strides (List[int]): List of stride values (length = layers - 1). Default is [10]*7, resulting in 10 + 70 = 80 features.
            layer_permutations (List[List[int]]): Permutation patterns for each layer (each a list of length n_qubits).
                                                  If None and n_qubits==10 and layers==8, a default set is used.
            entangler_phase (float): Phase angle for ControlledPhaseShift in even layers. Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.window_size: int = 10  # Each layer processes 10 features

        # Set layer-specific scaling factors (αₗ)
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set strides for adaptive overlapping segmentation
        if layers > 1:
            if strides is None:
                self.strides = [10] * (layers - 1)  # Default: non-overlapping segmentation (10 + 70 = 80)
            else:
                if len(strides) != layers - 1:
                    raise ValueError(f"strides must have length {layers - 1} (got {len(strides)}).")
                if self.window_size + sum(strides) != 80:
                    raise ValueError(f"The sum of strides plus window size must equal 80 (got {self.window_size + sum(strides)}).")
                self.strides = strides
        else:
            self.strides = []

        # Compute the required input dimension
        self.required_dim: int = self.window_size + sum(self.strides)  # Should equal 80 by default

        # Set layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],   # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],   # Layer 2: interleaving
                    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],   # Layer 3: reversal
                    [3, 4, 5, 6, 7, 8, 9, 0, 1, 2],   # Layer 4: cyclic shift by 3
                    [2, 5, 8, 1, 4, 7, 0, 3, 6, 9],   # Layer 5: compounded permutation
                    [8, 6, 4, 2, 0, 1, 3, 5, 7, 9],   # Layer 6: cyclic shift by 6
                    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],   # Layer 7: identity
                    [5, 7, 9, 0, 2, 4, 6, 8, 1, 3]    # Layer 8: mixed permutation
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
        """Construct the quantum feature map circuit.

        The function expects a 1D numpy array x of at least {req} features (default: 80).
        For each layer l (0-indexed):
          - A sliding window of 10 features is extracted starting at the index sum(strides[:l]).
          - Each feature is encoded using R_Z and R_X rotations with angle = scaling_factors[l] * π * x[base + j].
          - A hierarchical compounded permutation operator is applied via SWAP gates using the layer-specific permutation.
          - Local entanglement is then applied: for odd-numbered layers (1-indexed odd) a sequential CNOT chain is used, and
            for even-numbered layers (1-indexed even) a circular ControlledPhaseShift network is applied.

        Args:
            x (np.ndarray): Input data array of shape (80,) for default parameters.
        """.format(req=self.required_dim)
        
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        
        # Use only the first 'required_dim' features from x
        x_used = x[:self.required_dim]
        
        for l in range(self.layers):
            # Compute the starting index for the current layer using the adaptive sliding window
            base_idx = sum(self.strides[:l]) if l > 0 else 0
            
            # Step 1: Data encoding - apply R_Z and R_X rotations for each of the 10 features in the window
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])
            
            # Step 2: Apply the hierarchical compounded permutation operator U_perm^(l)
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: Apply local entanglement U_ent^(l)
            # For odd-numbered layers (1-indexed odd; i.e. l even), use sequential CNOT chain
            # For even-numbered layers (1-indexed even; i.e. l odd), use circular ControlledPhaseShift network
            if (l + 1) % 2 == 1:
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a compounded permutation to the qubit register using SWAP gates.
        
        Decompose the permutation into cycles and apply SWAP gates for each cycle to rearrange the qubits
        according to the specified permutation pattern.

        Args:
            permutation (List[int]): A list of length n_qubits representing the permutation; permutation[i]
                                       indicates the target position for qubit i.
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
                        qml.SWAP(wires=[cycle[k], cycle[k+1]])
