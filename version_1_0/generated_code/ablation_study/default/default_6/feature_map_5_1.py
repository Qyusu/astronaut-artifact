import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

from typing import Optional, List


class TailoredRotationAndPermutationFeatureMap(BaseFeatureMap):
    """Tailored Rotation and Permutation Feature Map.

    This feature map embeds an input vector into a quantum circuit using a layered scheme with overlapping sliding windows.
    The 80-dimensional input is conceptually divided into layers, where each layer extracts a window of features which --
    due to a sliding (and overlapping) window -- may share features with neighboring layers.

    For each layer l (1 ≤ l ≤ layers), the following operations are performed on the selected window of 10 features:
      1. Data Encoding: Each feature is encoded by two successive rotations with angles computed as
         (δ_l * π * x). For odd-numbered layers (l odd), the rotations are R_Z followed by R_X;
         for even-numbered layers (l even), the rotations are R_Y followed by R_Z.
      2. Permutation: A layer-specific compounded permutation operator, P^(l), is applied to reorder the qubit registers.
         This operator is designed to combine cyclic shift and interleaving, thereby enhancing inter-layer correlations.
      3. Optional Three-Qubit Interaction: A fixed, non-trainable three-qubit interaction module (realized via Toffoli gates)
         can be applied after the permutation to enforce additional multi-qubit correlations. This module is applied only if
         the 'use_three_qubit_interaction' flag is True; otherwise, it acts as the identity.
      4. Entanglement: A hybrid entanglement operation is then applied. For odd-numbered layers, a sequential CNOT chain
         (linking adjacent qubits) is used, while for even-numbered layers a circular ControlledPhaseShift (CPHASE)
         network (coupling each qubit to its neighbor) is executed.

    The overall transformation per layer l is given by:

      Φ^(l)(x) = U_ent^(l)  [ U_int^(l) ]  U_perm^(l)  (⊗_{j=1}^{10} R^{(l)}(δ_l π x_{f(l,j)}) )

    where f(l,j) = (l * window_step + j) selects the feature index from x (with a sliding window of size 10),
    and R^(l) = { R_Z R_X  if l is odd,  R_Y R_Z if l is even }.

    Hyperparameters:
      - n_qubits (int): Number of qubits. Default is 10.
      - layers (int): Number of layers. Default is 8.
      - scaling_factors (np.ndarray): Array of layer-specific scaling factors δ_l (length must equal layers).
                                      If None, defaults to an array of ones.
      - layer_permutations (List[List[int]]): List of fixed permutation patterns for each layer.
                                               Each permutation is a list of length n_qubits. If None and n_qubits==10 and layers==8,
                                               a diverse set of default compounded permutations is used.
      - entangler_phase (float): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
      - use_three_qubit_interaction (bool): If True, applies a fixed three-qubit (Toffoli) interaction module between
                                             the permutation and entanglement stages. Default is False.
      - window_step (int): The step size for the sliding window. The window size is fixed at 10 features per layer.
                           The required input dimension is then (layers - 1) * window_step + 10.
                           To enable overlapping segments, window_step should be less than 10. Default is 8.

    Note: If the input x has more features than required, only the first required number of features are used.
    """

    def __init__(self,
                 n_qubits: int = 10,
                 layers: int = 8,
                 scaling_factors: Optional[np.ndarray] = None,
                 layer_permutations: Optional[List[List[int]]] = None,
                 entangler_phase: float = np.pi/4,
                 use_three_qubit_interaction: bool = False,
                 window_step: int = 8) -> None:
        """Initialize the Tailored Rotation and Permutation Feature Map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            layers (int, optional): Number of layers. Default is 8.
            scaling_factors (np.ndarray, optional): Array of scaling factors δ_l for each layer (length must equal layers).
                                                    If None, defaults to an array of ones.
            layer_permutations (List[List[int]], optional): Permutation patterns for each layer.
                                                              Each permutation must be a list of length n_qubits.
                                                              If None and n_qubits==10 and layers==8, a set of default compounded
                                                              permutations is used.
            entangler_phase (float, optional): Phase angle for ControlledPhaseShift gates in even layers. Default is π/4.
            use_three_qubit_interaction (bool, optional): Whether to apply the fixed three-qubit interaction module. Default is False.
            window_step (int, optional): Step size for the sliding window. Default is 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: int = layers
        self.entangler_phase: float = entangler_phase
        self.use_three_qubit_interaction: bool = use_three_qubit_interaction
        self.window_size: int = 10  # fixed window size per layer
        self.window_step: int = window_step

        # Compute the required input dimension based on the sliding window parameters
        self.required_dim: int = self.window_step * (self.layers - 1) + self.window_size

        # Initialize scaling factors δ_l; default to ones if not provided
        if scaling_factors is None:
            self.scaling_factors = np.ones(layers)
        else:
            if len(scaling_factors) != layers:
                raise ValueError(f"scaling_factors must have length {layers} (got {len(scaling_factors)}).")
            self.scaling_factors = scaling_factors

        # Set layer-specific compounded permutation patterns
        if layer_permutations is None:
            if n_qubits == 10 and layers == 8:
                # Example default compounded permutations combining cyclic shift and interleaving
                self.layer_permutations = [
                    [1, 2, 3, 4, 5, 6, 7, 8, 9, 0],             # Layer 1: cyclic shift by 1
                    [0, 2, 4, 6, 8, 1, 3, 5, 7, 9],                # Layer 2: interleaving (evens then odds)
                    [9, 0, 1, 2, 3, 4, 5, 6, 7, 8],                # Layer 3: reverse cyclic shift by 1
                    [(i + 3) % 10 for i in range(10)],            # Layer 4: cyclic shift by 3
                    list(range(10)),                              # Layer 5: identity
                    [8, 9, 0, 1, 2, 3, 4, 5, 6, 7],                # Layer 6: cyclic shift by 2 (reverse order)
                    [1, 3, 5, 7, 9, 0, 2, 4, 6, 8],                # Layer 7: alternate interleaving
                    [(i + 2) % 10 for i in range(10)]             # Layer 8: cyclic shift by 2
                ]
            else:
                # Default to identity permutation for each layer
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

        The function assumes that x is a 1D numpy array. If x has more features than required (i.e. > self.required_dim),
        only the first self.required_dim features are used. An error is raised if x has fewer features than required.

        For each layer l (0-indexed):
          - A sliding window of 10 features is extracted from x starting at index l * window_step.
          - For each qubit j in the window, the rotation angle is computed as (scaling_factors[l] * π * x[f]), where f = l*window_step + j.
          - The rotation gates applied depend on the parity of the layer:
              * If l is even (odd-numbered layer): apply R_Z then R_X.
              * If l is odd (even-numbered layer): apply R_Y then R_Z.
          - Next, a compounded permutation operator U_perm^(l) is applied via SWAP gates, using the permutation pattern for that layer.
          - Optionally, if use_three_qubit_interaction is True, a fixed three-qubit interaction module (via Toffoli gates) is applied.
          - Finally, an entanglement stage is executed:
              * For odd-numbered layers (l even): a sequential CNOT chain is applied.
              * For even-numbered layers (l odd): a circular ControlledPhaseShift network is applied.

        Args:
            x (np.ndarray): Input data array. Its length must be at least self.required_dim (typically determined by the sliding window parameters).
        """
        # Use only the first self.required_dim features if x has extra dimensions
        if x.shape[0] < self.required_dim:
            raise ValueError(f"Input dimension must be at least {self.required_dim} (got {x.shape[0]}).")
        x_used = x[:self.required_dim]

        # Process each layer
        for l in range(self.layers):
            base_idx = l * self.window_step
            # Step 1: Data encoding using rotations for each qubit in the window
            for j in range(self.window_size):
                feature_index = base_idx + j
                angle = self.scaling_factors[l] * np.pi * x_used[feature_index]
                # For 0-indexed layer l: even l => odd-numbered layer, odd l => even-numbered layer
                if l % 2 == 0:
                    # Odd-numbered layer: apply R_Z then R_X
                    qml.RZ(phi=angle, wires=[j])
                    qml.RX(phi=angle, wires=[j])
                else:
                    # Even-numbered layer: apply R_Y then R_Z
                    qml.RY(phi=angle, wires=[j])
                    qml.RZ(phi=angle, wires=[j])
            
            # Step 2: Apply the compounded permutation operator U_perm^(l) via SWAP gates
            permutation = self.layer_permutations[l]
            self._apply_permutation(permutation)
            
            # Step 3: Optionally apply the fixed three-qubit interaction module U_int^(l)
            if self.use_three_qubit_interaction:
                self._apply_three_qubit_interaction()
            
            # Step 4: Entanglement stage
            if l % 2 == 0:
                # Odd-numbered layer: sequential CNOT chain connecting adjacent qubits
                for q in range(self.n_qubits - 1):
                    qml.CNOT(wires=[q, q + 1])
            else:
                # Even-numbered layer: circular ControlledPhaseShift network
                for q in range(self.n_qubits):
                    target = (q + 1) % self.n_qubits
                    qml.ControlledPhaseShift(phi=self.entangler_phase, wires=[q, target])

    def _apply_permutation(self, permutation: List[int]) -> None:
        """Apply a fixed permutation to the qubit register via SWAP gates.

        The permutation is decomposed into cycles. For each cycle, a series of SWAP gates is applied to reorder the qubits
        according to the given pattern.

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

    def _apply_three_qubit_interaction(self) -> None:
        """Apply a fixed three-qubit interaction module using Toffoli gates.

        This module applies a sequence of Toffoli gates on predetermined groups of three qubits to enforce
        multi-qubit correlations. For a 10-qubit system, the following gates are applied if possible:
          - Toffoli on qubits [0, 1, 2]
          - Toffoli on qubits [3, 4, 5]
          - Toffoli on qubits [6, 7, 8]
        If the number of qubits is less than required for a group, that group is skipped.
        """
        if self.n_qubits >= 3:
            qml.Toffoli(wires=[0, 1, 2])
        if self.n_qubits >= 6:
            qml.Toffoli(wires=[3, 4, 5])
        if self.n_qubits >= 9:
            qml.Toffoli(wires=[6, 7, 8])
