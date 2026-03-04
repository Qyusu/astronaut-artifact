import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveReweightingMultiStageGlobalEntanglementFeatureMap(BaseFeatureMap):
    """
    Adaptive Re-weighting and Multi-Stage Global Entanglement Feature Map

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit system by decomposing
    the input into 8 layers, each mapping 10 features using non-trainable dual rotations with angles defined as
    π multiplied by the normalized feature value. In even-indexed layers the rotations are applied in the order
    RY then RZ, while in odd-indexed layers the order is reversed (RZ then RY) to enhance non-commutativity.

    Each layer is followed by a local entanglement block (E_local) that is implemented via a cyclic bipartite grouping.
    For each layer l, we define the grouping as:
      A(l) = { (l + i) mod 10  for i in 0,...,4 }  and  B(l) = {0,1,...,9} \ A(l).

    The circuit structure is organized into multi-stage global entanglement as follows:
      - For groups of two consecutive layers (g = 0, 1, 2 corresponding to layers 0–1, 2–3, and 4–5):
          * Apply the two layers (each with U_layer and E_local).
          * Then, apply a global all-to-all CZ entanglement block (E_global) that acts on all qubits,
            immediately followed by a fixed re-weighting layer that rotates each qubit by RY(π/4).
      - Afterwards, layers 6–7 (the final two layers) are applied, and the circuit is concluded with one final
        global entanglement block (E_global).

    Formally, the unitary is given by:
      U(x) = [∏_{g=0}^{2} ( ∏_{l=2g}^{2g+1} [U_layer(l) · E_local(l)] · (E_global · (⊗_{j=0}^{9} R_Y^{(j)}(π/4)) )] · (∏_{l=6}^{7} [U_layer(l) · E_local(l)]) · E_global,
    where
      U_layer(l) = { ⨂_{j=0}^{9} R_Y(π·x_{10l+j}) R_Z(π·x_{10l+j})  if l is even,
                     ⨂_{j=0}^{9} R_Z(π·x_{10l+j}) R_Y(π·x_{10l+j})  if l is odd },
      E_local(l) = ∏_{i ∈ A(l), j ∈ B(l)} CZ_{ij}, with A(l) = { (l+i) mod 10 : i = 0,...,4 } and B(l) = {0,1,...,9} \ A(l),
      E_global = ∏_{0 ≤ i < j ≤ 9} CZ_{ij}.

    It is assumed that the input features are normalized to [0, 1] so that the fixed π scaling keeps rotations well within
    the hardware’s operational regime.
    """

    def __init__(self, n_qubits: int = 10) -> None:
        """
        Initialize the Adaptive Re-weighting and Multi-Stage Global Entanglement Feature Map.

        Args:
            n_qubits (int): Number of qubits (default 10). The input is assumed to be 80-dimensional (8 layers of 10 features each).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = 8

    def apply_dual_rotation(self, layer: int, x: np.ndarray) -> None:
        """
        Apply the dual rotation (U_layer) for a given layer.

        For each qubit j in the layer (0 ≤ j < n_qubits), the rotation angle is computed as
            angle = π * x[10 * layer + j]
        and then:
          - If layer is even, apply RY followed by RZ.
          - If layer is odd, apply RZ followed by RY.

        Args:
            layer (int): The layer index (0-based).
            x (np.ndarray): The input data of shape (80,).
        """
        start_idx = layer * self.n_qubits
        for j in range(self.n_qubits):
            angle = np.pi * x[start_idx + j]
            if layer % 2 == 0:
                qml.RY(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            else:
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])

    def apply_local_entanglement(self, layer: int) -> None:
        """
        Apply the layer-dependent local entanglement block E_local for a given layer.

        The qubits are partitioned into two groups using a cyclic rule, where:
            A(layer) = { (layer + i) mod n_qubits : i = 0, 1, 2, 3, 4 }
            B(layer) = All qubits not in A(layer).

        CZ gates are then applied between every qubit in A(layer) and every qubit in B(layer).

        Args:
            layer (int): The layer index (0-based).
        """
        A = [(layer + i) % self.n_qubits for i in range(self.n_qubits // 2)]
        B = [q for q in range(self.n_qubits) if q not in A]
        for a in A:
            for b in B:
                qml.CZ(wires=[a, b])

    def apply_global_entanglement(self) -> None:
        """
        Apply the global all-to-all entanglement block E_global across all qubits.

        This is implemented by applying CZ gates between every pair (i, j) with i < j.
        """
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

    def apply_reweighting(self) -> None:
        """
        Apply the fixed re-weighting layer that performs an RY rotation by an angle of π/4 on every qubit.

        This layer is used immediately after each global entanglement block in the multi-stage structure,
        and serves to amplify and rescale the mixed phase information.
        """
        for j in range(self.n_qubits):
            qml.RY(phi=np.pi/4, wires=[j])

    def feature_map(self, x: np.ndarray) -> None:
        """
        Construct the quantum circuit for the Adaptive Re-weighting and Multi-Stage Global Entanglement Feature Map.

        The input x should be an 80-dimensional NumPy array (8 layers of 10 features each).
        The circuit is constructed in stages as follows:

          For grouping g = 0, 1, 2 (covering layers 0-5):
            - For layers l = 2g and l = 2g+1:
                * Apply U_layer(l) (dual rotations) and the corresponding local entanglement E_local(l).
            - After these two layers, apply a global entanglement block (E_global) followed by a re-weighting layer
              (RY(π/4) on all qubits).

          Then, process the final block (layers 6 and 7) by:
            - For l = 6 and l = 7, apply U_layer(l) and E_local(l).
            - Conclude with a final global entanglement block (E_global).

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.n_qubits * self.n_layers:
            raise ValueError(f"Input data must be {self.n_qubits * self.n_layers}-dimensional for a {self.n_qubits}-qubit system.")
            
        # Process groups for layers 0-5 in blocks of two layers
        for g in range(3):
            for l in [2*g, 2*g + 1]:
                self.apply_dual_rotation(l, x)
                self.apply_local_entanglement(l)
            self.apply_global_entanglement()
            self.apply_reweighting()
            
        # Process the final two layers (layers 6 and 7)
        for l in range(6, 8):
            self.apply_dual_rotation(l, x)
            self.apply_local_entanglement(l)
        
        # Final global entanglement block
        self.apply_global_entanglement()
