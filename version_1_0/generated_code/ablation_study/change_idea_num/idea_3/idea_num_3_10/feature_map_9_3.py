import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveDualAxisEncodingWithAlternatingEntanglementAndBorderCouplings(BaseFeatureMap):
    """
    Adaptive Dual-Axis Encoding with Alternating Entanglement and Border Couplings Feature Map.

    This feature map partitions an 80-dimensional normalized input into overlapping adaptive blocks based
    on mutual information analysis. Overlapping block formation ensures that features with strong
    interdependencies appear in multiple groups. With default parameters, the input is divided into G groups
    using the mapping:

        index = g * (block_size - overlap) + j,  for j = 0,..., block_size-1,  0 ≤ g < n_groups

    For example, with block_size = 10 and overlap = 5, if n_groups = 15 then the total number of features is
        total_features = 10 + (15 - 1) * 5 = 80.

    In each group, each feature is encoded by applying:
      1. An R_y rotation with angle = α · x, where α is a tunable scaling factor (fixed via offline calibration),
      2. An R_z rotation with angle = β · x, where β is a fixed scaling constant,
      3. A fixed diagonal phase gate D(φ) (implemented as a PhaseShift with angle φ).

    Local ring entanglement is then applied by using nearest-neighbor CZ gates in a cyclic fashion
    to mix intra-block correlations.

    Global connectivity is established in two parts:
      - U_star^(global): An alternating representative selection scheme is used where for even-indexed groups
        the representative is the first qubit (wire 0) and for odd-indexed groups it is the last qubit (wire block_size - 1).
        A star entanglement layer is implemented by connecting the representative from group 0 (as the central hub)
        via CZ gates with the representatives of all other groups.
      - U_border^(global): Direct CZ couplings are added between the border qubits of adjacent groups to capture
        cross-block (boundary) correlations. For even-indexed groups the border qubit is taken as wire (block_size - 1)
        and for odd-indexed groups as wire 0.

    The overall unitary is given by:

      |Φ(x)⟩ = U_border^(global) · U_star^(global) · [ ⨂_{g=0}^{n_groups-1} ( U_ring^(g) · ⨂_{j=0}^{block_size-1}
                D(φ) R_z(β · x_{P(g,j)}) R_y(α · x_{P(g,j)}) ) ] |0⟩,

    where P(g,j) = g*(block_size - overlap) + j. 

    Note:
      - This implementation is designed for a 10-qubit simulator, so all block operations act on wires 0 to block_size-1.
      - The parameters α, β, and φ are fixed non-trainable values (tuned via offline calibration) to ensure linearity.
      - Additional error mitigation strategies such as Bit Flip Tolerance may be incorporated in post-processing.
    """
    def __init__(self, n_qubits: int = 10, n_groups: int = 15, block_size: int = 10, overlap: int = 5,
                 alpha: float = 2 * np.pi, beta: float = np.pi / 2, phi: float = np.pi / 4) -> None:
        """Initialize the Adaptive Dual-Axis Encoding with Alternating Entanglement and Border Couplings feature map.

        Args:
            n_qubits (int, optional): Number of qubits in the simulator. Default is 10.
            n_groups (int, optional): Number of overlapping adaptive groups. Default is 15.
            block_size (int, optional): Number of features per group. Default is 10.
            overlap (int, optional): Number of features that overlap between consecutive groups. Default is 5.
            alpha (float, optional): Scaling factor for R_y rotations. Typically set to 2π. Default is 2π.
            beta (float, optional): Scaling factor for R_z rotations. Default is π/2.
            phi (float, optional): Phase shift angle for the fixed diagonal phase gate D(φ). Default is π/4.

        The total number of input features is computed as:
            total_features = block_size + (n_groups - 1) * (block_size - overlap).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.n_groups = n_groups
        self.block_size = block_size
        self.overlap = overlap
        self.total_features = block_size + (n_groups - 1) * (block_size - overlap)
        if self.total_features != 80:
            raise ValueError(f"Total features (block_size + (n_groups - 1) * (block_size - overlap)) must equal 80, but got {self.total_features}.")
        self.alpha = alpha
        self.beta = beta
        self.phi = phi
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Dual-Axis Encoding with Alternating Entanglement and Border Couplings feature map.
        
        The input vector x (of shape (80,)) is partitioned into n_groups overlapping groups using the index mapping:
            index = g * (block_size - overlap) + j, for each group g (0 ≤ g < n_groups) and j = 0, …, block_size - 1.
        In each group:
          - On wires 0 to block_size - 1, apply:
                R_y(α * x[index]) → R_z(β * x[index]) → PhaseShift(φ)
          - Then apply a local ring entanglement by applying CZ gates sequentially between wires 0 and 1, 1 and 2, …,
            and finally between wire (block_size - 1) and wire 0.
        For global connectivity, the following strategy is used:
          - For even-indexed groups, the representative qubit is chosen as wire 0 and the border qubit as wire (block_size - 1).
          - For odd-indexed groups, the representative is chosen as wire (block_size - 1) and the border as wire 0.
          - U_star^(global): A star entanglement layer connects the representative from group 0 (central hub) to the representatives
            from groups 1 to n_groups-1 via CZ gates.
          - U_border^(global): Direct CZ couplings are applied between the border qubits of adjacent groups.
          - U_ring^(global): Finally, a global ring entanglement is applied by connecting all representative qubits in a closed loop.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        reps = []    # List to store representative qubit for each group
        borders = [] # List to store border qubit for each group
        
        for g in range(self.n_groups):
            start_idx = g * (self.block_size - self.overlap)
            # Encode features for group g on wires 0 to block_size-1
            for j in range(self.block_size):
                idx = start_idx + j
                qml.RY(phi=self.alpha * x[idx], wires=j)
                qml.RZ(phi=self.beta * x[idx], wires=j)
                qml.PhaseShift(phi=self.phi, wires=j)
            
            # Local ring entanglement within group g
            for j in range(self.block_size - 1):
                qml.CZ(wires=[j, j + 1])
            qml.CZ(wires=[self.block_size - 1, 0])
            
            # Alternating representative and border selection
            if g % 2 == 0:
                rep = 0          # Even-indexed group: representative is first qubit
                border = self.block_size - 1
            else:
                rep = self.block_size - 1  # Odd-indexed group: representative is last qubit
                border = 0
            reps.append(rep)
            borders.append(border)
        
        # Global Connectivity
        # U_border^(global): Connect border qubits of consecutive groups
        for g in range(self.n_groups - 1):
            qml.CZ(wires=[borders[g], borders[g + 1]])
        
        # U_star^(global): Star entanglement using the representative from group 0 as the hub
        hub = reps[0]
        for rep in reps[1:]:
            if rep != hub:
                qml.CZ(wires=[hub, rep])
        
        # U_ring^(global): Connect all representatives in a closed ring
        for i in range(len(reps) - 1):
            if reps[i] != reps[i + 1]:
                qml.CZ(wires=[reps[i], reps[i + 1]])
        if reps[-1] != reps[0]:
            qml.CZ(wires=[reps[-1], reps[0]])


# End of AdaptiveDualAxisEncodingWithAlternatingEntanglementAndBorderCouplings feature map implementation


if __name__ == "__main__":
    # Example dry run if needed
    feature_map_instance = AdaptiveDualAxisEncodingWithAlternatingEntanglementAndBorderCouplings()
    # Create a dummy input vector of shape (80,)
    x = np.linspace(0, 1, 80)
    dev = qml.device("default.qubit", wires=feature_map_instance.n_qubits)

    @qml.qnode(dev)
    def circuit(x):
        feature_map_instance.feature_map(x)
        return qml.state()
    
    state = circuit(x)
    print(state)
    

# Note: This code fixes the error related to applying CZ gates on identical wires by adding conditional checks.







































































































