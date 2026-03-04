import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Dynamic Hierarchical Pairwise Encoding with Recursive Local Entanglement feature map.

    This implementation encodes an 80-dimensional input (obtained via PCA reduction)
    into a quantum circuit on n_qubits qubits (10 qubits for an 80-dimensional input).
    Each qubit is assigned an 8-feature patch via a fixed permutation that balances high-variance
    and correlated features. The patch is hierarchically subdivided into two mini-blocks:

      Mini-block A (features 1–4):
        - Pair 1 (features 1 and 2) is encoded with rotations (Rₓ, R_y).
          Followed by a local entanglement layer U_local^(1) implemented by a CZ gate
          connecting even-indexed qubits with their immediate neighbor (cyclic).
        - Pair 2 (features 3 and 4) is encoded with rotations (R_z, Rₓ).
          Followed by another local entanglement layer U_local^(2) using the same pattern.
        - The two pairs are then aggregated via U_agg^(A) by applying CZ gates with an offset of 2.

      Mini-block B (features 5–8):
        - Pair 3 (features 5 and 6) is encoded with rotations (R_y, R_z).
          Followed by a local entanglement layer U_local^(3) connecting odd-indexed qubits
          with their previous neighbor (cyclic).
        - Pair 4 (features 7 and 8) is encoded with rotations (Rₓ, R_y).
          Followed by a local entanglement layer U_local^(4) with the same odd-index pattern.
        - The pairs are aggregated via U_agg^(B) by applying CZ gates with an offset of 3.

    Finally, a U_final operation (a small single-qubit rotation) is applied on each qubit
    and a global hierarchical entanglement layer U_global (implemented recursively with CZ gates)
    is used to fuse the encoded information across the system.

    Args:
        BaseFeatureMap: Base feature map class.

    Note:
        This implementation assumes the input x is an 80-dimensional vector (for 10 qubits).
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None, normalize: bool = True) -> None:
        """Initialize the Dynamic Hierarchical Pairwise Encoding feature map.

        Args:
            n_qubits (int): Number of qubits (should be 10 for an 80-feature input).
            permutation (np.ndarray, optional): Fixed permutation array of length 8*n_qubits to reorder features.
                If None, the identity permutation is used.
            normalize (bool, optional): Whether to apply min-max normalization to the input features. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.normalize: bool = normalize
        if permutation is None:
            # Identity permutation for 8*n_qubits features
            self.permutation = np.arange(8 * n_qubits)
        else:
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Dynamic Hierarchical Pairwise Encoding feature map.
        
        The circuit workflow is as follows:
          1. Optionally apply min-max normalization to x.
          2. Reorder features using a fixed permutation and split into 8-feature patches per qubit.
          3. On each qubit (patch):
             +--- Mini-block A (features 1-4) ---+
             |  (a) Pair 1: Features 1–2 encoded with (Rₓ, R_y).
             |      -> Apply U_local^(1): CZ entanglement on even-indexed qubits with neighbor.
             |  (b) Pair 2: Features 3–4 encoded with (R_z, Rₓ).
             |      -> Apply U_local^(2): CZ entanglement on even-indexed qubits with neighbor.
             |  (c) U_agg^(A): Aggregate pairs via CZ gates with an offset of 2.
             +-------------------------------------+
             
             +--- Mini-block B (features 5-8) ---+
             |  (a) Pair 3: Features 5–6 encoded with (R_y, R_z).
             |      -> Apply U_local^(3): CZ entanglement on odd-indexed qubits with previous neighbor.
             |  (b) Pair 4: Features 7–8 encoded with (Rₓ, R_y).
             |      -> Apply U_local^(4): CZ entanglement on odd-indexed qubits with previous neighbor.
             |  (c) U_agg^(B): Aggregate pairs via CZ gates with an offset of 3.
             +-------------------------------------+
          4. Apply U_final: A final single-qubit rotation (RY) on each qubit.
          5. Apply U_global: Global hierarchical entanglement using a recursive CZ gate scheme.
        
        Args:
            x (np.ndarray): Input feature vector of shape (8*n_qubits,), e.g., (80,) for 10 qubits.
        """
        
        # Step 1: Normalize input if enabled
        if self.normalize:
            epsilon = 1e-8
            x = (x - np.min(x)) / (np.max(x) - np.min(x) + epsilon)

        # Step 2: Reorder features using the fixed permutation
        x_permuted = x[self.permutation]

        # Step 3: Split the input vector into patches (8 features per qubit)
        patches = [x_permuted[8 * q: 8 * q + 8] for q in range(self.n_qubits)]

        # --- Mini-block A: Process features 1-4 for each qubit ---
        # Pair 1: Encode features 1 and 2 with rotations (Rₓ, R_y)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle1 = np.pi * patch[0]  # Feature 1
            angle2 = np.pi * patch[1]  # Feature 2
            qml.RX(phi=angle1, wires=[q])
            qml.RY(phi=angle2, wires=[q])

        # U_local^(1): Local entanglement layer for Pair 1 in Mini-block A
        # For even-indexed qubits, entangle with the immediate next qubit (cyclic ring)
        for q in range(0, self.n_qubits, 2):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # Pair 2: Encode features 3 and 4 with rotations (R_z, Rₓ)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle3 = np.pi * patch[2]  # Feature 3
            angle4 = np.pi * patch[3]  # Feature 4
            qml.RZ(phi=angle3, wires=[q])
            qml.RX(phi=angle4, wires=[q])

        # U_local^(2): Local entanglement layer for Pair 2 in Mini-block A
        # Using the same even-indexed pairing pattern
        for q in range(0, self.n_qubits, 2):
            next_q = (q + 1) % self.n_qubits
            qml.CZ(wires=[q, next_q])

        # U_agg^(A): Mini-group aggregation for Mini-block A
        # Connect each qubit with the one offset by 2 (cyclic connection)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CZ(wires=[q, target])

        # --- Mini-block B: Process features 5-8 for each qubit ---
        # Pair 3: Encode features 5 and 6 with rotations (R_y, R_z)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle5 = np.pi * patch[4]  # Feature 5
            angle6 = np.pi * patch[5]  # Feature 6
            qml.RY(phi=angle5, wires=[q])
            qml.RZ(phi=angle6, wires=[q])

        # U_local^(3): Local entanglement layer for Pair 3 in Mini-block B
        # For odd-indexed qubits, entangle with the previous qubit (cyclic connection)
        for q in range(1, self.n_qubits, 2):
            prev_q = (q - 1) % self.n_qubits
            qml.CZ(wires=[prev_q, q])

        # Pair 4: Encode features 7 and 8 with rotations (Rₓ, R_y)
        for q in range(self.n_qubits):
            patch = patches[q]
            angle7 = np.pi * patch[6]  # Feature 7
            angle8 = np.pi * patch[7]  # Feature 8
            qml.RX(phi=angle7, wires=[q])
            qml.RY(phi=angle8, wires=[q])

        # U_local^(4): Local entanglement layer for Pair 4 in Mini-block B
        # Using the same odd-indexed pairing pattern as U_local^(3)
        for q in range(1, self.n_qubits, 2):
            prev_q = (q - 1) % self.n_qubits
            qml.CZ(wires=[prev_q, q])

        # U_agg^(B): Mini-group aggregation for Mini-block B
        # Connect each qubit with the one offset by 3 (cyclic connection)
        for q in range(self.n_qubits):
            target = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target])

        # U_final: Final single-qubit processing (apply a small RY rotation)
        for q in range(self.n_qubits):
            qml.RY(phi=np.pi/8, wires=[q])

        # U_global: Global hierarchical entanglement layer
        # Implemented recursively using a tree-like structure with CZ gates
        def global_entangle(wires_list: list) -> None:
            if len(wires_list) <= 1:
                return
            mid = len(wires_list) // 2
            left = wires_list[:mid]
            right = wires_list[mid:]
            # Entangle the first qubit of each subgroup
            qml.CZ(wires=[left[0], right[0]])
            global_entangle(left)
            global_entangle(right)

        all_wires = list(range(self.n_qubits))
        global_entangle(all_wires)
