import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from typing import List


class SparseRepresentativeEntanglementViaAdvancedMutualInformationGrouping(BaseFeatureMap):
    """
    Sparse Representative Entanglement via Advanced Mutual Information Grouping feature map.

    This feature map first partitions an 80-dimensional input vector into groups whose sizes are determined
    adaptively by an offline mutual information analysis. Each group encodes its features onto qubits
    via R_y rotations with angles equal to 2π times the normalized feature value, ensuring a linear,
    non-trainable encoding. Within each group, a local ring entanglement is applied using nearest-neighbor
    controlled-phase (CZ) gates to mix the local feature data. Subsequently, a sparse global entanglement
    layer is executed: only a single representative qubit from each group—selected based on the highest
    cumulative mutual information (and possibly adjusted by hardware noise calibration data)—is interconnected
    with representatives from other groups via CZ gates. This selective global entanglement balances circuit
    complexity with rich inter-group correlations, mitigating issues such as barren plateaus under NISQ conditions.

    The overall circuit implements the unitary:
        |Φ(x)⟩ = [ ∏₍g=1₎ᴳ ( U_ring^(g) ⨂₍ⱼ=1₎ᴹ₍g₎ R_y(2π · x₍P(g,j)₎) ) ] U_rep |0⟩,
    where G is the number of groups, M₍g₎ is the size of group g, and U_rep denotes the sparse global entanglement
    connecting the representative qubits from each group.

    Note: Although the design is conceptually independent of the number of qubits, this implementation is
    configured for a 10-qubit simulator by default. By default, the input is partitioned into 8 groups of 10
    features each (i.e. 80 features). Adaptive group sizes and representative qubit selections can be provided.
    """
    
    def __init__(self, n_qubits: int = 10, group_sizes: List[int] = None, rep_indices: List[int] = None) -> None:
        """Initialize the Sparse Representative Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits available. Default is 10.
            group_sizes (List[int], optional): A list specifying the number of features in each group.
                The sum of group_sizes must equal the total input dimension (e.g., 80).
                Default is [10, 10, 10, 10, 10, 10, 10, 10].
            rep_indices (List[int], optional): A list of representative qubit indices (0-indexed relative to the group's
                active wires) for each group. These indices are chosen based on advanced mutual information analysis and
                hardware noise calibration. Default is a list of zeros with the same length as group_sizes.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        
        # Set default group sizes if not provided
        if group_sizes is None:
            self.group_sizes = [10] * 8
        else:
            self.group_sizes = group_sizes
        
        # Set default representative indices if not provided
        if rep_indices is None:
            self.rep_indices = [0] * len(self.group_sizes)
        else:
            self.rep_indices = rep_indices
        
        if len(self.rep_indices) != len(self.group_sizes):
            raise ValueError(f"Length of rep_indices ({len(self.rep_indices)}) must match the number of groups ({len(self.group_sizes)}).")
        
        # Ensure that each group size does not exceed the available number of qubits
        for size in self.group_sizes:
            if size > self.n_qubits:
                raise ValueError(f"Each group size must be <= n_qubits (got group size = {size} with n_qubits = {self.n_qubits}).")
        
        # Ensure each representative index is within the group size
        for i, rep in enumerate(self.rep_indices):
            if rep >= self.group_sizes[i]:
                raise ValueError(f"Representative index for group {i} must be less than its group size (got {rep} with group size {self.group_sizes[i]}).")
        
        self.total_features = sum(self.group_sizes)
    
    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.
        
        The input vector x should have a shape of (total_features,).
        For each group g:
          1. Each feature is embedded onto a qubit (using the first M₍g₎ qubits, where M₍g₎ is the group size) via an
             R_y rotation with angle 2π * x. 
          2. A local ring entanglement is applied on these active qubits using CZ gates between neighboring qubits,
             with an additional CZ gate closing the ring (connecting the last qubit with the first).
        After processing all groups, a sparse global entanglement layer is applied by connecting the representative
        qubit from each group via CZ gates. The representative from the first group is used as a central hub.
        
        Args:
            x (np.ndarray): Input feature vector of shape (total_features,). Default total_features is 80.
        """
        if len(x) != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {len(x)} features.")
        
        feature_index = 0
        group_reps = []  # To hold the representative qubit (wire index) for each group
        
        # Process each group
        for g, group_size in enumerate(self.group_sizes):
            # Embed features of group g onto the first 'group_size' qubits
            for j in range(group_size):
                angle = 2.0 * np.pi * x[feature_index]
                qml.RY(phi=angle, wires=j)
                feature_index += 1
            
            # Apply local ring entanglement on the active qubits of this group
            if group_size > 1:
                for j in range(group_size - 1):
                    qml.CZ(wires=[j, j + 1])
                # Close the ring by connecting the last qubit back to the first
                qml.CZ(wires=[group_size - 1, 0])
            
            # Record the representative qubit for this group
            rep = self.rep_indices[g]
            group_reps.append(rep)
        
        # Apply sparse global entanglement between the representatives of each group
        # Use the representative from the first group as the central hub
        central_hub = group_reps[0]
        for rep in group_reps[1:]:
            if rep != central_hub:
                qml.CZ(wires=[central_hub, rep])
