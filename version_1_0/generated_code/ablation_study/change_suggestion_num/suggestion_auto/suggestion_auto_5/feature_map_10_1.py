import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class HierarchicalMultiRepresentativeRYFeatureMap(BaseFeatureMap):
    """
    Hierarchical Multi-Representative RY Feature Map.

    This feature map assumes that 80 PCA-reduced features have been reordered offline into 8 clusters
    (groups) of 10 features each. For each group l, local encoding is performed on a 10-qubit subcircuit
    by applying single-qubit RY rotations with an angle scaled by a group-dependent factor γ(l), where:
        γ(l) = π    if l is even,
        γ(l) = π/2  if l is odd.
    After encoding the data, each group applies two types of local entangling operations:
      1. A cyclic CZ entanglement connecting each qubit to its neighbor (modulo 10).
      2. A fixed intra-group pairing entanglement using S = {(1,6), (2,7), (3,8), (4,9), (5,10)}; in 0-indexed
         notation S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.

    To integrate information across groups, the design extracts representative qubits from each group.
    In the full design one would extract the first two qubits per group, yielding 16 representatives, but
    when executed on a 10-qubit simulator we fall back to using one representative per group.
    With these representatives, two global entanglement stages are applied:
      (a) An adjacent-group entanglement stage connecting the representative qubit of group l with that of group l+1.
      (b) A final global entanglement stage applying all-to-all CZ operations among the representatives.

    Note:
        - This implementation assumes the 80 input features are arranged such that the features for group l
          are located at positions [10*l, 10*l+10]. If an alternative reordering is desired, it should be
          performed offline and the resulting vector provided to the feature map.
        - The circuit is constructed by sequentially reusing the same 10-qubit register. In an ideal scenario
          with more qubits the local groups could be mapped to disjoint qubit sets, but here the design is
          adapted for a 10-qubit simulator.

    Args:
        n_qubits (int): Number of qubits available (expected to be 10 for the simulator).
        reps (int, optional): Number of groups (layers). Defaults to 8 (yielding 80 features).
    """

    def __init__(self, n_qubits: int, reps: int = 8) -> None:
        """Initialize the Hierarchical Multi-Representative RY Feature Map.

        Args:
            n_qubits (int): Number of qubits. For a 10-qubit simulator, use n_qubits=10.
            reps (int, optional): Number of groups (each group encodes 10 features). Defaults to 8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.total_dim: int = self.reps * 10  # Total features expected (80 for 8 groups * 10 features per group)

        # Define fixed intra-group pairing set S in 0-indexed notation: {(0,5), (1,6), (2,7), (3,8), (4,9)}
        self.intra_group_pairs = [(0, 5), (1, 6), (2, 7), (3, 8), (4, 9)]

        # For global integration, ideally we extract 2 representatives per group (total of 16), but on limited
        # hardware (n_qubits=10) we fall back to one representative per group.
        if self.n_qubits >= self.reps * 2:
            # When sufficient qubits are available, assign two distinct wires per group.
            # (This branch is provided for generality, though for a 10-qubit simulator it will not be used.)
            self.representative_count = 2
            # For simulation, we assume representatives are mapped consecutively in a dedicated register
            self.global_rep_wires = list(range(self.reps * self.representative_count))
        else:
            # Fallback: use one representative per group
            self.representative_count = 1
            self.global_rep_wires = list(range(min(self.reps, self.n_qubits)))

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Multi-Representative RY Feature Map.

        The input vector x (of shape (80,)) is assumed to be pre-ordered such that features for group l
        are located at positions 10*l to 10*l+9. For each group:
          1. Data is encoded via RY rotations on 10 qubits, with the rotation angle scaled by γ(l):
             π for even groups and π/2 for odd groups.
          2. A cyclic CZ entanglement is applied among the 10 qubits (each qubit is entangled with its neighbor).
          3. A fixed intra-group entanglement is applied using CZ gates on qubit pairs in S = {(0,5), (1,6), (2,7), (3,8), (4,9)}.
        After processing all groups sequentially, global integration is performed in two stages using the
        representative qubits (fallback: one per group):
          a. Adjacent representative entanglement: CZ between representative of group l and group l+1.
          b. Final global entanglement: all-to-all CZ among the representative qubits.

        Args:
            x (np.ndarray): Input data of shape (80,).
        """
        if len(x) != self.total_dim:
            raise ValueError(f"Expected input vector of length {self.total_dim}, but got {len(x)}")

        # Process each group (layer) sequentially on the same qubit register (wires 0 to n_qubits-1)
        for group in range(self.reps):
            start_idx = group * 10
            end_idx = start_idx + 10
            # Extract the 10 features for the current group
            group_features = x[start_idx:end_idx]

            # Determine the scaling factor gamma for the current group
            # gamma = π for even groups; π/2 for odd groups (group index starting at 0)
            gamma = np.pi if (group % 2 == 0) else (np.pi / 2)

            # 1. Local Data Encoding via RY rotations
            for qubit in range(10):
                angle = gamma * float(group_features[qubit])
                qml.RY(phi=angle, wires=[qubit])

            # 2. Cyclic Entanglement: Connect qubit i with (i+1) mod 10
            for qubit in range(10):
                next_qubit = (qubit + 1) % 10
                qml.CZ(wires=[qubit, next_qubit])

            # 3. Fixed Intra-Group Entanglement as defined by pairing set S
            for (wire_a, wire_b) in self.intra_group_pairs:
                qml.CZ(wires=[wire_a, wire_b])

        # Global Integration Stage
        # For global integration, we use the representative qubits extracted from each group.
        # In this sequential encoding, we must choose a subset of wires as the representative carriers.
        # Here, we use the wires specified in self.global_rep_wires (fallback: one per group).
        num_reps = len(self.global_rep_wires)
        
        # a. Adjacent-group entanglement: Entangle representatives from consecutive groups
        # (When using one representative per group, this creates CZ between rep(l) and rep(l+1))
        for i in range(num_reps - 1):
            qml.CZ(wires=[self.global_rep_wires[i], self.global_rep_wires[i + 1]])

        # b. Final Global Entanglement: All-to-all CZ among the representative qubits
        for i in range(num_reps):
            for j in range(i + 1, num_reps):
                qml.CZ(wires=[self.global_rep_wires[i], self.global_rep_wires[j]])
