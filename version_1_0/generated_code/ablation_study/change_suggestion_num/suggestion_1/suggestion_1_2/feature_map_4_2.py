import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SeedFeatureMap(BaseFeatureMap):
    """Quantum feature map implementing Hierarchical Pauli Encoding with Light Subgroup Entanglement.

    The 80-dimensional normalized input is first segmented into several subsets. In general, the circuit
    assumes an input dimension of (2 * n_qubits * num_subsets), where each subset (indexed by l) comprises
    2 mini-blocks of n_qubits rotations. For the typical 10-qubit case, the input dimension is 80 and the
    number of subsets is 4.

    For each subset l (l = 1, 2, ... , num_subsets):
      - The first mini-block E_l^(1) encodes n_qubits features (features 20*(l-1) to 20*(l-1)+n_qubits-1) via
        a cyclic sequence of Pauli rotations. For each qubit i, the rotation axis is chosen cyclically from the
        set {Rx, Ry, Rz} based on (i+1) mod 3: 
            * if (i+1) mod 3 == 1: use RX
            * if (i+1) mod 3 == 2: use RY
            * if (i+1) mod 3 == 0: use RZ
        The rotation angle is π times the corresponding feature value.
      - Then a hybrid entanglement layer U_hybrid^(l) is applied. This layer combines local entanglement (a
        nearest-neighbor ring of CZ gates) with a limited global connection (entangling qubit 0 with all others).
      - Next, the second mini-block E_l^(2) is applied, encoding the next n_qubits features (features
        20*(l-1)+n_qubits to 20*(l-1)+2*n_qubits-1) using the same cyclic Pauli rotation rule.

    After processing all subsets, a light subgroup entanglement layer U_light_subgroup is applied. Here, the
    qubits are divided into two clusters and only intra-cluster CZ operations (in a ring structure) are applied
    to mitigate over-entanglement. Finally, a complete global entanglement U_global^(final) (an all-to-all
    CZ connectivity) is applied to aggregate the full quantum encoding.

    Note:
      - The input feature vector length must be exactly 2 * n_qubits * num_subsets. For a 10-qubit system
        with 4 subsets, the expected dimension is 80.
      - Fixed scaling factors for CZ operations could be introduced (via offline calibration) but here the CZ
        operations are fixed and non-parametric.
    """
    def __init__(self, n_qubits: int, cz_scaling: float = 1.0) -> None:
        """Initialize the Hierarchical Pauli Encoding feature map.

        Args:
            n_qubits (int): Number of qubits in the system. For the standard setting, n_qubits=10.
            cz_scaling (float, optional): A fixed scaling parameter for the CZ entanglement layers. Although
                                          CZ gates are fixed, this parameter can be used conceptually to
                                          adjust entanglement strength if a scaled version is implemented.
                                          Default is 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cz_scaling: float = cz_scaling

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Hierarchical Pauli Encoding with Light Subgroup Entanglement.

        The circuit segments the input vector into (2 * n_qubits * num_subsets) features and, for each subset,
        applies a first mini-block of Pauli rotations, a hybrid entanglement layer, and a second mini-block of rotations.
        After all subsets, a light subgroup entanglement layer and a final global all-to-all entanglement layer are
        applied.

        Args:
            x (np.ndarray): Input data vector. Its length must be divisible by (2 * n_qubits). For a 10-qubit
                            simulator with 80-dimensional input, 80 = 2*10*4, so num_subsets=4.
        """
        total_features = x.shape[0]
        if total_features % (2 * self.n_qubits) != 0:
            raise ValueError(f"Input dimension mismatch: expected a multiple of {2 * self.n_qubits} features, got {total_features}.")
        
        num_subsets = total_features // (2 * self.n_qubits)
        
        # Process each subset sequentially
        for subset in range(num_subsets):
            base_idx = subset * 2 * self.n_qubits

            # First mini-block: E^(1) for subset l
            # Use features from index base_idx to base_idx + n_qubits - 1
            for i in range(self.n_qubits):
                angle = np.pi * x[base_idx + i]
                # Determine rotation axis cyclically using (i+1) mod 3
                mod_val = (i + 1) % 3
                if mod_val == 1:
                    qml.RX(phi=angle, wires=[i])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[i])
                else:  # mod_val == 0
                    qml.RZ(phi=angle, wires=[i])
            
            # Hybrid entanglement layer U_hybrid^(l): Combines local and limited global entanglement
            # Local entanglement: nearest-neighbor CZ in a ring
            for i in range(self.n_qubits):
                next_qubit = (i + 1) % self.n_qubits
                qml.CZ(wires=[i, next_qubit])
            # Limited global entanglement: connect qubit 0 with all other qubits
            for i in range(1, self.n_qubits):
                qml.CZ(wires=[0, i])

            # Second mini-block: E^(2) for subset l
            # Use features from index base_idx + n_qubits to base_idx + 2*n_qubits - 1
            for i in range(self.n_qubits):
                angle = np.pi * x[base_idx + self.n_qubits + i]
                mod_val = (i + 1) % 3
                if mod_val == 1:
                    qml.RX(phi=angle, wires=[i])
                elif mod_val == 2:
                    qml.RY(phi=angle, wires=[i])
                else:  # mod_val == 0
                    qml.RZ(phi=angle, wires=[i])

        # Light subgroup entanglement layer U_light_subgroup:
        # Divide the qubits into two clusters and apply a ring of CZ gates within each cluster
        if self.n_qubits < 2:
            raise ValueError("At least 2 qubits are required for subgroup entanglement.")
        half = self.n_qubits // 2
        clusters = [list(range(half)), list(range(half, self.n_qubits))]
        for cluster in clusters:
            if len(cluster) > 1:
                for idx in range(len(cluster) - 1):
                    qml.CZ(wires=[cluster[idx], cluster[idx + 1]])
                # Optionally connect the first and last qubit in the cluster for a closed ring
                qml.CZ(wires=[cluster[0], cluster[-1]])

        # Final global entanglement layer U_global^(final): Apply all-to-all CZ entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])

        # End of feature map circuit
