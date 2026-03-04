import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports if needed


class LayeredMultiAxisEncodingFeatureMap(BaseFeatureMap):
    """
    Layered Multi-Axis Encoding with Controlled ZZ Entanglement feature map class.

    In this feature map, the 80 input features are segmented into groups of 8, where each group is
    associated with one of 10 qubits. For each qubit, eight sequential single-qubit rotations are applied
    in the order RZ, RX, RZ, RY, RZ, RX, RY, RZ with rotation angles computed as π multiplied by the
    corresponding input feature. This is followed by an entanglement layer using controlled-Z (CZ)
    operations connecting adjacent qubits, with an optional cyclic CZ between the last and first
    qubit. Between layers, an optional fixed permutation of qubit states can be applied using SWAP
    gates to promote varied feature interactions.
    
    The resulting circuit is given by:
    
    |Φ(x)⟩ = ∏ₗ [ (⊗ⱼ (RZ, RX, RZ, RY, RZ, RX, RY, RZ on qubit j)) ⋅ (∏₍j₌1₋₉₎ CZ_{j,j+1} (⋅ CZ₍10,1₎ optional) ) ⋅ Pₗ ] |0^10⟩.
    """

    def __init__(
        self,
        n_qubits: int = 10,
        reps: int = 1,
        cyclic_entanglement: bool = False,
        apply_permutation: bool = False,
        permutation: np.ndarray = None
    ) -> None:
        """
        Initialize the Layered Multi-Axis Encoding feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            reps (int, optional): Number of encoding layers. Defaults to 1.
            cyclic_entanglement (bool, optional): Whether to add a CZ gate between the last and first qubit.
                Defaults to False.
            apply_permutation (bool, optional): Whether to apply a fixed permutation (via SWAP gates) between layers.
                Defaults to False.
            permutation (np.ndarray, optional): Permutation array for qubit reordering. If None and apply_permutation
                is True, a default reverse-order permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.reps: int = reps
        self.cyclic_entanglement: bool = cyclic_entanglement
        self.apply_permutation: bool = apply_permutation

        if self.apply_permutation:
            if permutation is None:
                # Default permutation: reverse the order of qubits
                self.permutation: np.ndarray = np.arange(self.n_qubits)[::-1]
            else:
                self.permutation: np.ndarray = np.array(permutation)
        else:
            self.permutation = None

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create quantum circuit for the layered multi-axis encoding feature map.
        The input x must be an array of 80 features (10 qubits × 8 features per qubit).

        Args:
            x (np.ndarray): Input data with shape (80,).
        """
        if len(x) != 8 * self.n_qubits:
            raise ValueError(f"Input data must have {8 * self.n_qubits} features, got {len(x)}.")

        # Repeat the encoding–entanglement block for the specified number of layers
        for layer in range(self.reps):
            # Local rotational encoding for each qubit
            for j in range(self.n_qubits):
                # Extract the group of 8 features for qubit j
                features = x[8 * j: 8 * (j + 1)]
                # Apply rotations: RZ, RX, RZ, RY, RZ, RX, RY, RZ with angles scaled by π
                qml.RZ(phi=np.pi * features[0], wires=j)
                qml.RX(phi=np.pi * features[1], wires=j)
                qml.RZ(phi=np.pi * features[2], wires=j)
                qml.RY(phi=np.pi * features[3], wires=j)
                qml.RZ(phi=np.pi * features[4], wires=j)
                qml.RX(phi=np.pi * features[5], wires=j)
                qml.RY(phi=np.pi * features[6], wires=j)
                qml.RZ(phi=np.pi * features[7], wires=j)

            # Entanglement layer: Apply controlled-Z between each pair of adjacent qubits
            for j in range(self.n_qubits - 1):
                qml.CZ(wires=[j, j + 1])
            # Optionally add a cyclic entanglement between the last and the first qubit
            if self.cyclic_entanglement:
                qml.CZ(wires=[self.n_qubits - 1, 0])

            # Optionally apply a fixed permutation between layers (except after the final layer)
            if self.apply_permutation and layer < self.reps - 1:
                self._apply_permutation()

    def _apply_permutation(self) -> None:
        """
        Apply a fixed permutation to the qubits using SWAP gates based on self.permutation.
        The permutation reorders the qubit states so that the qubit in position i is moved to
        the position specified by self.permutation[i].
        """
        n = self.n_qubits
        # Convert permutation array to list for processing
        perm = self.permutation.tolist()
        visited = [False] * n

        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = perm[j]
                # If the cycle length is greater than 1, decompose it into SWAP operations
                if len(cycle) > 1:
                    # For a cycle [a, b, c, ...], perform SWAP(a, b), SWAP(a, c), ... to implement the cycle
                    for k in range(1, len(cycle)):
                        qml.SWAP(wires=[cycle[0], cycle[k]])
