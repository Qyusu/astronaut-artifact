import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CorrelationOptimizedRoundRobinFeatureMap(BaseFeatureMap):
    """Correlation-Optimized Round Robin with Dual Local-Mixing Layer Feature Map.
    
    This feature map first reorders the 80 PCA features via a permutation σ (obtained from a preliminary
    correlation analysis) so that highly correlated features are distributed across qubits.
    The reordered features are then assigned in a round-robin fashion such that, for each qubit q (q = 0, …, n_qubits-1),
    the encoded features are x_{σ(q + n_qubits * k)} for k = 0,...,7. Each feature is embedded using a rotation gate
    with rotation angle π·x and a fixed cyclic axis ordering:
        - RX if (rotation index mod 3) == 1,
        - RY if (rotation index mod 3) == 2,
        - RZ if (rotation index mod 3) == 0.
    After the encoding, three layers are applied:
      1. A ring of CNOT gates that creates local entanglement by connecting adjacent qubits (with the last qubit
         connected back to the first).
      2. An intermediate mixing layer that applies a shallow set of alternating CNOT and CZ gates on selected pairs.
         In this example, each qubit in the first half of the register is paired with the corresponding qubit in the
         second half (for n_qubits=10, pairs (0,5), (1,6), (2,7), (3,8), (4,9)), with the gate type alternating.
      3. A global entanglement layer using a complete graph of CZ gates connecting every pair of qubits.
    The final state is given by:
      |Φ(x)⟩ = U_global^(CZ) · U_local^(IM) · U_local^(ring) · [⊗_{q=0}^{n_qubits-1} ∏_{k=0}^{7} R_{axis(k+1)}(π·x_{σ(q+n_qubits·k)})] |0⟩^(⊗n_qubits).
    
    Note:
      - By default, if no permutation σ is provided, the identity permutation is used (i.e. σ(i)=i).
      - Although the design is general with respect to the number of qubits, the provided parameters assume execution on
        a 10-qubit simulator (80 features total).
    """

    def __init__(self, n_qubits: int, permutation: np.ndarray = None) -> None:
        """Initialize the Correlation-Optimized Round Robin Feature Map.
        
        Args:
            n_qubits (int): Number of qubits. For an 80-feature input, n_qubits should be 10.
            permutation (np.ndarray, optional): An array of integers representing the permutation σ to reorder features.
                If None, the identity permutation is used. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.features_per_qubit: int = 8  # Each qubit encodes 8 features (total 8*n_qubits = 80 features)
        self.total_features: int = self.n_qubits * self.features_per_qubit

        # Set permutation σ for reordering features; default is identity if not provided
        if permutation is None:
            self.permutation: np.ndarray = np.arange(self.total_features)
        else:
            if len(permutation) != self.total_features:
                raise ValueError(f"Permutation must have length {self.total_features}, but got {len(permutation)}")
            self.permutation: np.ndarray = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Correlation-Optimized Round Robin with Dual Local-Mixing Layer Feature Map.
        
        The circuit consists of the following steps:
          1. Feature Encoding: Each qubit q is encoded with features x_{σ(q + n_qubits·k)} for k = 0,...,7 using rotation
             gates with rotation angle π·x and axes chosen cyclically (RX, RY, RZ).
          2. Ring Local Entanglement: A ring of CNOT gates entangles adjacent qubits.
          3. Intermediate Mixing Layer: A shallow layer of alternating CNOT and CZ gates on selected qubit pairs
             (pairs (0, n_qubits/2), (1, n_qubits/2+1), etc.).
          4. Global Entanglement: A complete graph of CZ gates fully interconnects the qubits.
        
        Args:
            x (np.ndarray): Input feature vector with shape (total_features,). Expected to be normalized (e.g., in [0,1]).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must be of dimension {self.total_features}, but got {x.shape[0]}")

        def apply_rotation(angle: float, rot_index: int, wire: int) -> None:
            """Apply a rotation gate on the given wire using a cyclic axis order.
            
            Args:
                angle (float): Rotation angle in radians.
                rot_index (int): Determines which rotation gate to use (based on rot_index mod 3):
                                 1 -> RX, 2 -> RY, 0 -> RZ.
                wire (int): The target qubit.
            """
            if rot_index % 3 == 1:
                qml.RX(phi=angle, wires=[wire])
            elif rot_index % 3 == 2:
                qml.RY(phi=angle, wires=[wire])
            else:
                qml.RZ(phi=angle, wires=[wire])

        # Step 1: Feature Encoding
        # For each qubit, assign features in a round-robin fashion based on the permutation σ
        for qubit in range(self.n_qubits):
            for k in range(self.features_per_qubit):
                # Compute the feature index using round-robin assignment
                feature_position = qubit + self.n_qubits * k
                permuted_index = int(self.permutation[feature_position])
                angle = np.pi * x[permuted_index]
                # Use cyclic rotation order: (k+1) determines the gate type: 1->RX, 2->RY, 0->RZ
                apply_rotation(angle, rot_index=k + 1, wire=qubit)

        # Step 2: Ring Local Entanglement
        for i in range(self.n_qubits - 1):
            qml.CNOT(wires=[i, i + 1])
        qml.CNOT(wires=[self.n_qubits - 1, 0])

        # Step 3: Intermediate Mixing Layer
        # Example: Pair each qubit in the first half with the corresponding qubit in the second half.
        half = self.n_qubits // 2
        for i in range(half):
            target = i + half
            # Alternate gate type: even-indexed pairs use CNOT, odd-indexed pairs use CZ
            if i % 2 == 0:
                qml.CNOT(wires=[i, target])
            else:
                qml.CZ(wires=[i, target])

        # Step 4: Global Entanglement
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.CZ(wires=[i, j])
