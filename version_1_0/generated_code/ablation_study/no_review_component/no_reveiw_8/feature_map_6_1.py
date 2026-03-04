import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class EnhancedOverlappingDoubleBlockFeatureMapV6(BaseFeatureMap):
    """Enhanced Overlapping Double-Block Feature Map V6.

    This feature map encodes an 80-dimensional, PCA-reduced input vector (with values normalized to [0,1])
    into a 10-qubit circuit using a dual overlapping encoding strategy.

    The circuit is constructed as follows:
      1. Initialization: Apply Hadamard gates on all qubits to create a uniform superposition.

      2. For each qubit q (1-indexed, corresponding to wires 0,...,9 in code):
         a. Primary Block (8 features):
            - For the 8 features assigned to qubit q (features 8*(q-1)+1 to 8*q), apply rotations with angle θ = π*x.
            - Use Rz for odd-indexed features and Ry for even-indexed features (indices are considered in the block as 1,...,8).
         b. Forward Block (4 features):
            - Apply Rx rotations to encode 4 features from the subsequent block (with modulo wrap-around).
            - The feature index is given by: ((8*(q)+j) mod 80), with j = 1,...,4 (adjusted for 0-indexing).
         c. Backward Block (4 features):
            - Apply Rx rotations to encode 4 features from the preceding block (using modulo arithmetic).
            - The feature index is given by: ((8*(q) - j - 1) mod 80) for j = 1,...,4.
            (Note: In this formulation, the backward block for a qubit overlaps with its own primary block.)

      3. Entanglement Layers:
         a. Ring Entanglement: Apply CNOT gates in a ring topology connecting each qubit to its neighbor.
         b. Offset Entanglement: Apply CZ gates connecting each qubit to the qubit offset by 3 positions (modulo n_qubits).
         c. Star Entanglement: Designate the first qubit as central and apply CNOT gates from it to every other qubit.

    Full circuit (applied in order):
      H^(⊗10) → [⊗_{q=1}^{10} (U_primary^(q)(x) · U_forward^(q)(x) · U_backward^(q)(x))]
          → U_ring → U_offset → U_star

    Quantum kernel:
      K(x,x') = |⟨0| U†(x) U(x') |0⟩|^2
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Enhanced Overlapping Double-Block Feature Map V6.

        Args:
            n_qubits (int): Number of qubits (expected to be 10 for the simulator).
            scale (float, optional): Scaling factor for the rotation angles. Defaults to π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Enhanced Overlapping Double-Block Feature Map V6.

        The circuit applies the following steps sequentially:
          1. Initialization: Hadamard gates on all qubits.
          2. For each qubit q (0-indexed):
             a. Primary Block: Apply 8 rotations with angles π*x for features [8*q, ..., 8*q+7] using:
                - RZ for odd-indexed features in the block (k+1 odd)
                - RY for even-indexed features in the block (k+1 even)
             b. Forward Block: Apply 4 RX rotations using features from the subsequent block.
                - For j = 1,...,4, the feature index is computed as: (8*(q+1) + j - 1) mod 80.
             c. Backward Block: Apply 4 RX rotations using features from the preceding block.
                - For j = 1,...,4, the feature index is computed as: (8*(q+1) - j - 1) mod 80.
          3. Entanglement Layers:
             a. Ring Entanglement: CNOT between each qubit and its immediate neighbor.
             b. Offset Entanglement: CZ between each qubit and the qubit offset by 3 positions.
             c. Star Entanglement: CNOTs from the central qubit (wire 0) to all other qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,), with values normalized to [0, 1].
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Initialization - Apply Hadamard gate on all qubits to create a uniform superposition
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Encoding on each qubit
        # Loop over each qubit (0-indexed)
        for q in range(self.n_qubits):
            # a. Primary Block: 8 features per qubit
            #    Features indices: 8*q to 8*q+7
            for k in range(1, 9):  # k = 1, 2, ..., 8 (one-indexed within block)
                idx = 8 * q + (k - 1)  # Convert to 0-indexed
                angle = self.scale * x[idx]
                if (k % 2) == 1:
                    # For odd-indexed features in the block, use RZ
                    qml.RZ(phi=angle, wires=[q])
                else:
                    # For even-indexed features, use RY
                    qml.RY(phi=angle, wires=[q])

            # b. Forward Block: 4 features from the subsequent group (with wrap-around)
            #    For j = 1 to 4, feature index = ((8*(q+1) + j - 1) mod 80)
            for j in range(1, 5):
                fwd_idx = (8 * (q + 1) + j - 1) % 80
                angle = self.scale * x[fwd_idx]
                qml.RX(phi=angle, wires=[q])

            # c. Backward Block: 4 features from the preceding group (with wrap-around)
            #    For j = 1 to 4, feature index = ((8*(q + 1) - j - 1) mod 80)
            for j in range(1, 5):
                bwd_idx = (8 * (q + 1) - j - 1) % 80
                angle = self.scale * x[bwd_idx]
                qml.RX(phi=angle, wires=[q])

        # Step 3: Entanglement Layers

        # a. Ring Entanglement: Apply CNOT gates in a ring topology
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # b. Offset Entanglement: Apply CZ gates connecting each qubit to the qubit offset by 3 positions
        for q in range(self.n_qubits):
            target = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target])

        # c. Star Entanglement: Designate qubit 0 as central and entangle it with all other qubits
        for q in range(1, self.n_qubits):
            qml.CNOT(wires=[0, q])
