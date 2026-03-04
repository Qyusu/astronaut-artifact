import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class AdaptiveDualCycleCyclicFeatureMapV4(BaseFeatureMap):
    """Adaptive Dual-Cycle Cyclic Feature Map V4.

    This feature map starts by preparing a balanced superposition state using Hadamard gates on all qubits.
    It then encodes an 80-dimensional pre-normalized input over two cycles with complementary rotation
    assignments and entanglement layers.

    Cycle 1:
      - The 80 features are cyclically mapped onto the available qubits.
      - For each feature i (with i ranging from 1 to 80, 1-indexed), if i is even, a RZ rotation is applied
        with an angle of π·x_i; if i is odd, an RX rotation is applied.

    Ring Entanglement:
      - A ring of CNOT gates links each qubit to its adjacent neighbor in a cyclic manner, reinforcing
        local correlations.

    Cycle 2:
      - The feature encoding is repeated with the rotation roles reversed: even-indexed features now use
        RX and odd-indexed features use RZ.

    Complete Entanglement:
      - Finally, CZ gates are applied between every pair of qubits to ensure full global mixing of feature
        information.

    The overall unitary transformation is given by:
      U(x) = U_complete · U_cycle2(x) · U_ring · U_cycle1(x) · [H^(⊗n_qubits)]
    where x is an 80-dimensional vector.
    """

    def __init__(self, n_qubits: int, scale: float = np.pi) -> None:
        """Initialize the Adaptive Dual-Cycle Cyclic Feature Map V4.

        Args:
            n_qubits (int): Number of qubits (for example, 10).
            scale (float, optional): Scaling factor for rotation angles. Default is π.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale: float = scale

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Adaptive Dual-Cycle Cyclic Feature Map V4.

        The circuit consists of the following steps:
          1. Initialization: Apply Hadamard gates on all qubits to create a balanced superposition.
          2. Cycle 1: For each feature i (1-indexed from 1 to 80), cyclically encode the feature on a qubit.
             Use RZ for even-indexed features and RX for odd-indexed features with angle = π·x_i.
          3. Ring Entanglement: Apply CNOT gates between each qubit and its neighbor (cyclic).
          4. Cycle 2: Repeat the encoding of all 80 features with reversed rotation roles:
             use RX for even-indexed features and RZ for odd-indexed features.
          5. Complete Entanglement: Apply CZ gates between every pair of qubits for full global mixing.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != 80:
            raise ValueError("Input data must be an 80-dimensional vector.")

        # Step 1: Initialization - apply Hadamard gates on all qubits
        for q in range(self.n_qubits):
            qml.Hadamard(wires=[q])

        # Step 2: Cycle 1 - Encode features with RZ for even indices and RX for odd (1-indexed)
        for idx in range(80):
            wire = idx % self.n_qubits
            angle = self.scale * x[idx]
            i = idx + 1  # converting to 1-indexed feature number
            if i % 2 == 0:  # even-indexed feature: use RZ
                qml.RZ(phi=angle, wires=[wire])
            else:  # odd-indexed feature: use RX
                qml.RX(phi=angle, wires=[wire])

        # Step 3: Ring Entanglement - Apply CNOT gates in a cyclic ring
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Step 4: Cycle 2 - Encode features with reversed roles: RX for even, RZ for odd
        for idx in range(80):
            wire = idx % self.n_qubits
            angle = self.scale * x[idx]
            i = idx + 1  # 1-indexed feature number
            if i % 2 == 0:  # even-indexed feature: use RX now
                qml.RX(phi=angle, wires=[wire])
            else:  # odd-indexed feature: use RZ now
                qml.RZ(phi=angle, wires=[wire])

        # Step 5: Complete Entanglement - Apply CZ gates between every pair of distinct qubits
        for q in range(self.n_qubits):
            for p in range(q + 1, self.n_qubits):
                qml.CZ(wires=[q, p])
