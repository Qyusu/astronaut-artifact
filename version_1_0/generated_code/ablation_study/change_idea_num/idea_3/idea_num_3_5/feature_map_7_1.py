import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class CalibratedFixedOverlapWith2to1EntanglementCycle(BaseFeatureMap):
    """
    Calibrated Fixed Overlap with 2:1 Entanglement Cycle feature map.

    This feature map first reorders an 80-dimensional input vector using a PCA-based permutation so that strongly
    correlated features are placed adjacently. The reordered input is then partitioned into layers, each of which
    encodes pairs of features onto each qubit via sequential R_z and R_y rotations (with rotation angles set to
    2π times the normalized feature values). Most layers use a non-overlapping segmentation, meaning that the
    features are grouped in consecutive, non-overlapping pairs. However, every third layer adopts a fixed one-feature
    overlap – the segmentation window is shifted by one position so that the last feature from the previous layer
    is reused. This fixed calibration of overlap is designed to capture boundary correlations.

    The entanglement schedule follows a 2:1 cycle: in layers where l mod 3 ≠ 0 (i.e. layers 1, 2, 4, ...), a local
    ring entanglement is applied using cyclic CNOT gates; whereas in every third layer (l mod 3 = 0), a global entanglement
    is applied via a fully-connected CNOT network to enhance long-range correlations.

    The encoding for each layer l (with l starting at 1) and qubit q (with q from 1 to n) is given by:

      For non-overlapping layers (l mod 3 ≠ 0):
          f(l, q) = (l - 1) * (2 * n) + 2q - 1
      For overlapping layers (l mod 3 = 0):
          f(l, q) = (l - 1) * (2 * n) + 2q - 2

    The rotation operations applied on qubit q in layer l are:
          R_z(2π · x_{π(f(l, q))}) and R_y(2π · x_{π(f(l, q) + 1)})

    The entanglement operation E(l) is defined as:
          E(l) = U_ring if l mod 3 ≠ 0
          E(l) = U_global if l mod 3 = 0

    Overall, the quantum feature map is:
          |Φ(x)⟩ = ∏ₗ₌₁ᴸ [ E(l) ⊗ ( ⨂₍q=1₎ⁿ ( R_z(2π · x_{π(f(l, q))}) R_y(2π · x_{π(f(l, q)+1)}) ) ) ] |0⟩.
    """

    def __init__(self, n_qubits: int = 10, L: int = None, permutation: np.ndarray = None) -> None:
        """
        Initialize the Calibrated Fixed Overlap with 2:1 Entanglement Cycle feature map.

        Args:
            n_qubits (int): Number of qubits to use in the circuit. Default is 10.
            L (int, optional): Total number of layers. Each layer encodes pairs of features from the 80-dimensional input.
                               If None, it is set to 4, which for 10 qubits roughly covers 79-80 features.
            permutation (np.ndarray, optional): A permutation array of length 80 to reorder the input features based on PCA.
                                                If None, the identity permutation is used.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        # Set total number of layers; default to 4 if not provided
        if L is None:
            self.L = 4
        else:
            self.L = L
        
        # Set the static PCA-based permutation; default to identity if not provided
        if permutation is None:
            self.permutation = np.arange(80)
        else:
            if len(permutation) != 80:
                raise ValueError("Permutation array must be of length 80.")
            self.permutation = permutation

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Calibrated Fixed Overlap with 2:1 Entanglement Cycle feature map.

        The 80-dimensional input x is first reordered according to the stored permutation. For each layer l (1 ≤ l ≤ L),
        each qubit q (1 ≤ q ≤ n_qubits) is encoded by applying an R_z rotation followed by an R_y rotation. The feature index
        used for encoding is determined by the function f(l, q) defined below, with a fixed one-feature overlap in every
        third layer (i.e. when l mod 3 = 0).

        For a given layer l and qubit q:
          if (l mod 3) ≠ 0 (non-overlapping layer):
              index = (l - 1) * (2 * n_qubits) + 2q - 1
          else (overlapping layer, l mod 3 = 0):
              index = (l - 1) * (2 * n_qubits) + 2q - 2

        (Here, the computed index is 1-indexed; it is converted to 0-indexing by subtracting 1.)

        After encoding, the entanglement operation E(l) is applied:
            - For layers where l mod 3 ≠ 0 (i.e. l = 1, 2, 4, ...): a local ring entanglement is applied via cyclic CNOT gates.
            - For layers where l mod 3 = 0 (i.e. l = 3, 6, ...): a global entanglement is applied via a fully-connected CNOT network.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        total_features = x.shape[0]
        # Reorder input using the static PCA-based permutation
        x_reordered = x[self.permutation]

        for l in range(1, self.L + 1):
            # Loop over each qubit (using 1-indexing for the formula)
            for q in range(1, self.n_qubits + 1):
                if (l % 3) != 0:
                    # Non-overlapping layer
                    idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 1
                else:
                    # Overlapping layer: shift by one feature
                    idx = (l - 1) * (2 * self.n_qubits) + 2 * q - 2
                # Convert to 0-indexed position
                idx_0 = idx - 1
                # Get rotation angles with 2π scaling
                angle_rz = 2 * np.pi * (x_reordered[idx_0] if idx_0 < total_features else 0.0)
                angle_ry = 2 * np.pi * (x_reordered[idx_0 + 1] if (idx_0 + 1) < total_features else 0.0)
                qml.RZ(phi=angle_rz, wires=[q - 1])
                qml.RY(phi=angle_ry, wires=[q - 1])
            
            # Apply entanglement layer based on the layer index
            if (l % 3) != 0:
                # Local ring entanglement (cyclic CNOTs)
                for i in range(self.n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                qml.CNOT(wires=[self.n_qubits - 1, 0])
            else:
                # Global entanglement (fully-connected CNOT network)
                for control in range(self.n_qubits):
                    for target in range(control + 1, self.n_qubits):
                        qml.CNOT(wires=[control, target])
