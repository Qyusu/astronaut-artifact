import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DualLayerEncodingWithEarlyCZAndSubsequentSymmetricCrossEntanglementFeatureMap(BaseFeatureMap):
    """
    Dual-Layer Encoding with Early CZ and Subsequent Symmetric & Cross Entanglement Feature Map.

    This quantum feature map processes an 80-dimensional input, which is subdivided into 10 non-overlapping
    blocks (8 features per block). The circuit implements the following sequential operations:

      1. U_enc1 : For each qubit, apply a series of fixed RZ and RY rotations. The rotation angles are scaled
                  by constants beta and alpha, respectively, to encode the local features.
      2. U_ring : Apply a cyclic ring entanglement layer connecting adjacent qubits via CNOT gates.
      3. U_enc2 : Re-embed the input data using a second set of fixed rotations with new scaling constants beta_prime
                  and alpha_prime.
      4. U_CZ   : Introduce phase correlations using controlled-Z (CZ) gates. Each qubit is entangled with its
                  (q+3) mod n_qubits neighbor.
      5. U_sym  : Enhance local interactions by applying symmetric (bidirectional) entanglement with CNOT gates
                  to both left and right neighbors.
      6. U_cross: Integrate global features by coupling qubits with their diametrically opposite partners via CNOT gates.

    The overall operation on the initial state |0>^(⊗ n_qubits) is given by:

      |Φ(x)⟩ = U_cross · U_sym · U_CZ · U_enc2 · U_ring · U_enc1 |0⟩^(⊗ n_qubits).

    Hyperparameters:
      n_qubits    : Number of qubits (must evenly partition the input, e.g., 10 for 80 features).
      alpha       : Scaling constant for RY rotations in the first encoding stage (default: 0.5).
      beta        : Scaling constant for RZ rotations in the first encoding stage (default: 0.3).
      alpha_prime : Scaling constant for RY rotations in the second encoding stage (default: 0.6).
      beta_prime  : Scaling constant for RZ rotations in the second encoding stage (default: 0.4).

    Note: An optional classical pre-processing step to normalize the input (e.g., scaling to [0, π]) can be applied
          if required. This implementation assumes the input x is already appropriately scaled or that the
          rotation scaling constants account for the normalization.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        """Initialize the feature map with the specified hyperparameters.

        Args:
            n_qubits (int): Number of qubits (e.g., 10 for an 80-dimensional input).
            alpha (float, optional): Scaling constant for RY in the first encoding. Defaults to 0.5.
            beta (float, optional): Scaling constant for RZ in the first encoding. Defaults to 0.3.
            alpha_prime (float, optional): Scaling constant for RY in the second encoding. Defaults to 0.6.
            beta_prime (float, optional): Scaling constant for RZ in the second encoding. Defaults to 0.4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the feature map.

        The operations are applied in the following sequence:
          1. U_enc1  : Encode each qubit with RZ and RY rotations based on its block of 8 features.
          2. U_ring  : Apply cyclic ring entanglement via CNOT gates between adjacent qubits.
          3. U_enc2  : Re-upload the data with a second set of RZ and RY rotations using different scaling constants.
          4. U_CZ    : Introduce controlled-Z entanglement between each qubit and its (q+3) mod n_qubits neighbor.
          5. U_sym   : Apply symmetric entanglement via bidirectional CNOT gates with left and right neighbors.
          6. U_cross : Couple qubits with their diametrically opposite partners using CNOT gates.

        Args:
            x (np.ndarray): The input data array of shape (80,) with values normalized to [0, 1].

        Raises:
            ValueError: If the input length is not divisible by the number of qubits.
        """
        # Optional: Normalize input data to [0, π] if required
        # Uncomment the following line if normalization is desired:
        # x = np.pi * x

        # Verify that the input can be evenly divided among qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits  # For 80 features and 10 qubits, block_size = 8

        # U_enc1: First encoding stage - apply RZ and RY rotations on each qubit using block features
        for q in range(self.n_qubits):
            block_features = x[q * block_size:(q + 1) * block_size]
            for feature in block_features:
                qml.RZ(phi=self.beta * feature, wires=[q])
                qml.RY(phi=self.alpha * feature, wires=[q])

        # U_ring: Cyclic ring entanglement - connect each qubit to its adjacent (next) neighbor using CNOT
        for q in range(self.n_qubits):
            next_q: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, next_q])

        # U_enc2: Second encoding stage - re-upload the data with new rotation parameters
        for q in range(self.n_qubits):
            block_features = x[q * block_size:(q + 1) * block_size]
            for feature in block_features:
                qml.RZ(phi=self.beta_prime * feature, wires=[q])
                qml.RY(phi=self.alpha_prime * feature, wires=[q])

        # U_CZ: Early controlled-Z (CZ) entanglement - connect each qubit with its (q+3) mod n_qubits neighbor
        for q in range(self.n_qubits):
            target: int = (q + 3) % self.n_qubits
            qml.CZ(wires=[q, target])

        # U_sym: Symmetric entanglement - apply bidirectional CNOTs with both left and right neighbors
        for q in range(self.n_qubits):
            right_q: int = (q + 1) % self.n_qubits
            left_q: int = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, right_q])
            qml.CNOT(wires=[q, left_q])

        # U_cross: Diametrical cross entanglement - connect each qubit in the first half with its opposite partner
        half: int = self.n_qubits // 2
        for q in range(half):
            opposite: int = (q + half) % self.n_qubits
            qml.CNOT(wires=[q, opposite])

        # End of quantum feature map circuit construction
