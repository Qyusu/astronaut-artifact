import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class DoubleLayerCalibratedEncodingInterleavedCyclicEntFeatureMap(BaseFeatureMap):
    """Double-Layer Calibrated Encoding with Interleaved Cyclic Entanglement Feature Map.

    This feature map implements a two-stage encoding procedure on an 80-dimensional input vector by splitting
    it into non-overlapping blocks corresponding to each qubit. In the first encoding stage, each block of 8 features
    is applied to a qubit via an RY rotation followed by an RZ rotation using calibration parameters (alpha, beta).
    A forward cyclic entanglement is then applied using CNOT gates connecting qubit q to qubit (q+1) mod n_qubits.

    In the second stage, the same block structure is re-encoded using a different set of calibration parameters
    (alpha_prime, beta_prime), followed by a reverse cyclic entanglement connecting qubit q to qubit (q-1) mod n_qubits.

    The overall circuit is given by:

        |Φ(x)⟩ = U_ring^(2)' [⊗_(q=1)^(10) ∏_(k=1)^(8) (Rz(beta' * x_{8(q-1)+k}) Ry(alpha' * x_{8(q-1)+k}))]
                  × U_ring^(1) [⊗_(q=1)^(10) ∏_(k=1)^(8) (Rz(beta * x_{8(q-1)+k}) Ry(alpha * x_{8(q-1)+k}))] |0⟩^(⊗10),

    where 
        U_ring^(1) is the forward cyclic entanglement: ∏_(q=1)^(10) CNOT_{q, (q+1) mod 10},
        U_ring^(2)' is the reverse cyclic entanglement: ∏_(q=1)^(10) CNOT_{q, (q-1) mod 10}.

    Args:
        n_qubits (int): Number of qubits, ideally 10 for an 80-dimensional input with 8 features per qubit.
        alpha (float, optional): Calibration constant for the first RY rotations. Default is 0.5.
        beta (float, optional): Calibration constant for the first RZ rotations. Default is 0.3.
        alpha_prime (float, optional): Calibration constant for the second RY rotations. Default is 0.6.
        beta_prime (float, optional): Calibration constant for the second RZ rotations. Default is 0.4.
    """

    def __init__(self, n_qubits: int, alpha: float = 0.5, beta: float = 0.3, alpha_prime: float = 0.6, beta_prime: float = 0.4) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.alpha: float = alpha
        self.beta: float = beta
        self.alpha_prime: float = alpha_prime
        self.beta_prime: float = beta_prime

    def feature_map(self, x: np.ndarray) -> None:
        """Creates the quantum circuit for the double-layer calibrated encoding with interleaved cyclic entanglement.

        The 80-dimensional input vector is split into non-overlapping blocks, one per qubit. In the first encoding stage,
        each feature in the block is used to perform an RY and then an RZ rotation on the corresponding qubit using
        the parameters (alpha, beta). A forward cyclic entanglement layer is then applied via CNOT gates connecting
        each qubit to its immediate neighbor (with the last qubit linking back to the first).

        In the second stage, the same block structure is re-encoded using a distinct set of calibration parameters
        (alpha_prime, beta_prime) before applying a reverse cyclic entanglement layer, where each qubit is entangled
        with its previous neighbor.

        Args:
            x (np.ndarray): Input data array with shape (80,).
        """
        # Ensure the input length is divisible by the number of qubits
        if len(x) % self.n_qubits != 0:
            raise ValueError(f"Input length {len(x)} is not divisible by the number of qubits {self.n_qubits}.")

        block_size: int = len(x) // self.n_qubits

        # First encoding stage: apply local rotations on each qubit using calibration constants alpha and beta
        for q in range(self.n_qubits):
            start_index: int = q * block_size
            end_index: int = (q + 1) * block_size
            block: np.ndarray = x[start_index:end_index]
            for feature in block:
                # Apply RY rotation scaled by alpha
                qml.RY(phi=self.alpha * feature, wires=[q])
                # Apply RZ rotation scaled by beta
                qml.RZ(phi=self.beta * feature, wires=[q])

        # First entanglement layer: forward cyclic entanglement
        for q in range(self.n_qubits):
            target: int = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])

        # Second encoding stage: re-encode using different calibration constants alpha_prime and beta_prime
        for q in range(self.n_qubits):
            start_index: int = q * block_size
            end_index: int = (q + 1) * block_size
            block: np.ndarray = x[start_index:end_index]
            for feature in block:
                # Apply RY rotation scaled by alpha_prime
                qml.RY(phi=self.alpha_prime * feature, wires=[q])
                # Apply RZ rotation scaled by beta_prime
                qml.RZ(phi=self.beta_prime * feature, wires=[q])

        # Second entanglement layer: reverse cyclic entanglement
        for q in range(self.n_qubits):
            target: int = (q - 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
