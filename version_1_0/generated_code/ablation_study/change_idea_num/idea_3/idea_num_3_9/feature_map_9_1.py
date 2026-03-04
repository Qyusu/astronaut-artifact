import numpy as np
np.seterr(divide='ignore', invalid='ignore', over='ignore')
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SpectrallyTunedMapWithHybridCPandCZEntanglement(BaseFeatureMap):
    """Spectrally Tuned Map with Hybrid CP and CZ Entanglement.

    This feature map encodes an 80-dimensional PCA-reduced and normalized input into a 10-qubit circuit by uniformly
    interleaving the input features. Each qubit (q = 0,...,9) receives 8 features from indices {q, q+10, q+20, ..., q+70}.
    The encoding is applied in a symmetric dual-axis manner: the first 4 features on each qubit are encoded via R_y rotations
    and the remaining 4 via R_x rotations. Both types of rotations use an angle computed as

        angle = π * x + (π/5),

    where the fixed offset π/5 is determined via offline spectral tuning to match the data’s periodicity.

    The entanglement stage (V) comprises multiple layers:
      • A local entanglement layer using CNOT gates with offset = 1 (adjacent qubits).
      • A medium-range entanglement layer using CNOT gates with offset = 2 (next-nearest neighbors).
      • A CP entanglement layer using ControlledPhaseShift with phase π/2 at offset = 5 to encode long-range correlations.
      • A CZ entanglement layer implemented via a parameterized diagonal unitary (using DiagonalQubitUnitary) with offset = 4
        and effective phase π/4 to capture complementary phase interactions with moderated strength.

    Finally, the encoding is re-uploaded (E') using a cyclic permutation that shifts the feature indices by 1 modulo 8, i.e.,
    for each qubit, the new index is computed as:

         new_index = q + n_qubits * ((j + cyclic_shift) mod 8)

    with cyclic_shift = 1 by default. This re-uploading reinforces the quantum state's Fourier spectrum and enhances
    kernel discriminability.

    An optional custom feature ordering can be provided via the 'weight_order' parameter; otherwise, the default mapping
    is used: w(q, j) = q + n_qubits * j.

    Attributes:
        n_qubits (int): Number of qubits (default: 10).
        rotation_scaling (float): Scaling factor for rotations (default: π).
        rotation_offset (float): Fixed offset added to each rotation (default: π/5).
        cp_phase (float): Phase for the ControlledPhaseShift gate (default: π/2).
        cz_phase (float): Effective phase for the CZ layer (default: π/4).
        cyclic_shift (int): Cyclic shift (mod 8) used in the re-uploading stage (default: 1).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 rotation_scaling: float = np.pi,
                 rotation_offset: float = np.pi/5,
                 cp_phase: float = np.pi/2,
                 cz_phase: float = np.pi/4,
                 cyclic_shift: int = 1,
                 weight_order: list = None) -> None:
        """Initialize the Spectrally Tuned Map with Hybrid CP and CZ Entanglement.

        Args:
            n_qubits (int, optional): Number of qubits. Defaults to 10.
            rotation_scaling (float, optional): Scaling factor for rotation angles. Defaults to π.
            rotation_offset (float, optional): Fixed offset for rotations. Defaults to π/5.
            cp_phase (float, optional): Phase for the CP entanglement layer. Defaults to π/2.
            cz_phase (float, optional): Effective phase for the CZ layer. Defaults to π/4.
            cyclic_shift (int, optional): Cyclic shift for re-uploading stage (mod 8). Defaults to 1.
            weight_order (list, optional): Custom ordering for feature indices. If None, defaults to uniform interleaving.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.rotation_scaling = rotation_scaling
        self.rotation_offset = rotation_offset
        self.cp_phase = cp_phase
        self.cz_phase = cz_phase
        self.cyclic_shift = cyclic_shift
        self.weight_order = weight_order

        # Fixed entanglement offsets
        self.cnot_offset1 = 1  # adjacent qubits
        self.cnot_offset2 = 2  # next-nearest neighbors
        self.cp_offset = 5     # CP entanglement layer offset
        self.cz_offset = 4     # CZ entanglement layer offset

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Spectrally Tuned Map with Hybrid CP and CZ Entanglement.

        The input x must be an 80-dimensional numpy array (normalized to [0, 1]).
        The circuit consists of three parts:
          E  : The initial symmetric dual-axis encoding, where for each qubit q:
                    - For j = 0,1,2,3, apply R_y with angle = rotation_scaling * x[q + n_qubits * j] + rotation_offset.
                    - For j = 4,5,6,7, apply R_x with the same angle formula.
          V  : The entanglement stage, which applies:
                    - A CNOT layer with offset = cnot_offset1.
                    - A CNOT layer with offset = cnot_offset2.
                    - A CP layer with ControlledPhaseShift (phase = cp_phase) at offset = cp_offset.
                    - A CZ layer with a moderated phase, implemented via DiagonalQubitUnitary, at offset = cz_offset.
          E' : The re-uploading encoding, where for each qubit q, the feature indices are cyclically permuted by shifting by
               cyclic_shift (mod 8), and the same dual-axis rotations are applied.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        expected_features = self.n_qubits * 8
        if x.shape[0] != expected_features:
            raise ValueError(f"Input x must have {expected_features} features, but got {x.shape[0]}.")

        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            # E: Initial Encoding
            for q in range(self.n_qubits):
                # For j = 0 to 3, apply R_y rotations
                for j in range(4):
                    if self.weight_order is not None:
                        feature_index = self.weight_order[q + self.n_qubits * j]
                    else:
                        feature_index = q + self.n_qubits * j
                    angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                    qml.RY(phi=angle, wires=[q])
                # For j = 4 to 7, apply R_x rotations
                for j in range(4, 8):
                    if self.weight_order is not None:
                        feature_index = self.weight_order[q + self.n_qubits * j]
                    else:
                        feature_index = q + self.n_qubits * j
                    angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                    qml.RX(phi=angle, wires=[q])
            
            # V: Entanglement Stage
            # CNOT layer with offset = 1
            for q in range(self.n_qubits):
                target = (q + self.cnot_offset1) % self.n_qubits
                qml.CNOT(wires=[q, target])
            # CNOT layer with offset = 2
            for q in range(self.n_qubits):
                target = (q + self.cnot_offset2) % self.n_qubits
                qml.CNOT(wires=[q, target])
            # CP layer with offset = cp_offset
            for q in range(self.n_qubits):
                target = (q + self.cp_offset) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cp_phase, wires=[q, target])
            # CZ layer with offset = cz_offset, using a parameterized diagonal unitary
            for q in range(self.n_qubits):
                target = (q + self.cz_offset) % self.n_qubits
                # Define a diagonal unitary that applies exp(i*cz_phase) on the |11> state
                diag = np.array([1, 1, 1, np.exp(1j * self.cz_phase)])
                qml.DiagonalQubitUnitary(diag, wires=[q, target])
            
            # E': Re-uploading Encoding with Cyclic Permutation
            for q in range(self.n_qubits):
                # For j = 0 to 3, apply R_y rotations with permuted indices
                for j in range(4):
                    new_j = (j + self.cyclic_shift) % 8
                    if self.weight_order is not None:
                        feature_index = self.weight_order[q + self.n_qubits * new_j]
                    else:
                        feature_index = q + self.n_qubits * new_j
                    angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                    qml.RY(phi=angle, wires=[q])
                # For j = 4 to 7, apply R_x rotations with permuted indices
                for j in range(4, 8):
                    new_j = (j + self.cyclic_shift) % 8
                    if self.weight_order is not None:
                        feature_index = self.weight_order[q + self.n_qubits * new_j]
                    else:
                        feature_index = q + self.n_qubits * new_j
                    angle = self.rotation_scaling * x[feature_index] + self.rotation_offset
                    qml.RX(phi=angle, wires=[q])


# Example usage (if needed):
# dev = qml.device('default.qubit', wires=10)
# @qml.qnode(dev)
# def circuit(x):
#     feature_map = SpectrallyTunedMapWithHybridCPandCZEntanglement()
#     feature_map.feature_map(x)
#     return qml.state()

# x_input = np.ones(80)  # Example input
# state = circuit(x_input)
# print(state)
