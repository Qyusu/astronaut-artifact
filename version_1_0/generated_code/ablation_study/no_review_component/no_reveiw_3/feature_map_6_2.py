import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional import for DCT transformation
from scipy.fft import dct


class DCTEnhancedMixerEncodingMap(BaseFeatureMap):
    """
    DCT-Enhanced Mixer Encoding Map feature map.

    In this feature map, the original 80-dimensional PCA-reduced input is first transformed by a fixed 80×80
    Discrete Cosine Transform (DCT), converting the spatial information into its frequency-domain representation.
    The resulting DCT coefficients are then normalized by dividing by a fixed constant.
    These normalized coefficients are partitioned into 10 groups of 8 coefficients, with each group assigned to a distinct qubit.
    For each qubit, the encoding is performed by sequentially applying an RY rotation with an angle equal to (π/2) times
    the normalized coefficient followed by an RZ rotation with an angle equal to (π/4) times the normalized coefficient.
    This is followed by a full mixer entanglement layer that applies ControlledPhaseShift gates between every pair of qubits
    with a constant phase of π/6, ensuring full connectivity and integration of global correlations.

    Hyperparameters:
        scale_y (float): Scaling factor for the RY rotation. Defaults to π/2.
        scale_z (float): Scaling factor for the RZ rotation. Defaults to π/4.
        full_mixer_phase (float): Phase angle for the global entanglement (controlled-phase) gates. Defaults to π/6.
        norm_const (float): Normalization constant for the DCT coefficients. Defaults to 1.0.

    Note:
        - The input x must be an 80-dimensional vector.
        - Although the design is independent of the number of qubits, it is intended for execution on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, scale_y: float = np.pi/2, scale_z: float = np.pi/4, full_mixer_phase: float = np.pi/6, norm_const: float = 1.0) -> None:
        """Initialize the DCT-Enhanced Mixer Encoding Map feature map.

        Args:
            n_qubits (int): Number of qubits; for the 80-dimensional input, 10 qubits are typically used.
            scale_y (float, optional): Scaling factor for the RY rotation. Defaults to π/2.
            scale_z (float, optional): Scaling factor for the RZ rotation. Defaults to π/4.
            full_mixer_phase (float, optional): Phase angle for the global entanglement layer (CP gates). Defaults to π/6.
            norm_const (float, optional): Fixed constant for normalizing the DCT coefficients. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scale_y: float = scale_y
        self.scale_z: float = scale_z
        self.full_mixer_phase: float = full_mixer_phase
        self.norm_const: float = norm_const
        
        # Total number of features in the PCA-reduced input
        self.total_features: int = 80
        
        # Partition the 80 coefficients into groups of 8 for each qubit (i.e., 10 groups in total)
        self.coeffs_per_qubit: int = 8

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the DCT-Enhanced Mixer Encoding Map.
        
        The circuit consists of the following stages:
          1. DCT Transformation: The 80-dimensional input vector is transformed using a fixed 80×80 DCT
             to obtain its frequency-domain representation.
          2. Encoding: The DCT coefficients are normalized by dividing by norm_const and then partitioned
             into 10 groups of 8 coefficients. For each qubit, each coefficient in its assigned group is used to
             sequentially apply an RY rotation (with angle scale_y * (coefficient/norm_const)) followed by an
             RZ rotation (with angle scale_z * (coefficient/norm_const)).
          3. Global Entanglement Layer: Full connectivity is established by applying ControlledPhaseShift
             gates with a fixed phase (full_mixer_phase) between every pair of qubits.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Validate the input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Step 1: Apply the fixed Discrete Cosine Transform (DCT) to the input
        dct_coeffs: np.ndarray = dct(x, type=2, norm='ortho')
        
        # Step 2: Encode the normalized DCT coefficients into qubit rotations
        # Partition the 80 coefficients into 10 groups of 8
        for qubit in range(self.n_qubits):
            start_idx: int = qubit * self.coeffs_per_qubit
            end_idx: int = start_idx + self.coeffs_per_qubit
            
            # For each coefficient assigned to the current qubit, apply RY followed by RZ rotations
            for coeff in dct_coeffs[start_idx:end_idx]:
                normalized_coeff: float = coeff / self.norm_const
                # Apply RY rotation with angle = (π/2) * normalized_coefficient
                qml.RY(phi=self.scale_y * normalized_coeff, wires=[qubit])
                # Apply RZ rotation with angle = (π/4) * normalized_coefficient
                qml.RZ(phi=self.scale_z * normalized_coeff, wires=[qubit])
        
        # Step 3: Global Entanglement Layer
        # Apply all-to-all ControlledPhaseShift gates with phase = full_mixer_phase
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.full_mixer_phase, wires=[i, j])
