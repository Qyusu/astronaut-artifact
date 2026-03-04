import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from scipy.fft import dct


class OptimizedDCTFullConnectivityMap(BaseFeatureMap):
    """
    Optimized DCT Full Connectivity Map feature map.

    This feature map works entirely in the frequency domain. It performs the following steps:
      1. Compute an 80×80 fixed Discrete Cosine Transform (DCT) on the 80-dimensional input vector, yielding 80
         frequency coefficients.
      2. Pre-encoding normalization: The DCT coefficients are normalized by dividing by their maximum absolute value to
         stabilize the rotation angles.
      3. Frequency encoding: The normalized coefficients are partitioned into 10 disjoint groups of 8 coefficients.
         For each qubit (indexed 0 to 9), an RY rotation with an angle equal to (π/3) times the coefficient is applied,
         immediately followed by an RZ rotation with an angle equal to (π/4) times the coefficient.
      4. Full connectivity entanglement: An all-to-all entanglement layer is applied by using controlled-phase gates
         (CP) between every pair of qubits with a fixed phase of (π/8).

    Hyperparameters:
      - freq_ry_scale (float): Scaling factor for the RY rotations in the frequency encoding. Default is π/3.
      - freq_rz_scale (float): Scaling factor for the RZ rotations in the frequency encoding. Default is π/4.
      - entangle_phase (float): Phase for the all-to-all controlled-phase entanglement gates. Default is π/8.

    Note:
      - The input x must be an 80-dimensional NumPy array (shape (80,)).
      - This circuit is designed to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, 
                 freq_ry_scale: float = np.pi/3, 
                 freq_rz_scale: float = np.pi/4, 
                 entangle_phase: float = np.pi/8) -> None:
        """Initialize the Optimized DCT Full Connectivity Map feature map.

        Args:
            n_qubits (int): Number of qubits; designed to be used with 10 qubits.
            freq_ry_scale (float, optional): Scaling factor for the frequency-domain RY rotations. Defaults to π/3.
            freq_rz_scale (float, optional): Scaling factor for the frequency-domain RZ rotations. Defaults to π/4.
            entangle_phase (float, optional): Phase for the all-to-all controlled-phase gates. Defaults to π/8.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.freq_ry_scale: float = freq_ry_scale
        self.freq_rz_scale: float = freq_rz_scale
        self.entangle_phase: float = entangle_phase

        self.total_features: int = 80  # total input dimensions
        self.freq_features_per_qubit: int = 8  # number of DCT coefficients per qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Optimized DCT Full Connectivity Map.

        The circuit applies the following steps:
          1. Compute the fixed DCT of the input vector x (of length 80), yielding 80 frequency coefficients.
          2. Normalize the DCT coefficients to stabilize the rotation angles.
          3. Encode the frequency information on each qubit by dividing the normalized coefficients into 10 groups of 8.
             For each qubit j (0-indexed), the 8 assigned coefficients are encoded by applying an RY rotation with
             angle (π/3)*coefficient followed by an RZ rotation with angle (π/4)*coefficient.
          4. Apply a full connectivity entanglement layer using all-to-all controlled-phase (CP) gates with a fixed
             phase of π/8 between every pair of qubits.

        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")

        # Step 1: Compute the fixed DCT of the input vector
        dct_coeffs = dct(x, norm='ortho')

        # Step 2: Normalize the DCT coefficients to ensure stable rotation angles
        max_val = np.max(np.abs(dct_coeffs))
        if max_val != 0:
            norm_dct = dct_coeffs / max_val
        else:
            norm_dct = dct_coeffs

        # Step 3: Frequency encoding
        # Partition the normalized coefficients into 10 groups of 8 and apply rotations on each corresponding qubit
        for j in range(self.n_qubits):
            start = j * self.freq_features_per_qubit
            end = start + self.freq_features_per_qubit
            for coeff in norm_dct[start:end]:
                # Apply RY rotation followed by RZ rotation on qubit j
                qml.RY(phi=self.freq_ry_scale * coeff, wires=[j])
                qml.RZ(phi=self.freq_rz_scale * coeff, wires=[j])

        # Step 4: Full connectivity entanglement layer using all-to-all Controlled-Phase gates
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.entangle_phase, wires=[i, j])
