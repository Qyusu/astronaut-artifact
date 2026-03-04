import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from scipy.fft import dct


class WindowedDCTOverlapMixerMap(BaseFeatureMap):
    """
    Windowed DCT Overlap Mixer Map feature map.

    This quantum feature map performs the following steps:
      1. Applies a Hadamard gate on every qubit to create a balanced superposition.
      2. Computes a fixed 80x80 Discrete Cosine Transform (DCT) of the input 80-dimensional vector.
         The DCT coefficients are normalized to the range [-1, 1] by dividing by the maximum absolute value.
      3. For each qubit j (with j = 1,...,n_qubits), an overlapping cyclic window is used to select 12 DCT
         coefficients. The selection is defined by the indexing function:
             h_DCT(j, k) = (((j - 1) * 8 + k - 1) mod 80)  for k = 1,...,12.
         Optionally, a Hamming window is applied to each set of 12 coefficients to weight them and
         reduce edge effects.
      4. Each (possibly windowed) DCT coefficient is encoded on the corresponding qubit via rotations:
             - An RZ rotation with angle (π/4) * (coefficient).
             - An RY rotation with angle (π/3) * (coefficient).
      5. A local entanglement (ring) layer is applied using controlled-Z (CZ) gates between adjacent qubits
         in a cyclic (ring) formation.
      6. A global entanglement layer is applied by using all-to-all controlled-phase (CP) gates with a fixed
         phase of π/8 between every pair of qubits.

    Hyperparameters (set in __init__):
      - freq_ry_scale: Scaling factor for RY rotations in the frequency branch (default π/3).
      - freq_rz_scale: Scaling factor for RZ rotations in the frequency branch (default π/4).
      - global_entangle_phase: The fixed phase for the global all-to-all entanglement (default π/8).
      - use_window: Whether to apply a Hamming window to each overlapping segment (default True).

    Note:
      - The input x must be an 80-dimensional NumPy array (shape (80,)).
      - Although the design does not inherently depend on the number of qubits,
        it is intended to run on a 10-qubit simulator.
    """

    def __init__(self, 
                 n_qubits: int, 
                 freq_ry_scale: float = np.pi/3, 
                 freq_rz_scale: float = np.pi/4, 
                 global_entangle_phase: float = np.pi/8,
                 use_window: bool = True) -> None:
        """Initialize the Windowed DCT Overlap Mixer Map feature map.

        Args:
            n_qubits (int): Number of qubits (designed for 10 qubits).
            freq_ry_scale (float, optional): Scaling factor for frequency branch RY rotations. Defaults to π/3.
            freq_rz_scale (float, optional): Scaling factor for frequency branch RZ rotations. Defaults to π/4.
            global_entangle_phase (float, optional): Phase for global entanglement CP gates. Defaults to π/8.
            use_window (bool, optional): Whether to apply a Hamming window to the DCT coefficients. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.freq_ry_scale: float = freq_ry_scale
        self.freq_rz_scale: float = freq_rz_scale
        self.global_entangle_phase: float = global_entangle_phase
        self.use_window: bool = use_window

        # Total number of features from PCA-reduced input
        self.total_features: int = 80
        # Number of DCT coefficients to encode per qubit
        self.overlap_features: int = 12
        # Offset for the cyclic overlapping window
        self.overlap_offset: int = 8

        # If using a window, precompute the Hamming window of length equal to the overlapping features
        if self.use_window:
            self.window: np.ndarray = np.hamming(self.overlap_features)
        else:
            self.window: np.ndarray = np.ones(self.overlap_features)

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Windowed DCT Overlap Mixer Map.
        
        The circuit performs the following steps:
          1. Applies a Hadamard gate on all qubits.
          2. Computes the fixed DCT of the input vector and normalizes the coefficients to [-1, 1].
          3. For each qubit j (1-based indexing), selects 12 DCT coefficients using the cyclic overlapping
             function: index = (((j-1) * 8 + k - 1) mod 80) for k = 1,...,12. Optionally applies a Hamming window
             to weight the coefficients. Each coefficient is then encoded by applying an RZ rotation with angle
             (π/4) * (weighted coefficient) followed by an RY rotation with angle (π/3) * (weighted coefficient).
          4. Applies a local entanglement layer using CZ gates between adjacent qubits in a ring formation.
          5. Applies a global entanglement layer using controlled-phase (CP) gates between every pair of qubits with
             a fixed phase of π/8.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")

        # Compute the fixed DCT of the input vector
        dct_coeffs = dct(x, norm='ortho')

        # Normalize DCT coefficients to the range [-1, 1]
        max_val = np.max(np.abs(dct_coeffs))
        if max_val != 0:
            norm_dct = dct_coeffs / max_val
        else:
            norm_dct = dct_coeffs

        # Step 1: Apply Hadamard gate to all qubits
        for qubit in range(self.n_qubits):
            qml.Hadamard(wires=[qubit])

        # Step 2: Frequency Encoding with overlapping cyclic window and optional Hamming window
        # For each qubit j (using 1-indexing for formula consistency)
        for j in range(1, self.n_qubits + 1):
            wire = j - 1
            # For each position k in the overlapping window (1-indexed)
            for k in range(1, self.overlap_features + 1):
                # Compute the cyclic overlapping index
                index = (((j - 1) * self.overlap_offset + k - 1) % self.total_features)
                coeff = norm_dct[index]
                # Optionally weight the coefficient with the Hamming window
                weight = self.window[k - 1]
                weighted_coeff = coeff * weight
                
                # Apply the rotations: RZ then RY as described
                qml.RZ(phi=self.freq_rz_scale * weighted_coeff, wires=[wire])
                qml.RY(phi=self.freq_ry_scale * weighted_coeff, wires=[wire])

        # Step 3: Local entanglement layer (ring of CZ gates)
        for qubit in range(self.n_qubits):
            qml.CZ(wires=[qubit, (qubit + 1) % self.n_qubits])

        # Step 4: Global entanglement layer (all-to-all controlled-phase gates with fixed phase π/8)
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_entangle_phase, wires=[i, j])
