import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap
from scipy.fft import dct


class IntegratedDualDomainEntanglementMap(BaseFeatureMap):
    """
    Integrated Dual-Domain Entanglement Map feature map.

    This quantum feature map uses a dual-domain encoding of an 80-dimensional PCA-reduced input. The circuit
    operates as follows:
      1. A Hadamard gate is applied to every qubit to prepare a balanced superposition.
      2. Spatial Branch Encoding:
         - A cyclic overlapping assignment is used to extract 16 raw features for each qubit.
           For qubit j (with j = 1, 2, ..., n_qubits), each raw feature is selected with the index:
             h_raw(j, k) = (((j-1) * 8 + k - 1) mod 80), for k = 1 to 16.
         - Each raw feature is encoded by sequentially applying an RY rotation with angle (π/2)*(raw feature)
           followed by an RZ rotation with angle (π/4)*(raw feature).
      3. Frequency Branch Encoding:
         - The input undergoes a fixed 80×80 Discrete Cosine Transform (DCT) yielding 80 coefficients.
         - These coefficients are normalized by dividing by their maximum absolute value (if non-zero).
         - They are divided into 10 disjoint groups of 8 coefficients. For qubit j (0-indexed), the coefficients
           from index 8*j to 8*j+7 are used.
         - Each coefficient is encoded by applying an RY rotation with angle (π/6)*(coefficient) followed by an
           RZ rotation with angle (π/8)*(coefficient).
      4. Local Entanglement:
         - A cyclic layer of controlled‑Z (CZ) gates is applied between neighboring qubits (with qubit n
           connected to qubit 1) to capture local interactions.
      5. Global Entanglement:
         - An all-to-all entanglement layer is applied by using controlled‑phase (CP) gates between every pair
           of qubits with a fixed phase of π/10 to capture global correlations.

    Hyperparameters (set in __init__):
      - spatial_ry_scale: Scaling factor for spatial branch RY rotations (default π/2).
      - spatial_rz_scale: Scaling factor for spatial branch RZ rotations (default π/4).
      - freq_ry_scale: Scaling factor for frequency branch RY rotations (default π/6).
      - freq_rz_scale: Scaling factor for frequency branch RZ rotations (default π/8).
      - global_entangle_phase: Phase for the all-to-all controlled-phase gates (default π/10).

    Note:
      - The input x must be an 80-dimensional NumPy array (shape (80,)).
      - This circuit is designed to be executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, 
                 spatial_ry_scale: float = np.pi/2,
                 spatial_rz_scale: float = np.pi/4,
                 freq_ry_scale: float = np.pi/6,
                 freq_rz_scale: float = np.pi/8,
                 global_entangle_phase: float = np.pi/10) -> None:
        """Initialize the Integrated Dual-Domain Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits; designed for 10 qubits.
            spatial_ry_scale (float, optional): Scaling factor for spatial branch RY rotations. Defaults to π/2.
            spatial_rz_scale (float, optional): Scaling factor for spatial branch RZ rotations. Defaults to π/4.
            freq_ry_scale (float, optional): Scaling factor for frequency branch RY rotations. Defaults to π/6.
            freq_rz_scale (float, optional): Scaling factor for frequency branch RZ rotations. Defaults to π/8.
            global_entangle_phase (float, optional): Phase for global entanglement CP gates. Defaults to π/10.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.spatial_ry_scale: float = spatial_ry_scale
        self.spatial_rz_scale: float = spatial_rz_scale
        self.freq_ry_scale: float = freq_ry_scale
        self.freq_rz_scale: float = freq_rz_scale
        self.global_entangle_phase: float = global_entangle_phase
        
        self.total_features: int = 80
        self.spatial_features_per_qubit: int = 16  # Number of raw features (cyclically assigned) per qubit
        self.freq_features_per_qubit: int = 8      # Number of DCT coefficients per qubit

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Integrated Dual-Domain Entanglement Map.
        
        The circuit performs the following steps:
          1. Applies a Hadamard gate to all qubits.
          2. Spatial Branch: For each qubit j (1-indexed) and for each k = 1 to 16, the raw feature is selected via
             h_raw(j, k) = (((j - 1) * 8 + k - 1) mod 80). An RY rotation with angle (π/2)*x_raw followed by an
             RZ rotation with angle (π/4)*x_raw is applied on the corresponding qubit.
          3. Frequency Branch: Computes the fixed DCT of x to obtain 80 coefficients, normalizes them, and partitions
             them into 10 disjoint groups (8 coefficients per qubit). For each coefficient, an RY rotation with angle
             (π/6)*dct_coeff and an RZ rotation with angle (π/8)*dct_coeff is applied on the corresponding qubit.
          4. Local Entanglement: Applies a CZ gate between neighboring qubits in a cyclic manner (last qubit connects
             to the first).
          5. Global Entanglement: Applies an all-to-all CP layer using controlled-phase gates with phase π/10 between
             every pair of qubits.
        
        Args:
            x (np.ndarray): Input data vector of shape (80,).
        """
        # Validate input dimension
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input vector must be of length {self.total_features}.")
        
        # Compute the fixed DCT of the input vector
        dct_coeffs = dct(x, norm='ortho')
        
        # Normalize the DCT coefficients to stabilize rotation angles
        max_dct = np.max(np.abs(dct_coeffs))
        if max_dct != 0:
            norm_dct = dct_coeffs / max_dct
        else:
            norm_dct = dct_coeffs
        
        # Step 1: Apply Hadamard gate to all qubits
        for j in range(self.n_qubits):
            qml.Hadamard(wires=[j])
        
        # Step 2: Spatial Branch Encoding using raw features from x
        # For each qubit j (1-indexed), and for each k from 1 to 16, select the raw feature via cyclic assignment:
        # index = (((j - 1) * 8 + k - 1) mod 80)
        for j in range(1, self.n_qubits + 1):
            for k in range(1, self.spatial_features_per_qubit + 1):
                index = (((j - 1) * 8 + k - 1) % self.total_features)
                raw_val = x[index]
                qml.RY(phi=self.spatial_ry_scale * raw_val, wires=[j - 1])
                qml.RZ(phi=self.spatial_rz_scale * raw_val, wires=[j - 1])
        
        # Step 3: Frequency Branch Encoding using DCT coefficients
        for j in range(self.n_qubits):
            start = j * self.freq_features_per_qubit
            end = start + self.freq_features_per_qubit
            for coeff in norm_dct[start:end]:
                qml.RY(phi=self.freq_ry_scale * coeff, wires=[j])
                qml.RZ(phi=self.freq_rz_scale * coeff, wires=[j])
        
        # Step 4: Local Entanglement - apply CZ gates between neighboring qubits cyclically
        for j in range(self.n_qubits):
            qml.CZ(wires=[j, (j + 1) % self.n_qubits])
        
        # Step 5: Global Entanglement - apply all-to-all Controlled-Phase (CP) gates with phase π/10
        for i in range(self.n_qubits):
            for j in range(i + 1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.global_entangle_phase, wires=[i, j])
