import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class UniformExtendedCalibratedRZZMap(BaseFeatureMap):
    """
    Uniform Extended Calibrated RZZ Map feature map.

    This feature map partitions an 80-dimensional PCA-reduced input into 10 qubit-specific groups via refined covariance
    analysis, ensuring that features with strong statistical correlations are grouped together.

    For each qubit, an Rx rotation is applied with a rotation angle computed as:
      angle_rx = 2π · α · (κ · Σ_{j ∈ D^(1)} x_j + ε),
    where ε is a small constant for numerical stability, α is a global calibration factor for the Rx/Ry rotations,
    and κ is a controlled covariance-weighted factor given by:
      κ = 1 + λ · c
    with c being a precomputed normalized covariance weight (per qubit) and λ a fixed parameter.

    The circuit then applies three sequential RZZ entangling layers:
      - Nearest-neighbor layer:
          angle_n  = 2π · β · (Σ_{j ∈ D^(n)} x_j + ε)
          connects qubit i and (i+1) mod n_qubits.
      - Next-nearest-neighbor layer:
          angle_nn = 2π · β · (Σ_{j ∈ D^(nn)} x_j + ε)
          connects qubit i and (i+2) mod n_qubits.
      - Extended layer:
          angle_ext = 2π · γ · (Σ_{j ∈ D^(ext)} x_j + ε)
          connects qubit i and (i+3) mod n_qubits.

    Finally, a concluding Ry rotation is applied for each qubit with angle:
      angle_ry = 2π · α · (κ · Σ_{j ∈ D^(2)} x_j + ε).

    Default grouping for n_qubits = 10 (80 features total):
      - D^(1): [8*i]               -> 1 feature for Rx encoding
      - D^(2): [8*i + 1]           -> 1 feature for Ry encoding
      - D^(n): [8*i + 2, 8*i + 3]   -> 2 features for nearest-neighbor entanglement
      - D^(nn): [8*i + 4, 8*i + 5]  -> 2 features for next-nearest-neighbor entanglement
      - D^(ext): [8*i + 6, 8*i + 7] -> 2 features for extended entanglement

    Calibration parameters:
      - α, β, γ ∈ ℝ⁺: global calibration factors for the encoding and entangling layers.
      - λ ∈ ℝ⁺: scaling parameter for covariance weighting.
      - c: list of normalized covariance weights (one per qubit). If not provided, defaults to 1.0 for each qubit.
      - ε: small constant for numerical stability.
    """

    def __init__(self, n_qubits: int = 10,
                 epsilon: float = 1e-6,
                 d1: list = None,
                 d2: list = None,
                 d_n: list = None,
                 d_nn: list = None,
                 d_ext: list = None,
                 alpha: float = 1.0,
                 beta: float = 1.0,
                 gamma: float = 1.0,
                 lam: float = 1.0,
                 c: list = None) -> None:
        """
        Initialize the Uniform Extended Calibrated RZZ Map feature map.

        Args:
            n_qubits (int, optional): Number of qubits. Default is 10.
            epsilon (float, optional): Small constant for numerical stability. Default is 1e-6.

            d1 (list, optional): List of lists with feature indices for initial Rx rotation (Group D^(1)).
            d2 (list, optional): List of lists with feature indices for final Ry rotation (Group D^(2)).
            d_n (list, optional): List of lists with feature indices for nearest-neighbor entanglement (Group D^(n)).
            d_nn (list, optional): List of lists with feature indices for next-nearest-neighbor entanglement (Group D^(nn)).
            d_ext (list, optional): List of lists with feature indices for extended entanglement (Group D^(ext)).

            alpha (float, optional): Global calibration factor for Rx/Ry rotations. Default is 1.0.
            beta (float, optional): Global calibration factor for the first two entangling layers. Default is 1.0.
            gamma (float, optional): Global calibration factor for the extended entangling layer. Default is 1.0.
            lam (float, optional): Scaling parameter for covariance weighting. Default is 1.0.
            c (list, optional): List of normalized covariance weights (one per qubit). Default is 1.0 for each qubit.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.epsilon = epsilon
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.lam = lam
        
        # Default covariance weights: if not provided, use 1.0 for each qubit
        if c is None:
            self.c = [1.0 for _ in range(n_qubits)]
        else:
            self.c = c

        # Default grouping: partition 80 features into 10 blocks of 8 features per qubit
        if d1 is None:
            # Group D^(1): 1 feature for initial Rx (e.g., first feature in the block)
            self.d1 = [[8 * i] for i in range(n_qubits)]
        else:
            self.d1 = d1

        if d2 is None:
            # Group D^(2): 1 feature for final Ry (e.g., second feature in the block)
            self.d2 = [[8 * i + 1] for i in range(n_qubits)]
        else:
            self.d2 = d2

        if d_n is None:
            # Group D^(n): 2 features for nearest-neighbor entanglement
            self.d_n = [[8 * i + 2, 8 * i + 3] for i in range(n_qubits)]
        else:
            self.d_n = d_n

        if d_nn is None:
            # Group D^(nn): 2 features for next-nearest-neighbor entanglement
            self.d_nn = [[8 * i + 4, 8 * i + 5] for i in range(n_qubits)]
        else:
            self.d_nn = d_nn

        if d_ext is None:
            # Group D^(ext): 2 features for extended entanglement
            self.d_ext = [[8 * i + 6, 8 * i + 7] for i in range(n_qubits)]
        else:
            self.d_ext = d_ext

    def feature_map(self, x: np.ndarray) -> None:
        """
        Create the quantum circuit for the Uniform Extended Calibrated RZZ Map feature map.

        The input x is expected to be a 1D numpy array of length n_qubits * 8 (default 80 for 10 qubits).
        For each qubit i, the following operations are applied:

          1. Initial Rx rotation:
             angle_rx = 2π * α * (κᵢ · (Σ_{j ∈ D^(1)_i} x_j) + ε), with κᵢ = 1 + λ · cᵢ

          2. Three entangling layers with RZZ gates:
             - Nearest-neighbor:
                   angle_n = 2π * β * (Σ_{j ∈ D^(n)_i} x_j + ε)
                   applied between qubit i and (i+1) mod n_qubits.
             - Next-nearest-neighbor:
                   angle_nn = 2π * β * (Σ_{j ∈ D^(nn)_i} x_j + ε)
                   applied between qubit i and (i+2) mod n_qubits.
             - Extended entanglement:
                   angle_ext = 2π * γ * (Σ_{j ∈ D^(ext)_i} x_j + ε)
                   applied between qubit i and (i+3) mod n_qubits.

          3. Final Ry rotation:
             angle_ry = 2π * α * (κᵢ · (Σ_{j ∈ D^(2)_i} x_j) + ε)

        Args:
            x (np.ndarray): Input feature vector of shape (n_qubits * 8,).

        Raises:
            ValueError: If the input dimension does not match the expected size.
        """
        expected_dim = self.n_qubits * 8
        if x.shape[0] != expected_dim:
            raise ValueError(f"Expected input dimension {expected_dim}, but got {x.shape[0]}.")
            
        # Initial layer: Apply Rx rotations for each qubit
        for i in range(self.n_qubits):
            # Compute controlled covariance-weighted factor κᵢ
            kappa = 1 + self.lam * self.c[i]
            angle_rx = 2 * np.pi * self.alpha * (kappa * np.sum(x[self.d1[i]]) + self.epsilon)
            qml.RX(phi=angle_rx, wires=[i])
            
        # Entangling layers: Apply three sequential RZZ gates per qubit
        for i in range(self.n_qubits):
            # Nearest-neighbor RZZ: between qubit i and (i+1) mod n_qubits
            angle_n = 2 * np.pi * self.beta * (np.sum(x[self.d_n[i]]) + self.epsilon)
            neighbor = (i + 1) % self.n_qubits
            qml.IsingZZ(phi=angle_n, wires=[i, neighbor])
            
            # Next-nearest-neighbor RZZ: between qubit i and (i+2) mod n_qubits
            angle_nn = 2 * np.pi * self.beta * (np.sum(x[self.d_nn[i]]) + self.epsilon)
            neighbor_nn = (i + 2) % self.n_qubits
            qml.IsingZZ(phi=angle_nn, wires=[i, neighbor_nn])
            
            # Extended RZZ: between qubit i and (i+3) mod n_qubits
            angle_ext = 2 * np.pi * self.gamma * (np.sum(x[self.d_ext[i]]) + self.epsilon)
            neighbor_ext = (i + 3) % self.n_qubits
            qml.IsingZZ(phi=angle_ext, wires=[i, neighbor_ext])
            
        # Final layer: Apply Ry rotations for each qubit
        for i in range(self.n_qubits):
            kappa = 1 + self.lam * self.c[i]
            angle_ry = 2 * np.pi * self.alpha * (kappa * np.sum(x[self.d2[i]]) + self.epsilon)
            qml.RY(phi=angle_ry, wires=[i])
