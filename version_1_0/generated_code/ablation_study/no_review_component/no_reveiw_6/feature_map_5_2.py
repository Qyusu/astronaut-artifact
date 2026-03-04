import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Hybrid Re-uploading Multi-Entanglement Map feature map.

    This feature map processes an 80-dimensional PCA-reduced input by dividing it into 8 blocks, each applied
    sequentially on a 10-qubit register. For each block l, the circuit applies the following stages:

      S1       : A tensor product of RZ and RY rotations, encoding the data as RZ(π * x) and RY(π * x).
      U_hybrid : A hybrid entanglement layer composed of:
                   - A circular CNOT chain, connecting each qubit to its immediate neighbor (with wrap-around), and
                   - A star-pattern CPHASE layer where qubit 0 (the first qubit) is entangled with every other qubit.
      S2       : A re-uploading encoding stage using RX and RZ rotations (RX(π * x) followed by RZ(π * x)).
      U_global : A global entanglement layer implemented as an all-to-all network of CPHASE gates.

    The overall map per block is given by:

      Φ(x) = U_global · S2 · U_hybrid · S1

    where
      S1 = ⨂₍ⱼ₌₁₎^(10) [ RZ(π·x₍₁₀(l-1)+j₎) · RY(π·x₍₁₀(l-1)+j₎) ]
      U_hybrid = [ ∏₍ⱼ₌₁₎^(10) CNOT₍j, (j mod 10)+1₎ ] · [ ∏₍ⱼ₌₂₎^(10) CPHASE₍1,j₎ ]
      S2 = ⨂₍ⱼ₌₁₎^(10) [ RX(π·x₍₁₀(l-1)+j₎) · RZ(π·x₍₁₀(l-1)+j₎) ]
      U_global = ∏₍1 ≤ j < k ≤ 10₎ CPHASE₍j,k₎

    Args:
        n_qubits (int): Number of qubits per block (should be set to 10 for an 80-dimensional input split into 8 blocks).
        scaling (float): Scaling factor for the rotation angles (default is 1.0, so that angles are π*x).
        cphase_angle (float): Fixed phase angle for all CPHASE operations (default is π/2).
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0, cphase_angle: float = np.pi/2) -> None:
        """Initialize the Hybrid Re-uploading Multi-Entanglement Map feature map.

        Args:
            n_qubits (int): Number of qubits per block.
            scaling (float): Scaling factor for the rotation angles.
            cphase_angle (float): Phase angle for CPHASE operations.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling
        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the Hybrid Re-uploading Multi-Entanglement Map circuit.
        
        The 80-dimensional input vector is partitioned into blocks of size 'n_qubits'. For each block, the following
        operations are applied sequentially on the same set of qubits:
          1. S1: Data encoding using RZ and RY rotations with angles π * scaling * x_i.
          2. U_hybrid: Hybrid entanglement layer consisting of a circular CNOT chain and a star-pattern CPHASE entanglement
             where qubit 0 connects to qubits 1 through n_qubits-1.
          3. S2: Second data encoding (re-uploading) using RX and RZ rotations with angles π * scaling * x_i.
          4. U_global: Global entanglement via an all-to-all network of CPHASE gates.
        
        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to the range [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract block features
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]

            # --- Stage S1: First Data Encoding using RZ and RY rotations ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])
            
            # --- U_hybrid: Hybrid Entanglement Layer ---
            # Circular CNOT chain: Connect each qubit to its immediate neighbor in a cyclic fashion
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.CNOT(wires=[j, target])
            
            # Star-pattern CPHASE entanglement: Qubit 0 connects to all other qubits (1 to n_qubits-1)
            for j in range(1, self.n_qubits):
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[0, j])
            
            # --- Stage S2: Second Data Encoding (Re-uploading) using RX and RZ rotations ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RX(phi=angle, wires=[j])
                qml.RZ(phi=angle, wires=[j])
            
            # --- U_global: Global Entanglement Layer with all-to-all CPHASE gates ---
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[j, k])
