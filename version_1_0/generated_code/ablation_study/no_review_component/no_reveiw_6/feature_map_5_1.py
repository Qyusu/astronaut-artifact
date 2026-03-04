import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """Optimized Dual-Permutation Cascaded Fourier Map V3 quantum feature map.

    This feature map processes an 80-dimensional PCA-reduced input by dividing it into 8 blocks,
    each mapped onto a 10-qubit register. For each block l, the circuit applies:
      S1       : A tensor product of RZ and RX rotations, encoding each feature as RZ(π * scaling * x_i) and RX(π * scaling * x_i).
      P_A      : A fixed permutation operator (P_A) that reorders the qubits to induce diverse inter-qubit correlations.
      U_hybrid : A hybrid entanglement layer combining:
                   U_circ: Circular ControlledPhaseShift entanglement linking each qubit with its neighbor (with cyclic wrap-around), and
                   U_star: Selective star entanglement where qubit 1 connects to qubits 3 and 7.
      S2       : A second encoding stage using RZ and RY rotations (RZ(π * scaling * x_i) and RY(π * scaling * x_i)) to re-upload the data.
      P_B      : A second fixed permutation operator (P_B) applied via SWAP gates.
      U_global : A global entanglement layer implemented as an all-to-all network of CNOT gates connecting every qubit pair.

    The overall unitary for each block is given by:
         Φ(x) = U_global · P_B · S2 · U_hybrid · P_A · S1

    Args:
        n_qubits (int): Number of qubits per block (recommended 10 for an 80-dimensional input divided into 8 blocks).
        scaling (float): Scaling factor for the rotation angles (default is 1.0).
        permutation_PA (list): Permutation for P_A. If None and n_qubits == 10, a default optimized permutation is used.
        permutation_PB (list): Permutation for P_B. If None and n_qubits == 10, a default permutation is used.
        cphase_angle (float): Fixed phase angle for ControlledPhaseShift operations (default is π/2).
    """

    def __init__(self, n_qubits: int, scaling: float = 1.0, permutation_PA: list = None, permutation_PB: list = None, cphase_angle: float = np.pi/2) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.scaling: float = scaling

        if permutation_PA is None:
            if self.n_qubits == 10:
                # Default permutation for P_A optimized for hardware connectivity
                self.permutation_PA = [2, 5, 8, 1, 4, 7, 0, 3, 6, 9]
            else:
                self.permutation_PA = list(range(n_qubits))
        else:
            self.permutation_PA = permutation_PA

        if permutation_PB is None:
            if self.n_qubits == 10:
                # Default permutation for P_B (can be distinct from P_A)
                self.permutation_PB = [9, 6, 3, 0, 7, 4, 1, 8, 5, 2]
            else:
                self.permutation_PB = list(range(n_qubits))
        else:
            self.permutation_PB = permutation_PB

        self.cphase_angle: float = cphase_angle

    def feature_map(self, x: np.ndarray) -> None:
        """Create the circuit for the Optimized Dual-Permutation Cascaded Fourier Map V3 feature map.

        The input vector (of shape (80,)) is partitioned into blocks of size n_qubits. For each block, the following stages are applied sequentially:

          1. S1: First data encoding using RZ and RX rotations with angles π * scaling * x_i.
          2. P_A: Apply a fixed permutation (P_A) via SWAP gates to reorder the qubits.
          3. U_hybrid:
                - U_circ: Circular ControlledPhaseShift entanglement connecting each qubit to its neighbor in a cyclic manner.
                - U_star: Selective ControlledPhaseShift entanglement from qubit 1 to qubits 3 and 7.
          4. S2: Second data encoding via RZ and RY rotations with angles π * scaling * x_i.
          5. P_B: Apply a second fixed permutation (P_B) via SWAP gates.
          6. U_global: Global entanglement implemented as an all-to-all network of CNOT gates linking every pair of qubits.

        Args:
            x (np.ndarray): Input data of shape (80,), with each element normalized to the range [0, 1].
        """
        if x.shape[0] % self.n_qubits != 0:
            raise ValueError("Input dimension must be a multiple of n_qubits.")

        n_blocks: int = x.shape[0] // self.n_qubits

        for block in range(n_blocks):
            # Extract features for the current block
            block_features: np.ndarray = x[block * self.n_qubits:(block + 1) * self.n_qubits]

            # --- Stage S1: First Data Encoding (RZ and RX rotations) ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RX(phi=angle, wires=[j])

            # --- P_A: First Permutation ---
            self.apply_permutation(perm=self.permutation_PA, block_offset=0)

            # --- U_hybrid: Hybrid Entanglement Layer ---
            # U_circ: Circular ControlledPhaseShift entanglement
            for j in range(self.n_qubits):
                target: int = (j + 1) % self.n_qubits
                qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[j, target])
            # U_star: Selective star entanglement from qubit 1 to qubits 3 and 7
            qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[1, 3])
            qml.ControlledPhaseShift(phi=self.cphase_angle, wires=[1, 7])

            # --- Stage S2: Second Data Encoding (RZ and RY rotations) ---
            for j in range(self.n_qubits):
                angle: float = np.pi * self.scaling * float(block_features[j])
                qml.RZ(phi=angle, wires=[j])
                qml.RY(phi=angle, wires=[j])

            # --- P_B: Second Permutation ---
            self.apply_permutation(perm=self.permutation_PB, block_offset=0)

            # --- U_global: Global Entanglement Layer (all-to-all CNOT network) ---
            for j in range(self.n_qubits):
                for k in range(j + 1, self.n_qubits):
                    qml.CNOT(wires=[j, k])

    def apply_permutation(self, perm: list, block_offset: int) -> None:
        """Apply a fixed permutation to the qubits using SWAP gates via cycle decomposition.

        The permutation reorders the qubit indices according to the provided mapping. It is implemented by decomposing the
        permutation into cycles and applying SWAP operations along each cycle.

        Args:
            perm (list): A list of length n_qubits specifying the target permutation of qubit indices.
            block_offset (int): Offset for the qubit indices (useful if qubits are part of a larger register).
        """
        n: int = self.n_qubits
        visited = [False] * n
        for i in range(n):
            if not visited[i]:
                cycle = []
                j = i
                while not visited[j]:
                    visited[j] = True
                    cycle.append(j)
                    j = perm[j]
                if len(cycle) > 1:
                    # Apply SWAP operations to realize the permutation along the cycle
                    for idx in range(1, len(cycle)):
                        qml.SWAP(wires=[block_offset + cycle[0], block_offset + cycle[idx]])
