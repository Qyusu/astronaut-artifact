import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional


class DynamicOverlapReuploadingWithChordedRingEntanglement(BaseFeatureMap):
    """
    Dynamic Overlap Reuploading with Chorded Ring Entanglement

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit circuit.
    The input is partitioned into overlapping blocks based on offline correlation analysis,
    with the degree of overlap dynamically tuned for each block. Each block is assigned to a dedicated
    qubit and encoded via a fixed non-commuting rotation sequence. The rotation angles are calculated
    as 2π multiplied by an ensemble-averaged scaling factor (κ₍q₎) and the selected feature value.
    
    After the local encoding (denoted as U_B(x)), a shallow global reuploading layer U_R(x) is applied.
    For each qubit, a uniform RX–RY–RZ sequence is executed with an angle determined by the average of
    the block's features. Finally, a chorded ring entangler U_E is implemented by combining a standard
    ring (adjacent qubit CNOTs) with additional chord links (connecting each qubit to its second neighbor),
    thereby capturing both local and mid-range correlations while keeping the circuit shallow.
    
    The overall unitary is given by:
      U(x) = U_E * U_R(x) * U_B(x)
    and the kernel is computed as:
      K(x,x') = |⟨0| U_E U_R(x) U_B(x) |0⟩|²

    In this implementation:
      - U_B(x) = ⨂₍q=1₎^(10) ∏₍i=1₎^(8) R_{σ_q(i)}(2π · κ₍q₎ · x[ψ₍q₎(i)])
      - U_R(x) = ⨂₍q=1₎^(10) [ R_x(2π·avg₍q₎) R_y(2π·avg₍q₎) R_z(2π·avg₍q₎) ], where avg₍q₎ is the average of x over the indices ψ₍q₎
      - U_E is implemented as a chorded ring entangler: a ring entangler (CNOTs connecting each qubit to its neighbor) plus 
        additional chord links (connecting each qubit to the qubit two positions ahead modulo 10).
    """

    def __init__(self,
                 n_qubits: int = 10,
                 block_size: int = 8,
                 scaling: float = 1.0,
                 kappa: Optional[List[float]] = None,
                 rotation_orders: Optional[List[List[str]]] = None,
                 psi_mappings: Optional[List[List[int]]] = None) -> None:
        """Initialize the Dynamic Overlap Reuploading with Chorded Ring Entanglement feature map.
        
        Args:
            n_qubits (int, optional): Number of qubits in the circuit. Defaults to 10.
            block_size (int, optional): Number of features per block; with 10 qubits the input dimension is n_qubits * block_size (default 80).
            scaling (float, optional): Global scaling parameter used to compute rotation angles as 2π * scaling * x. Defaults to 1.0.
            kappa (Optional[List[float]], optional): Ensemble scaling factors for each qubit (κ₍q₎). Defaults to [1.0]*n_qubits.
            rotation_orders (Optional[List[List[str]]], optional): A list (length n_qubits) specifying the fixed rotation sequence for each qubit.
                Each inner list must have block_size elements. Defaults to ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] for every qubit.
            psi_mappings (Optional[List[List[int]]], optional): A list (length n_qubits) of mappings that select the feature indices (ψ₍q₎) from the 80-dimensional input for each qubit.
                Each inner list must have block_size elements. Defaults to the identity mapping (contiguous non-overlapping blocks).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits = n_qubits
        self.block_size = block_size
        self.total_features = n_qubits * block_size
        self.scaling = scaling
        self.effective_scaling = 2 * np.pi * scaling

        if kappa is None:
            self.kappa = [1.0] * n_qubits
        else:
            if len(kappa) != n_qubits:
                raise ValueError(f"kappa must have {n_qubits} elements.")
            self.kappa = kappa

        if rotation_orders is None:
            self.rotation_orders = [["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] for _ in range(n_qubits)]
        else:
            if len(rotation_orders) != n_qubits:
                raise ValueError(f"rotation_orders must have {n_qubits} elements.")
            for order in rotation_orders:
                if len(order) != block_size:
                    raise ValueError(f"Each rotation order must have {block_size} elements.")
            self.rotation_orders = rotation_orders

        if psi_mappings is None:
            self.psi_mappings = [list(range(q * block_size, (q + 1) * block_size)) for q in range(n_qubits)]
        else:
            if len(psi_mappings) != n_qubits:
                raise ValueError(f"psi_mappings must have {n_qubits} elements.")
            for mapping in psi_mappings:
                if len(mapping) != block_size:
                    raise ValueError(f"Each psi mapping must have {block_size} elements.")
            self.psi_mappings = psi_mappings

    def feature_map(self, x: np.ndarray) -> None:
        """Construct the quantum circuit for the Dynamic Overlap Reuploading with Chorded Ring Entanglement feature map.
        
        The circuit consists of three stages:
          1. Local Encoding (U_B): For each qubit q, apply a fixed non-commuting rotation sequence using features
             selected via psi_mappings[q]. The angle for the i-th rotation is computed as:
                angle = 2π * κ₍q₎ * x[psi_mappings[q][i]]
          2. Global Reuploading (U_R): For each qubit, compute the average value of the features used in U_B and apply
             a uniform RX–RY–RZ rotation sequence with angle = 2π * (average).
          3. Chorded Ring Entanglement (U_E): Apply a ring entangler connecting each qubit to its neighbor and
             additional chord links connecting each qubit to the qubit two positions ahead (mod n_qubits).
        
        Args:
            x (np.ndarray): A 1D numpy array of length {0} (typically 80) representing the normalized input features.
        """.format(self.total_features)
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Stage 1: Local Encoding (U_B)
        for q in range(self.n_qubits):
            mapping = self.psi_mappings[q]
            rot_order = self.rotation_orders[q]
            kappa_q = self.kappa[q]
            for i in range(self.block_size):
                angle = self.effective_scaling * kappa_q * x[mapping[i]]
                if rot_order[i] == "RX":
                    qml.RX(phi=angle, wires=[q])
                elif rot_order[i] == "RY":
                    qml.RY(phi=angle, wires=[q])
                elif rot_order[i] == "RZ":
                    qml.RZ(phi=angle, wires=[q])
                else:
                    raise ValueError(f"Unsupported rotation gate: {rot_order[i]}")

        # Stage 2: Global Reuploading (U_R)
        # Compute a reupload parameter for each qubit as the average of its block features
        for q in range(self.n_qubits):
            block_values = [x[i] for i in self.psi_mappings[q]]
            avg_val = np.mean(block_values)
            reupload_angle = 2 * np.pi * avg_val
            qml.RX(phi=reupload_angle, wires=[q])
            qml.RY(phi=reupload_angle, wires=[q])
            qml.RZ(phi=reupload_angle, wires=[q])

        # Stage 3: Chorded Ring Entangler (U_E)
        # Standard ring entangler: connect each qubit to its adjacent qubit (with wrapping)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # Additional chord links: connect each qubit to the qubit two positions ahead (with wrapping)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CNOT(wires=[q, target])
