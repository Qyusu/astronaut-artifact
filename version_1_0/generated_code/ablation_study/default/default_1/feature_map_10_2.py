import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# Additional imports
from typing import List, Optional


class DynamicOverlapReuploadingWithChordedRingEntanglement(BaseFeatureMap):
    """
    Dynamic Overlap Reuploading with Chorded Ring Entanglement feature map class.

    This feature map encodes an 80-dimensional PCA-reduced input into a 10-qubit circuit using a multi-stage process:

      1. Local Encoding (U_B):
         The input is partitioned into overlapping blocks based on offline correlation analysis. Each block is assigned
         to a qubit using an adaptive mapping ψ₍q₎. On each qubit q, a fixed non-commuting rotation sequence is applied.
         For each rotation in the block, the angle is computed as:
            angle = 2π · κ₍q₎ · x[ψ₍q₎(i)]
         where κ₍q₎ is an ensemble-calibrated scaling factor for qubit q and the rotation order ρ₍q₎(i) is fixed (e.g.,
         ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"]).

      2. Secondary Reuploading (U_R):
         To further refine the encoded information and mitigate randomness, a shallow reuploading layer is applied. For each
         qubit q, a reuploading parameter is computed (here, as the average of the block features defined by ψ₍q₎) and then
         a uniform rotation sequence [R_y, R_z, R_x] is applied with angle = 2π times that average.

      3. Hybrid Ladder-Butterfly Entanglement (U_E):
         Finally, the entanglement stage employs a chorded ring (hybrid ladder-butterfly) structure. This is implemented by
         first applying a standard ladder entangler (CNOT gates connecting adjacent qubits) and then adding additional
         chord links connecting each qubit to the qubit two positions ahead (with wrap-around).

    The overall unitary is given by:
      U(x) = U_E · U_R(x) · U_B(x)
    and the quantum kernel is computed as
      K(x,x') = |⟨0| U_E U_R(x) U_B(x) |0⟩|²

    All parameters (scaling factors, rotation orders, and feature mappings) are non-trainable and are set via offline
    calibration. By default, if no custom mappings are provided, contiguous non-overlapping blocks are assumed for U_B,
    and the reuploading parameter for each qubit is computed as the average of its block's features.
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
            block_size (int, optional): Number of features per block (with 10 qubits, total features = n_qubits * block_size).
                                        Defaults to 8 (i.e., 80-dimensional input).
            scaling (float, optional): Global scaling parameter λ used to compute rotation angles as 2π · λ · x.
                                       Defaults to 1.0.
            kappa (Optional[List[float]], optional): Ensemble scaling factors for each qubit κ₍q₎. Must be a list of length n_qubits.
                                                     Defaults to [1.0, ..., 1.0].
            rotation_orders (Optional[List[List[str]]], optional): A list of length n_qubits specifying the fixed rotation sequence for
                                        each qubit. Each inner list must have block_size elements. Defaults to
                                        ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"] for every qubit.
            psi_mappings (Optional[List[List[int]]], optional): A list of length n_qubits specifying the mapping ψ₍q₎ for selecting
                                        feature indices from the input for each qubit. Each list must have block_size
                                        elements. Defaults to contiguous, non-overlapping blocks.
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
            default_order = ["RX", "RY", "RZ", "RX", "RY", "RZ", "RX", "RY"]
            self.rotation_orders = [default_order for _ in range(n_qubits)]
        else:
            if len(rotation_orders) != n_qubits:
                raise ValueError(f"rotation_orders must have {n_qubits} elements.")
            for order in rotation_orders:
                if len(order) != block_size:
                    raise ValueError(f"Each rotation order must have {block_size} elements.")
            self.rotation_orders = rotation_orders

        if psi_mappings is None:
            # Default: contiguous, non-overlapping blocks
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
        
        The circuit is divided into three stages:
          1. Local Encoding (U_B):
             For each qubit q, apply a fixed non-commuting rotation sequence using input features selected
             via psi_mappings[q]. The angle for the i-th rotation is computed as:
                angle = 2π · κ₍q₎ · x[ ψ₍q₎(i) ]
          2. Secondary Reuploading (U_R):
             For each qubit q, compute a reuploading parameter as the average of the features selected by
             psi_mappings[q] and apply the uniform rotation sequence R_y → R_z → R_x with angle = 2π times this average.
          3. Chorded Ring Entanglement (U_E):
             First, apply a ring entangler by connecting adjacent qubits with CNOT gates (with wrap-around),
             then add additional chord links connecting each qubit to the qubit two positions ahead (mod n_qubits).
        
        Args:
            x (np.ndarray): A 1D numpy array of length {0} representing the normalized input features.
        """.format(self.total_features)
        if x.shape[0] != self.total_features:
            raise ValueError(f"Input data must have {self.total_features} features, but got {x.shape[0]}.")

        # Stage 1: Local Encoding U_B(x)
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

        # Stage 2: Secondary Reuploading U_R
        for q in range(self.n_qubits):
            # Compute the reuploading parameter as the average of the features in the block
            block_vals = [x[idx] for idx in self.psi_mappings[q]]
            avg_val = np.mean(block_vals)
            reupload_angle = 2 * np.pi * avg_val
            qml.RY(phi=reupload_angle, wires=[q])
            qml.RZ(phi=reupload_angle, wires=[q])
            qml.RX(phi=reupload_angle, wires=[q])

        # Stage 3: Chorded Ring Entanglement U_E
        # Apply standard ring entanglement: connect each qubit to its immediate neighbor (with wrap-around)
        for q in range(self.n_qubits):
            target = (q + 1) % self.n_qubits
            qml.CNOT(wires=[q, target])
        # Apply additional chord links: connect each qubit to the qubit two positions ahead (with wrap-around)
        for q in range(self.n_qubits):
            target = (q + 2) % self.n_qubits
            qml.CNOT(wires=[q, target])
