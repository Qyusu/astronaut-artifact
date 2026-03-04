import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Overlapping Dual-Rotation Intermediate Entanglement Map.

    This feature map encodes an 80-dimensional PCA-reduced feature vector into a 10-qubit circuit in 8 layers.
    
    In layer 0, every qubit is rotated with an RY gate using the corresponding feature (scaled by π).
    For layers 1 to 7, a dual-rotation strategy is used: each qubit first receives an RY rotation encoding
    its current layer feature, then an RX rotation encoding an overlapping feature from the previous layer.
    The overlapping features are taken as the last 5 features of the previous group and are replicated
    to cover all 10 qubits (i.e., each overlapping feature is applied to two qubits).
    
    After the rotations in each layer, local cyclic entanglement is introduced via CZ gates between
    neighboring qubits in a ring. Additionally, after layers 2, 4, and 6, an intermediate global entanglement
    layer is inserted, where a set of representative qubits (by default [0, 3, 6, 9]) are cyclically coupled
    via controlled-phase gates.
    
    Note: Although this design is formulated independent of the number of qubits, it is intended to be
    executed on a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4, rep_wires: list = None) -> None:
        """Initialize the Overlapping Dual-Rotation Intermediate Entanglement Map.

        Args:
            n_qubits (int): Number of qubits (ideally 10 for this simulator).
            cp_phase (float, optional): The controlled-phase shift angle for global entanglement steps. Default is π/4.
            rep_wires (list, optional): List of representative wires for intermediate global entanglement. 
                                        Default is [0, 3, 6, 9].
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8  # 8 groups corresponding to the 80 features (each group has 10 features)
        
        # Representative wires for intermediate global entanglement (e.g., first qubit from selected groups)
        if rep_wires is None:
            self.rep_wires = [0, 3, 6, 9]
        else:
            self.rep_wires = rep_wires

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Overlapping Dual-Rotation Intermediate Entanglement Map.
        
        The input feature vector x (of shape (80,)) is split into 8 groups of 10 features each.
        
        - In layer 0:
            Each qubit is rotated by an RY gate with angle π * x[i] (i from 0 to 9).
        - For layers 1 to 7:
            Each qubit first undergoes an RY rotation using the current group feature, 
            then an RX rotation using an overlapping feature from the previous group.
            The overlapping features are taken from the last 5 features of the previous group and 
            are mapped to the 10 qubits by replicating each overlapping feature twice (i.e., via floor(i/2)).
        
        After the rotations for each layer, local cyclic entanglement is applied via CZ gates 
        between each qubit and its neighbor (with the last qubit entangled to the first).
        Additionally, after layers 2, 4, and 6, an intermediate global entanglement step is inserted
        that cyclically couples representative qubits using controlled-phase gates.
        
        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Loop over each of the 8 layers
        for layer in range(self.n_layers):
            if layer == 0:
                # Layer 0: apply an RY rotation on each qubit using the corresponding feature.
                for qubit in range(self.n_qubits):
                    angle = np.pi * x[layer * 10 + qubit]
                    qml.RY(phi=angle, wires=[qubit])
            else:
                # Layers 1 to 7: apply dual rotations.
                for qubit in range(self.n_qubits):
                    # Primary rotation: RY with current group's feature
                    angle_primary = np.pi * x[layer * 10 + qubit]
                    qml.RY(phi=angle_primary, wires=[qubit])
                    
                    # Secondary rotation: RX with overlapping feature from previous group
                    # Overlap is taken from the last 5 features of the previous group and mapped via floor(qubit/2).
                    overlap_index = (layer - 1) * 10 + 5 + (qubit // 2)
                    angle_overlap = np.pi * x[overlap_index]
                    qml.RX(phi=angle_overlap, wires=[qubit])
            
            # Apply local cyclic entanglement: entangle each qubit with its neighbor in a ring
            for qubit in range(self.n_qubits):
                next_qubit = (qubit + 1) % self.n_qubits
                qml.CZ(wires=[qubit, next_qubit])
            
            # Insert intermediate global entanglement after layers 2, 4, and 6
            if layer in [2, 4, 6]:
                for idx in range(len(self.rep_wires)):
                    current_wire = self.rep_wires[idx]
                    next_wire = self.rep_wires[(idx + 1) % len(self.rep_wires)]
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[current_wire, next_wire])
