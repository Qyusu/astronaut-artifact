import numpy as np
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class SeedFeatureMap(BaseFeatureMap):
    """
    Staggered Intermediate Entanglement Feature Map with Single Rotations.

    This feature map divides the 80 normalized PCA features into 8 groups of 10 features each, 
    corresponding to 8 layers in a 10-qubit circuit. In layer l (l = 0, 1, …, 7):
      - If l is even, each qubit undergoes an RY rotation with angle π * x[10*l + i].
      - If l is odd, each qubit undergoes an RX rotation with angle π * x[10*l + i].
    Following the rotation in each layer, a cyclic entanglement operation is applied using CZ gates 
    that entangle neighboring qubits in a circular fashion (ensuring qubit 10 is entangled with qubit 1).
    Additionally, intermediate global entanglement operations are inserted after layers 2 and 5, 
    where selected representative qubits (here chosen as wires [0, 3, 6, 9]) are coupled cyclically via 
    controlled-phase gates. Finally, a comprehensive global entanglement stage (using the same set of 
    representative qubits) is applied after all layers to merge all local embeddings into a cohesive quantum state.

    Note: Although the design does not strictly depend on the number of qubits, this implementation is 
    intended for a 10-qubit simulator.
    """

    def __init__(self, n_qubits: int, cp_phase: float = np.pi/4) -> None:
        """Initialize the Staggered Intermediate Entanglement Feature Map with Single Rotations.

        Args:
            n_qubits (int): Number of qubits (for this design, use 10).
            cp_phase (float, optional): The controlled-phase angle used in global entanglement operations. 
                                          Default is π/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.cp_phase: float = cp_phase
        self.n_layers: int = 8  # 8 layers corresponding to 80 features split into groups of 10

        # Define representative qubits for intermediate and final global entanglement
        # Here, we choose qubits spaced across the register, e.g., wires 0, 3, 6, and 9
        self.rep_wires = [0, 3, 6, 9]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit for the Staggered Intermediate Entanglement Feature Map with Single Rotations.

        The input 80-dimensional feature vector is split into 8 layers, each applying a rotation on all qubits.
        For even-numbered layers (l even), an RY rotation is applied to each qubit with angle π * x[10*l + i].
        For odd-numbered layers (l odd), an RX rotation is applied similarly.
        After each layer, a cyclic entanglement is introduced via CZ gates between neighboring qubits in a ring.
        Furthermore, intermediate global entanglement operations, realized as cyclic controlled-phase gates on a
        set of representative qubits, are inserted after layers 2 and 5. A final global entanglement stage is
        then applied using the same set of representative qubits.

        Args:
            x (np.ndarray): Input feature vector of shape (80,).
        """
        
        # Iterate over the 8 layers
        for layer in range(self.n_layers):
            # Extract the 10 features for the current layer
            layer_start: int = layer * 10
            layer_features: np.ndarray = x[layer_start: layer_start + 10]
            
            # Apply rotations on all qubits based on the layer index
            for qubit in range(self.n_qubits):
                angle: float = np.pi * layer_features[qubit]
                if layer % 2 == 0:
                    # Even layer: apply RY rotation
                    qml.RY(phi=angle, wires=[qubit])
                else:
                    # Odd layer: apply RX rotation
                    qml.RX(phi=angle, wires=[qubit])
            
            # Apply cyclic entanglement: entangle each qubit with its neighbor in a ring
            for qubit in range(self.n_qubits):
                next_qubit: int = (qubit + 1) % self.n_qubits  # ensures qubit n-1 entangles with qubit 0
                qml.CZ(wires=[qubit, next_qubit])
            
            # Insert intermediate global entanglement operations after layers 2 and 5
            if layer in [2, 5]:
                # Cyclically couple the representative qubits using controlled-phase gates
                for idx in range(len(self.rep_wires)):
                    current_wire: int = self.rep_wires[idx]
                    next_wire: int = self.rep_wires[(idx + 1) % len(self.rep_wires)]
                    qml.ControlledPhaseShift(phi=self.cp_phase, wires=[current_wire, next_wire])
        
        # Apply final global entanglement using the representative qubits
        for idx in range(len(self.rep_wires)):
            current_wire: int = self.rep_wires[idx]
            next_wire: int = self.rep_wires[(idx + 1) % len(self.rep_wires)]
            qml.ControlledPhaseShift(phi=self.cp_phase, wires=[current_wire, next_wire])
