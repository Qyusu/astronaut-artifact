from typing import cast

import warnings
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

# Suppress NumPy 2.0 deprecation warnings originating from external libs
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class SAGARALadderBondK2PalUT(BaseVQEAnsatz):
    """SAGA‑RA‑Ladder‑Bond‑K2‑Pal‑UT ansatz.

    A depth-scalable palindromic ladder-style entangler with rail nearest-neighbor,
    rung, diagonal bond, and second-neighbor (K2) couplings. Uses HF state
    preparation by default and is independent of the number of qubits.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        depth (int | None, optional): number of SAGA layers. If None, set adaptively
            from system size for strong defaults aimed at good accuracy.
        include_rail_nn (bool, optional): include nearest-neighbor couplings along each rail
        include_rungs (bool, optional): include rung couplings between rails
        include_bonds (bool, optional): include diagonal bond couplings across rails
        include_k2 (bool, optional): include second-neighbor couplings along rails
        palindrome (bool, optional): apply per-layer gates in a symmetric (palindromic) order
        init_hf (bool, optional): prepare Hartree–Fock (occupied) reference state
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int | None = None,
        include_rail_nn: bool = True,
        include_rungs: bool = True,
        include_bonds: bool = True,
        include_k2: bool = True,
        palindrome: bool = True,
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (must use allowed accessors only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_act_elec = self.hamiltonian.get_active_electrons()
        except Exception:
            n_act_elec = 0
        if n_act_elec is None or n_act_elec <= 0:
            n_act_elec = self.hamiltonian.get_electrons()
        self.n_occ = max(0, min(self.n_qubits, int(n_act_elec)))

        # Hyperparameters
        # Depth heuristic: scales gently with size, capped to avoid excessive depth
        if depth is None:
            # Aim for higher accuracy defaults while controlling depth with size
            self.depth = max(2, min(8, (self.n_qubits // 6) + 2))
        else:
            self.depth = max(1, int(depth))
        self.include_rail_nn = bool(include_rail_nn)
        self.include_rungs = bool(include_rungs)
        self.include_bonds = bool(include_bonds)
        self.include_k2 = bool(include_k2)
        self.palindrome = bool(palindrome)
        self.init_hf = bool(init_hf)

        # Precompute ladder partition and edge lists (ordering is deterministic)
        self.rail_A, self.rail_B = self._build_rails(self.n_qubits)
        self.edges_rail = []  # nearest-neighbor along rails
        self.edges_rungs = []  # vertical rungs
        self.edges_bonds = []  # diagonals between rails
        self.edges_k2 = []  # second neighbors along rails
        self._build_edges()

        # Parameter count per layer: pre-RZ (n) + entanglers (sum edges) [+ mirrored if palindromic] + post-RY (n)
        edges_total = 0
        if self.include_rail_nn:
            edges_total += len(self.edges_rail)
        if self.include_rungs:
            edges_total += len(self.edges_rungs)
        if self.include_bonds:
            edges_total += len(self.edges_bonds)
        if self.include_k2:
            edges_total += len(self.edges_k2)
        # When palindromic, entanglers are applied twice; account for that in parameter count
        edges_effective = edges_total * (2 if self.palindrome else 1)
        self.params_per_layer = 2 * self.n_qubits + edges_effective

        # Total trainable parameter count
        self.n_params = self.depth * self.params_per_layer

    def _build_rails(self, n: int) -> tuple[list[int], list[int]]:
        # Split wires into two rails A and B for ladder; A gets the smaller half when odd
        len_A = n // 2
        len_B = n - len_A
        rail_A = list(range(0, len_A))
        rail_B = list(range(len_A, len_A + len_B))
        return rail_A, rail_B

    def _pairs_consecutive(self, rail: list[int]) -> list[tuple[int, int]]:
        return [(rail[i], rail[i + 1]) for i in range(len(rail) - 1)]

    def _pairs_second_neighbor(self, rail: list[int]) -> list[tuple[int, int]]:
        return [(rail[i], rail[i + 2]) for i in range(len(rail) - 2)]

    def _build_edges(self) -> None:
        # Rail nearest neighbors
        rail_nn_A = self._pairs_consecutive(self.rail_A)
        rail_nn_B = self._pairs_consecutive(self.rail_B)
        # Merge with consistent ordering
        self.edges_rail = rail_nn_A + rail_nn_B

        # Rungs (vertical A[i] -- B[i]) up to the shorter rail length
        rung_len = min(len(self.rail_A), len(self.rail_B))
        self.edges_rungs = [(self.rail_A[i], self.rail_B[i]) for i in range(rung_len)]

        # Diagonal bonds (A[i] -- B[i+1] and A[i+1] -- B[i]) where valid
        bonds: list[tuple[int, int]] = []
        for i in range(rung_len - 1):
            bonds.append((self.rail_A[i], self.rail_B[i + 1]))
            bonds.append((self.rail_A[i + 1], self.rail_B[i]))
        self.edges_bonds = bonds

        # Second neighbors along rails (K2)
        k2_A = self._pairs_second_neighbor(self.rail_A)
        k2_B = self._pairs_second_neighbor(self.rail_B)
        self.edges_k2 = k2_A + k2_B

    def _apply_entanglers(self, params: qml.numpy.ndarray, start_idx: int) -> int:
        idx = start_idx
        # Use IsingZZ as chemistry-friendly two-qubit entangler
        if self.include_rail_nn:
            for (i, j) in self.edges_rail:
                qml.IsingZZ(phi=params[idx], wires=[i, j])
                idx += 1
        if self.include_rungs:
            for (i, j) in self.edges_rungs:
                qml.IsingZZ(phi=params[idx], wires=[i, j])
                idx += 1
        if self.include_bonds:
            for (i, j) in self.edges_bonds:
                qml.IsingZZ(phi=params[idx], wires=[i, j])
                idx += 1
        if self.include_k2:
            for (i, j) in self.edges_k2:
                qml.IsingZZ(phi=params[idx], wires=[i, j])
                idx += 1
        return idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA ladder-bond K2 palindromic ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Do not reassign or modify this tensor; access by index only.
        """
        idx = 0

        # Initialize Hartree–Fock reference (occupied spin-orbitals -> |1>)
        if self.init_hf:
            for w in range(self.n_occ):
                qml.PauliX(wires=w)

        # Layered structure with optional palindromic ordering
        for _layer in range(self.depth):
            # Pre-rotations (RZ) per qubit
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

            if not self.palindrome:
                # Single forward sweep of entanglers
                idx = self._apply_entanglers(params=params, start_idx=idx)
            else:
                # Palindromic ordering: split entanglers into groups and mirror the order
                # Groups: rail_nn -> rungs -> bonds -> k2
                group_edges = []
                if self.include_rail_nn:
                    group_edges.append(("rail", self.edges_rail))
                if self.include_rungs:
                    group_edges.append(("rungs", self.edges_rungs))
                if self.include_bonds:
                    group_edges.append(("bonds", self.edges_bonds))
                if self.include_k2:
                    group_edges.append(("k2", self.edges_k2))

                # Forward half
                for _, edges in group_edges:
                    for (i, j) in edges:
                        qml.IsingZZ(phi=params[idx], wires=[i, j])
                        idx += 1
                # Reverse half (mirror the order of groups for better local cancellation of basis changes in compilers)
                for _, edges in reversed(group_edges):
                    for (i, j) in edges:
                        qml.IsingZZ(phi=params[idx], wires=[i, j])
                        idx += 1

            # Post-rotations (RY) per qubit
            for w in range(self.n_qubits):
                qml.RY(phi=params[idx], wires=w)
                idx += 1
