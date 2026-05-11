from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGARAGGLadderBondHeisK2PalUTV2(BaseVQEAnsatz):
    """SAGA‑RA‑GG‑Ladder‑Bond‑Heis‑K2‑Pal‑UT (v2)

    Compiled Heisenberg SAGA layer with ladder rails, rungs, diagonal bonds, and
    second-neighbor (K2) couplers. Uses palindromic untied parameters and HF initialization.
    Defaults are chosen for strong accuracy while keeping resource growth linear in qubits.

    Args:
        device: execution device wrapper
        hamiltonian: molecular Hamiltonian
        depth: number of layers; if None, set adaptively: max(2, min(10, n_qubits//6 + 3))
        include_rail_nn: include nearest-neighbor couplings along rails
        include_rungs: include rung couplings between rails
        include_bonds: include diagonal bond couplings across rails
        include_k2: include second-neighbor couplings along rails
        include_mixers: include even/odd rail matchings with shared angles
        palindrome: enable palindromic structure with untied parameters for the backward pass
        init_hf: prepare Hartree–Fock reference by flipping first n_occ wires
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
        include_mixers: bool = True,
        palindrome: bool = True,
        init_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed accessors)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_act_elec = self.hamiltonian.get_active_electrons()
        except Exception:
            n_act_elec = 0
        if not isinstance(n_act_elec, int) or n_act_elec <= 0:
            n_act_elec = self.hamiltonian.get_electrons()
        self.n_occ = max(0, min(self.n_qubits, int(n_act_elec)))

        # Hyperparameters
        if depth is None:
            self.depth = max(2, min(10, (self.n_qubits // 6) + 3))
        else:
            self.depth = max(1, int(depth))
        self.include_rail_nn = bool(include_rail_nn)
        self.include_rungs = bool(include_rungs)
        self.include_bonds = bool(include_bonds)
        self.include_k2 = bool(include_k2)
        self.include_mixers = bool(include_mixers)
        self.palindrome = bool(palindrome)
        self.init_hf = bool(init_hf)

        # Ladder partition and edge lists
        self.rail_A, self.rail_B = self._build_rails(self.n_qubits)
        self.edges_rail: List[Tuple[int, int]] = []
        self.edges_rungs: List[Tuple[int, int]] = []
        self.edges_bonds: List[Tuple[int, int]] = []
        self.edges_k2: List[Tuple[int, int]] = []
        self.match_even: List[Tuple[int, int]] = []
        self.match_odd: List[Tuple[int, int]] = []
        self._build_edges()

        # Count per-layer parameters
        edges_total = 0
        if self.include_rail_nn:
            edges_total += len(self.edges_rail)
        if self.include_rungs:
            edges_total += len(self.edges_rungs)
        if self.include_bonds:
            edges_total += len(self.edges_bonds)
        if self.include_k2:
            edges_total += len(self.edges_k2)

        # Per-layer params: pre RZ (n) + occ/vir (2) + forward edges (E)
        # + gamma_pi (1) + mixers (2 if enabled) + backward edges (E if palindrome)
        # + post RY (n)
        mixer_params = 2 if self.include_mixers else 0
        self.params_per_layer = (
            self.n_qubits  # pre RZ
            + 2  # occ/vir scalars
            + edges_total  # forward per-edge Heisenberg angles
            + 1  # gamma_pi on rungs
            + mixer_params  # beta_even, beta_odd
            + (edges_total if self.palindrome else 0)  # backward per-edge angles (untied)
            + self.n_qubits  # post RY
        )

        self.n_params = self.depth * self.params_per_layer

    # ----------------------- helpers -----------------------
    def _build_rails(self, n: int) -> tuple[list[int], list[int]]:
        len_A = n // 2
        len_B = n - len_A
        rail_A = list(range(0, len_A))
        rail_B = list(range(len_A, len_A + len_B))
        return rail_A, rail_B

    def _pairs_consecutive(self, rail: list[int]) -> list[tuple[int, int]]:
        return [(rail[i], rail[i + 1]) for i in range(len(rail) - 1)]

    def _pairs_second_neighbor(self, rail: list[int]) -> list[tuple[int, int]]:
        return [(rail[i], rail[i + 2]) for i in range(len(rail) - 2)]

    def _rail_matching(self, rail: list[int], parity: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        start = parity
        for i in range(start, len(rail) - 1, 2):
            pairs.append((rail[i], rail[i + 1]))
        return pairs

    def _build_edges(self) -> None:
        # Rail nearest neighbors
        rail_nn_A = self._pairs_consecutive(self.rail_A)
        rail_nn_B = self._pairs_consecutive(self.rail_B)
        self.edges_rail = rail_nn_A + rail_nn_B

        # Rungs up to min length
        rung_len = min(len(self.rail_A), len(self.rail_B))
        self.edges_rungs = [(self.rail_A[i], self.rail_B[i]) for i in range(rung_len)]

        # Diagonal bonds
        bonds: list[tuple[int, int]] = []
        for i in range(rung_len - 1):
            bonds.append((self.rail_A[i], self.rail_B[i + 1]))
            bonds.append((self.rail_A[i + 1], self.rail_B[i]))
        self.edges_bonds = bonds

        # Second neighbors along rails
        k2_A = self._pairs_second_neighbor(self.rail_A)
        k2_B = self._pairs_second_neighbor(self.rail_B)
        self.edges_k2 = k2_A + k2_B

        # Even/Odd matchings per rail
        self.match_even = self._rail_matching(self.rail_A, 0) + self._rail_matching(self.rail_B, 0)
        self.match_odd = self._rail_matching(self.rail_A, 1) + self._rail_matching(self.rail_B, 1)

    def _heisenberg_exch(self, theta: float, i: int, j: int) -> None:
        # Implements exp(-i theta S_i·S_j) = exp(-i theta/4 (XX+YY+ZZ))
        half = theta / 2.0  # because PauliRot applies exp(-i theta/2 P)
        qml.PauliRot(theta=half, pauli_word="XX", wires=[i, j])
        qml.PauliRot(theta=half, pauli_word="YY", wires=[i, j])
        qml.PauliRot(theta=half, pauli_word="ZZ", wires=[i, j])

    def _apply_edges_parametric(self, params: qml.numpy.ndarray, start_idx: int, edges: List[Tuple[int, int]]) -> int:
        idx = start_idx
        for (i, j) in edges:
            self._heisenberg_exch(theta=params[idx], i=i, j=j)
            idx += 1
        return idx

    # ----------------------- circuit -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Heisenberg SAGA ladder-bond K2 palindromic ansatz.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,).
        """
        idx = 0

        # HF reference (|1> on first n_occ)
        if self.init_hf:
            for w in range(self.n_occ):
                qml.PauliX(wires=w)

        for _ in range(self.depth):
            # Pre single-qubit phases
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

            # Occupied/Virtual collective phases (half applied now, half later)
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1
            for w in range(self.n_occ):
                qml.RZ(phi=0.5 * gamma_occ, wires=w)
            for w in range(self.n_occ, self.n_qubits):
                qml.RZ(phi=0.5 * gamma_vir, wires=w)

            # Build edge groups in fixed order for determinism
            groups: list[List[Tuple[int, int]]] = []
            if self.include_rail_nn:
                groups.append(self.edges_rail)
            if self.include_rungs:
                groups.append(self.edges_rungs)
            if self.include_bonds:
                groups.append(self.edges_bonds)
            if self.include_k2:
                groups.append(self.edges_k2)

            # Forward entanglers (per-edge independent angles)
            for edges in groups:
                idx = self._apply_edges_parametric(params=params, start_idx=idx, edges=edges)

            # Shared pi-bond enhancement on rungs (single angle across all rungs)
            gamma_pi = params[idx]
            idx += 1
            if self.include_rungs and len(self.edges_rungs) > 0:
                for (i, j) in self.edges_rungs:
                    self._heisenberg_exch(theta=gamma_pi, i=i, j=j)

            # Mixers (even/odd matchings) with shared angles
            if self.include_mixers:
                beta_even = params[idx]
                idx += 1
                if len(self.match_even) > 0:
                    for (i, j) in self.match_even:
                        self._heisenberg_exch(theta=beta_even, i=i, j=j)
                beta_odd = params[idx]
                idx += 1
                if len(self.match_odd) > 0:
                    for (i, j) in self.match_odd:
                        self._heisenberg_exch(theta=beta_odd, i=i, j=j)

            # Palindromic backward entanglers with untied parameters
            if self.palindrome:
                for edges in reversed(groups):
                    idx = self._apply_edges_parametric(params=params, start_idx=idx, edges=edges)

            # Apply remaining half of collective phases
            for w in range(self.n_occ):
                qml.RZ(phi=0.5 * gamma_occ, wires=w)
            for w in range(self.n_occ, self.n_qubits):
                qml.RZ(phi=0.5 * gamma_vir, wires=w)

            # Post single-qubit mixers
            for w in range(self.n_qubits):
                qml.RY(phi=params[idx], wires=w)
                idx += 1
