from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FGJSNAnsatz(BaseVQEAnsatz):
    """Fermionic Gaussian–Jastrow Swap-Network (FGJ-SN) ansatz.

    - Prepares a Hartree–Fock reference under Jordan–Wigner.
    - Applies initial per-orbital phases U_ph.
    - Repeats L layers composed of:
        * Gaussian matchgate-style brickwork (number-conserving) on even, then odd pairs.
        * Jastrow density–density entanglers implemented exactly via Z, ZZ (
          n_p n_q = (I - Z_p - Z_q + Z_p Z_q)/4).
        * Optional exchange (XY/number-conserving) entanglers on the same edge set.
        * Optional fermionic SWAP ABBA mixer for hardware-friendly locality preservation.

    Hyperparameters are set to robust defaults and are independent of the number of qubits.

    Args:
        device: execution device (unused here; provided by the framework)
        hamiltonian: MolecularHamiltonian (accessed only via allowed getters)
        layers: number of FGJ-SN layers (default: 2)
        jastrow_range: include edges up to this distance |p-q| (default: min(2, N-1))
        use_exchange: include XY-style exchange entanglers on Jastrow edges (default: True)
        use_swap_mixing: include an ABBA fermionic-SWAP mixing sequence per layer (default: True)
        fswap_angle: fermionic-SWAP angle for mixing (default: pi)
        include_phase_ref: include initial per-orbital phase block U_ph (default: True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        jastrow_range: Optional[int] = None,
        use_exchange: bool = True,
        use_swap_mixing: bool = True,
        fswap_angle: float = 3.141592653589793,
        include_phase_ref: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Derived defaults from problem size
        if jastrow_range is None:
            # Capture nearest and next-nearest by default if available
            self.jastrow_range = max(1, min(2, self.n_qubits - 1))
        else:
            self.jastrow_range = max(1, min(jastrow_range, self.n_qubits - 1))

        self.layers: int = max(1, layers)
        self.use_exchange: bool = bool(use_exchange)
        self.use_swap_mixing: bool = bool(use_swap_mixing)
        self.fswap_angle: float = float(fswap_angle)
        self.include_phase_ref: bool = bool(include_phase_ref)

        # Precompute parameter indexing (flat) and per-block wiring for efficiency
        self._build_topology_and_param_map()

    def _chain_pairs(self, start: int) -> List[Tuple[int, int]]:
        """Return disjoint nearest-neighbor pairs with given parity start (0 for even, 1 for odd)."""
        pairs: List[Tuple[int, int]] = []
        for i in range(start, self.n_qubits - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _edges_within_range(self, r: int) -> List[Tuple[int, int]]:
        """Return all unordered pairs (p,q) with 1 <= q-p <= r along the 1D chain."""
        edges: List[Tuple[int, int]] = []
        for d in range(1, r + 1):
            for p in range(0, self.n_qubits - d):
                q = p + d
                edges.append((p, q))
        return edges

    def _build_topology_and_param_map(self) -> None:
        """Create parameter indexing for all blocks; compute total n_params."""
        N = self.n_qubits
        idx = 0

        # U_ph phases (one per qubit) at the beginning
        self.idx_phase_start: Optional[int] = None
        if self.include_phase_ref:
            self.idx_phase_start = idx
            idx += N

        # Gaussian brickwork per layer: even and odd sublayers
        # For each pair we assign two params: theta (SingleExcitation angle) and phi (local RZ pre-phase on second wire)
        self.gauss_even_maps: List[List[Tuple[int, int, int, int]]] = []  # (w0,w1,idx_theta,idx_phi)
        self.gauss_odd_maps: List[List[Tuple[int, int, int, int]]] = []

        # Jastrow and exchange per layer over edges within jastrow_range
        self.jastrow_maps: List[List[Tuple[int, int, int, Optional[int]]]] = []  # (p,q,idx_eta,idx_gamma_or_None)

        chain_even = self._chain_pairs(0)
        chain_odd = self._chain_pairs(1)
        edge_list = self._edges_within_range(self.jastrow_range)

        for _ in range(self.layers):
            # Gaussian even
            ge_layer: List[Tuple[int, int, int, int]] = []
            for (w0, w1) in chain_even:
                idx_theta = idx
                idx += 1
                idx_phi = idx
                idx += 1
                ge_layer.append((w0, w1, idx_theta, idx_phi))
            self.gauss_even_maps.append(ge_layer)

            # Gaussian odd
            go_layer: List[Tuple[int, int, int, int]] = []
            for (w0, w1) in chain_odd:
                idx_theta = idx
                idx += 1
                idx_phi = idx
                idx += 1
                go_layer.append((w0, w1, idx_theta, idx_phi))
            self.gauss_odd_maps.append(go_layer)

            # Jastrow + optional exchange
            j_layer: List[Tuple[int, int, int, Optional[int]]] = []
            for (p, q) in edge_list:
                idx_eta = idx
                idx += 1
                idx_gamma: Optional[int] = None
                if self.use_exchange:
                    idx_gamma = idx
                    idx += 1
                j_layer.append((p, q, idx_eta, idx_gamma))
            self.jastrow_maps.append(j_layer)

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FGJ-SN ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign or modify in-place.
        """
        N = self.n_qubits

        # Prepare Hartree–Fock reference |HF> under JW by filling the lowest spin-orbitals
        # with the available (active) electrons.
        nelec = self.hamiltonian.get_active_electrons()
        if nelec is None or int(nelec) == 0:
            nelec = self.hamiltonian.get_electrons()
        nelec = int(nelec)
        nelec = max(0, min(nelec, N))
        if nelec > 0:
            occ = qml.numpy.zeros(N, dtype=int)
            occ[:nelec] = 1
            qml.BasisState(state=occ, wires=range(N))

        # Initial per-orbital phases U_ph
        if self.include_phase_ref and self.idx_phase_start is not None:
            base = self.idx_phase_start
            for w in range(N):
                qml.RZ(phi=params[base + w], wires=w)

        # Layers
        for layer in range(self.layers):
            # Gaussian brickwork: even then odd
            for (w0, w1, idx_theta, idx_phi) in self.gauss_even_maps[layer]:
                qml.RZ(phi=params[idx_phi], wires=w1)
                qml.SingleExcitation(phi=params[idx_theta], wires=[w0, w1])
            for (w0, w1, idx_theta, idx_phi) in self.gauss_odd_maps[layer]:
                qml.RZ(phi=params[idx_phi], wires=w1)
                qml.SingleExcitation(phi=params[idx_theta], wires=[w0, w1])

            # In-sweep Jastrow (density-density) and optional exchange on selected edges
            # Using the JW identity: exp(-i eta n_p n_q) = RZ_p(-eta/2) RZ_q(-eta/2) ZZ_{pq}(eta/2) up to global phase.
            for (p, q, idx_eta, maybe_idx_gamma) in self.jastrow_maps[layer]:
                eta = params[idx_eta]
                qml.RZ(phi=-0.5 * eta, wires=p)
                qml.RZ(phi=-0.5 * eta, wires=q)
                qml.IsingZZ(phi=0.5 * eta, wires=[p, q])
                if maybe_idx_gamma is not None:
                    qml.SingleExcitation(phi=params[maybe_idx_gamma], wires=[p, q])

            # Optional fermionic SWAP ABBA mixer per layer (restores order overall)
            if self.use_swap_mixing and N >= 2:
                # A: even
                for i in range(0, N - 1, 2):
                    qml.FermionicSWAP(phi=self.fswap_angle, wires=[i, i + 1])
                # B: odd
                for i in range(1, N - 1, 2):
                    qml.FermionicSWAP(phi=self.fswap_angle, wires=[i, i + 1])
                # B: odd
                for i in range(1, N - 1, 2):
                    qml.FermionicSWAP(phi=self.fswap_angle, wires=[i, i + 1])
                # A: even
                for i in range(0, N - 1, 2):
                    qml.FermionicSWAP(phi=self.fswap_angle, wires=[i, i + 1])
