from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FGJpp(BaseVQEAnsatz):
    """FGJ++: Fermionic Gaussian + Robust Banded Jastrow ansatz.

    Two-block cycle per layer c: U_G^(c) followed by U_J^(c).
    - U_G: spin-separated nearest-neighbor fermionic Givens (SingleExcitation) rotations
            scheduled in brickwork depth 'givens_depth' per spin chain.
    - U_J: banded IsingZZ Jastrow of bandwidth 'jastrow_bandwidth'.

    Defaults target high accuracy while remaining device-agnostic:
    - num_cycles=2, givens_depth=4, jastrow_bandwidth=2

    Notes:
    - The parameter vector is structured deterministically and independent of the number of qubits.
    - HF reference |HF> is prepared from the electron count using a computational-basis bitstring.
    - This ansatz preserves particle number and S_z by construction (spin-separated Givens).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        num_cycles: int = 2,
        givens_depth: int = 4,
        jastrow_bandwidth: int = 2,
        spin_ordering: str = "interleaved",  # "interleaved" (alpha even, beta odd) or "blocked"
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())

        # Hyperparameters (with robust defaults)
        self.num_cycles: int = max(1, int(num_cycles))
        self.givens_depth: int = max(0, int(givens_depth))
        self.jastrow_bandwidth: int = max(0, int(jastrow_bandwidth))
        self.spin_ordering: str = spin_ordering if spin_ordering in ("interleaved", "blocked") else "interleaved"

        # Determine electron count (prefer active space when available)
        self._electrons = self._get_active_value(
            self.hamiltonian.get_active_electrons, self.hamiltonian.get_electrons
        )
        self._electrons = max(0, min(int(self._electrons), self.n_qubits))

        # Build HF bitstring |1...10...0> of length n_qubits
        self.hf_bitstring = self._build_hf_bitstring(self.n_qubits, self._electrons)

        # Spin chains (logical indices only; we do not remap device wires)
        self.alpha_chain, self.beta_chain = self._build_spin_chains(self.n_qubits, self.spin_ordering)

        # Build fermionic Gaussian (Givens) schedules: brickwork per spin chain
        self.ug_layers_alpha = self._build_brickwork_layers(self.alpha_chain, self.givens_depth)
        self.ug_layers_beta = self._build_brickwork_layers(self.beta_chain, self.givens_depth)

        # Build banded Jastrow pairs across all wires
        self.jastrow_pairs = self._build_banded_pairs(self.n_qubits, self.jastrow_bandwidth)

        # Parameter count per cycle
        ug_params_per_cycle = sum(len(layer) for layer in self.ug_layers_alpha) + \
                               sum(len(layer) for layer in self.ug_layers_beta)
        uj_params_per_cycle = len(self.jastrow_pairs)
        self.params_per_cycle = ug_params_per_cycle + uj_params_per_cycle

        # Total number of parameters
        self.n_params = self.num_cycles * self.params_per_cycle

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """FGJ++ circuit definition.

        Parameter layout (flat vector): for each cycle c in [0, num_cycles)
          - UG alpha: for layer in 0..givens_depth-1, for each pair (p,q) in that layer: kappa
          - UG beta:  for layer in 0..givens_depth-1, for each pair (p,q) in that layer: kappa
          - UJ: for (p,q) in banded pairs in increasing distance then increasing p: u
        """
        # Prepare Hartree-Fock reference state
        qml.BasisStatePreparation(basis_state=self.hf_bitstring, wires=list(range(self.n_qubits)))

        idx = 0
        for _ in range(self.num_cycles):
            # Fermionic Gaussian block: spin-separated SingleExcitation rotations
            for layer in self.ug_layers_alpha:
                for (p, q) in layer:
                    qml.SingleExcitation(phi=params[idx], wires=[p, q])
                    idx += 1
            for layer in self.ug_layers_beta:
                for (p, q) in layer:
                    qml.SingleExcitation(phi=params[idx], wires=[p, q])
                    idx += 1

            # Banded Jastrow block: IsingZZ with exp(-i u Z⊗Z)
            # qml.IsingZZ implements exp(-i phi/2 Z⊗Z), hence use phi = 2*u
            for (p, q) in self.jastrow_pairs:
                u = params[idx]
                qml.IsingZZ(phi=2.0 * u, wires=[p, q])
                idx += 1

    # ------------------------
    # Helper methods
    # ------------------------
    @staticmethod
    def _get_active_value(active_getter, full_getter) -> int:
        try:
            v = int(active_getter())
            if v > 0:
                return v
        except Exception:
            pass
        try:
            return int(full_getter())
        except Exception:
            return 0

    @staticmethod
    def _build_hf_bitstring(n_qubits: int, n_electrons: int) -> qml.numpy.ndarray:
        if n_qubits <= 0:
            return qml.numpy.array([], dtype=int)
        occ = max(0, min(n_electrons, n_qubits))
        bs = [1] * occ + [0] * (n_qubits - occ)
        return qml.numpy.array(bs, dtype=int)

    @staticmethod
    def _build_spin_chains(n_qubits: int, ordering: str) -> Tuple[List[int], List[int]]:
        if n_qubits <= 0:
            return [], []
        if ordering == "blocked":
            n_alpha = (n_qubits + 1) // 2
            alpha = list(range(0, n_alpha))
            beta = list(range(n_alpha, n_qubits))
        else:  # interleaved: alpha even, beta odd
            alpha = [i for i in range(n_qubits) if i % 2 == 0]
            beta = [i for i in range(n_qubits) if i % 2 == 1]
        return alpha, beta

    @staticmethod
    def _build_brickwork_layers(chain: List[int], depth: int) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        if depth <= 0 or len(chain) < 2:
            return layers
        for d in range(depth):
            parity = d % 2  # 0: pairs (0,1),(2,3),...; 1: pairs (1,2),(3,4),...
            layer_pairs: List[Tuple[int, int]] = []
            start = parity
            for i in range(start, len(chain) - 1, 2):
                p = chain[i]
                q = chain[i + 1]
                layer_pairs.append((p, q))
            layers.append(layer_pairs)
        return layers

    @staticmethod
    def _build_banded_pairs(n_qubits: int, bandwidth: int) -> List[Tuple[int, int]]:
        if bandwidth <= 0 or n_qubits < 2:
            return []
        pairs: List[Tuple[int, int]] = []
        max_d = min(bandwidth, n_qubits - 1)
        for d in range(1, max_d + 1):
            for p in range(0, n_qubits - d):
                q = p + d
                pairs.append((p, q))
        return pairs
