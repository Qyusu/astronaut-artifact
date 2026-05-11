from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class DCOPSU2CPXv3Ansatz(BaseVQEAnsatz):
    """DC-OPSU2+CPX v3: Topology‑Aware, Measurement‑Efficient, Adaptive SU(2) Pair Ansatz.

    A hardware-efficient, topology-aware, spin-adapted pair ansatz with dyadic circulant
    compression and optional local ZZZ corrections. The ansatz adapts to any number
    of qubits (spin-orbital count) exposed by the MolecularHamiltonian.

    Hyperparameters are set to robust defaults targeting high accuracy on typical
    small/medium molecules while remaining device-aware (emphasizing near-neighbour pairs).

    Args:
        device: qxmt device wrapper
        hamiltonian: MolecularHamiltonian
        layers_main: number of main SU(2) pair layers L_main
        alpha_g: pairs-per-layer factor (K ≈ alpha_g * M), M = #spatial orbitals
        trotter_steps: Trotter steps r used inside each pair SU(2) block
        enable_circulant: enable dyadic circulant booster U_circ
        max_circ_rank: maximum number of dyadic distances to include (rank of circulant)
        enable_zzz: enable local contiguous 3-body ZZZ phase layer
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_main: int = 2,
        alpha_g: float = 1.25,
        trotter_steps: int = 1,
        enable_circulant: bool = True,
        max_circ_rank: Optional[int] = None,
        enable_zzz: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Query problem sizes only via allowed API
        n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_so = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            n_so = 0
        if not isinstance(n_so, int) or n_so <= 0:
            try:
                n_so = self.hamiltonian.get_spin_orbitals()
            except Exception:
                n_so = 0
        if not isinstance(n_so, int) or n_so <= 0:
            n_so = n_qubits
        self.n_qubits = int(n_so)

        try:
            n_el = self.hamiltonian.get_active_electrons()
        except Exception:
            n_el = 0
        if not isinstance(n_el, int) or n_el <= 0:
            try:
                n_el = self.hamiltonian.get_electrons()
            except Exception:
                n_el = 0
        self.n_electrons = max(0, min(int(n_el), self.n_qubits))

        # Spin-adapted mapping assumes interleaved ordering per spatial orbital: [alpha, beta]
        self.M = self.n_qubits // 2  # number of spatial orbitals used by pair blocks

        # Store hyperparameters
        self.layers_main = max(0, int(layers_main))
        self.alpha_g = float(alpha_g)
        self.trotter_steps = max(1, int(trotter_steps))
        self.enable_circulant = bool(enable_circulant)
        self.enable_zzz = bool(enable_zzz)
        self.max_circ_rank = max_circ_rank if (max_circ_rank is None) else max(0, int(max_circ_rank))

        # Topology-aware pair selection: prefer near-neighbour spatial pairs first
        self.pairs: List[Tuple[int, int]] = self._select_pairs_topology_aware()

        # Circulant dyadic distance set (respecting topology): [1, 2, 4, 8, ...] up to M-1
        self.circ_distances: List[int] = []
        if self.enable_circulant and self.M >= 2:
            d = 1
            while d < self.M:
                self.circ_distances.append(d)
                d *= 2
            if self.max_circ_rank is not None:
                self.circ_distances = self.circ_distances[: self.max_circ_rank]

        # Parameter bookkeeping
        K = len(self.pairs)
        self.n_params_main_per_layer = 3 * K + self.n_qubits  # (alpha,beta,gamma) per pair + local Z phases
        main_total = self.layers_main * self.n_params_main_per_layer
        circ_total = len(self.circ_distances) if self.enable_circulant else 0
        zzz_total = self.M if (self.enable_zzz and self.M >= 1) else 0

        self.main_param_offset = 0
        self.circ_param_offset = main_total
        self.zzz_param_offset = self.circ_param_offset + circ_total

        self.n_params = main_total + circ_total + zzz_total

    # ------------------------
    # helper index/mapping
    # ------------------------
    def _alpha_wire(self, s: int) -> int:
        return 2 * s

    def _beta_wire(self, s: int) -> int:
        b = 2 * s + 1
        # safeguard in case of odd n_qubits; clip within range
        return min(b, self.n_qubits - 1)

    def _select_pairs_topology_aware(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.M < 2:
            return pairs
        # Target number of pairs per layer
        K_target = max(1, int(round(self.alpha_g * self.M)))
        # Candidate pairs ordered by increasing spatial distance (routing cost proxy)
        # distance 1 first, then 2, ...; within same distance, sweep left-to-right
        for dist in range(1, self.M):
            for p in range(0, self.M - dist):
                q = p + dist
                pair = (p, q)
                if pair not in pairs:
                    pairs.append(pair)
                if len(pairs) >= K_target:
                    break
            if len(pairs) >= K_target:
                break
        return pairs

    # ------------------------
    # circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DC-OPSU2+CPX v3 ansatz circuit.

        The parameter vector layout is:
          - for each main layer l in [0..L-1]:
              for each selected pair j in [0..K-1]: (alpha, beta, gamma)
              followed by per-qubit Z phases [phi_0..phi_{n_qubits-1}]
          - circulant dyadic parameters [kappa_d for d in circ_distances] (optional)
          - local ZZZ parameters [tau_s for s in 0..M-1] (optional)
        """
        # Prepare Hartree–Fock reference |phi_HF> by filling the first n_electrons spin-orbitals
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        # Early exit if no parameters/layers
        if self.n_params == 0:
            return

        # Apply main SU(2) pair layers with per-qubit phase ladders
        K = len(self.pairs)
        offset = self.main_param_offset
        for _layer in range(self.layers_main):
            # Pair SU(2) blocks
            for j, (p, q) in enumerate(self.pairs):
                a_idx = offset + 3 * j
                b_idx = offset + 3 * j + 1
                g_idx = offset + 3 * j + 2
                alpha = params[a_idx]
                beta = params[b_idx]
                gamma = params[g_idx]

                pa = self._alpha_wire(p)
                pb = self._beta_wire(p)
                qa = self._alpha_wire(q)
                qb = self._beta_wire(q)
                wires_pair = [pa, pb, qa, qb]

                # Trotterized left wing
                for _ in range(self.trotter_steps):
                    qml.OrbitalRotation(phi=alpha / self.trotter_steps, wires=wires_pair)
                # Central Sz-like imbalance phase: RZ on p (+beta) and q (-beta), on both spins
                qml.RZ(phi=beta, wires=pa)
                qml.RZ(phi=beta, wires=pb)
                qml.RZ(phi=-beta, wires=qa)
                qml.RZ(phi=-beta, wires=qb)
                # Trotterized right wing
                for _ in range(self.trotter_steps):
                    qml.OrbitalRotation(phi=gamma / self.trotter_steps, wires=wires_pair)

            # Local Z phases on every qubit (energy-alignment phases)
            phi_start = offset + 3 * K
            for w in range(self.n_qubits):
                qml.RZ(phi=params[phi_start + w], wires=w)

            offset += self.n_params_main_per_layer

        # Dyadic circulant booster with shared parameters per distance (topology-aware: small distances only)
        if self.enable_circulant and len(self.circ_distances) > 0:
            circ_off = self.circ_param_offset
            for d_idx, d in enumerate(self.circ_distances):
                kappa = params[circ_off + d_idx]
                # Apply the same spin-adapted pair rotation for all pairs at spatial distance d
                for p in range(0, max(0, self.M - d)):
                    q = p + d
                    pa = self._alpha_wire(p)
                    pb = self._beta_wire(p)
                    qa = self._alpha_wire(q)
                    qb = self._beta_wire(q)
                    qml.OrbitalRotation(phi=kappa, wires=[pa, pb, qa, qb])

        # Optional local ZZZ corrections (one parameter per spatial orbital)
        if self.enable_zzz and self.M >= 1:
            zzz_off = self.zzz_param_offset
            # Use contiguous triples in the interleaved chain: [alpha(p), beta(p), alpha((p+1) mod M)]
            for s in range(self.M):
                tau_s = params[zzz_off + s]
                a_p = self._alpha_wire(s)
                b_p = self._beta_wire(s)
                a_q = self._alpha_wire((s + 1) % max(1, self.M))
                # Implement exp(-i tau/2 Z Z Z) via MultiRZ on the triple
                qml.MultiRZ(theta=tau_s, wires=[a_p, b_p, a_q])
