from typing import cast, Dict, List, Tuple

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PCGEXPlusV2(BaseVQEAnsatz):
    """PC-GEX+ v2 ansatz (ancilla-aware scheduling, distance-sweep Givens + periodic phases).

    This implementation keeps the circuit independent of the number of qubits N. It prepares a
    Hartree-Fock reference and applies boundary RZ phases, then L layers of:
      - a distance-sweep of fermionic Givens rotations (as FermionicSingleExcitation under JW),
      - followed by periodic phase blocks (grouped RZ phases).

    Hyperparameters default to safe, high-accuracy settings with automatic resource-aware
    adjustments. Ancilla-aware amortization and BK/JW mapping are reflected in the resource model
    only; the concrete circuit here uses standard PennyLane primitives (JW via FermionicSingleExcitation).

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian provider (methods-only interface)
        L (int | None, optional): number of layers. Default auto: min(4, max(1, S-1)) with S being
            spatial orbitals if spin_interleaved else N.
        D_max (int | None, optional): maximum distance used in distance-cycled sweeps. Default auto:
            min(3, S-1).
        phase_period (int, optional): periodic RZ group size (contiguous groups). Default 4.
        spin_interleaved (bool, optional): assume wires ordered as interleaved alpha/beta (0a,0b,1a,1b,...).
            Default True. If False or N is odd, pairs are built on raw wires.
        spin_tie (bool, optional): tie alpha/beta excitation angles between the same spatial pair.
            Default True (if spin_interleaved and N even).
        mapping (str, optional): logical mapping string used only for resource estimates ('JW'|'BK').
            Circuit uses JW-style excitations. Default 'JW'.
        ancilla_count (int | None, optional): available ancillas for amortization (resource model only).
            Default None -> heuristic ceil(N/16) for simulators; internally clipped to 0 for circuit.
        cnot_layer_limit (int, optional): per-layer CNOT budget used for safety fallback. Default 50000.
        routing_overhead (float, optional): extra CNOT cost per excitation due to routing (resource model).
            Default 0.0.
        L_quick (int, optional): fallback shallow depth when budgets are exceeded aggressively. Default 1.
        verbose (bool, optional): print a resource report at initialization. Default True.

    Example:
        This class is managed by the surrounding framework; only the circuit structure is defined here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        D_max: int | None = None,
        phase_period: int = 4,
        spin_interleaved: bool = True,
        spin_tie: bool = True,
        mapping: str = "JW",
        ancilla_count: int | None = None,
        cnot_layer_limit: int = 50_000,
        routing_overhead: float = 0.0,
        L_quick: int = 1,
        verbose: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes from Hamiltonian (methods only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.phase_period: int = max(1, int(phase_period))
        self.spin_interleaved: bool = bool(spin_interleaved)
        self.spin_tie: bool = bool(spin_tie) and self.spin_interleaved and (self.n_qubits % 2 == 0)
        self.mapping: str = mapping.upper() if mapping is not None else "JW"
        self.routing_overhead: float = float(routing_overhead)
        self.cnot_layer_limit: int = int(cnot_layer_limit)
        self.L_quick: int = max(1, int(L_quick))
        # Ancilla budget for resource model only (circuit uses no extra wires)
        if ancilla_count is None:
            ancilla_count = math.ceil(self.n_qubits / 16)
        self.ancilla_count: int = max(0, int(ancilla_count))

        # Derived sizes
        if self.spin_interleaved and (self.n_qubits % 2 == 0):
            self.spatial_orbitals: int = self.n_qubits // 2
        else:
            self.spatial_orbitals = self.n_qubits

        # Defaults for L and D_max
        if L is None:
            self.L: int = max(1, min(4, self.spatial_orbitals - 1 if self.spatial_orbitals > 1 else 1))
        else:
            self.L = max(1, int(L))

        if D_max is None:
            self.D_max: int = max(1, min(3, self.spatial_orbitals - 1 if self.spatial_orbitals > 1 else 1))
        else:
            self.D_max = max(1, int(D_max))

        # Build distance schedule (cycled across layers) and apply safety fallback if needed
        self.distances: List[int] = list(range(1, min(self.D_max, max(1, self.spatial_orbitals - 0)) + 1))
        if len(self.distances) == 0:
            self.distances = [1]
        self.layer_distance: List[int] = [self.distances[i % len(self.distances)] for i in range(self.L)]

        # Resource-aware fallback loop
        self._apply_resource_safety()

        # Precompute parameter indexing (slices) and pair lists per layer
        self._build_indexing()

        # Total number of parameters
        self.n_params: int = int(self._total_params)

        # Optional resource report
        if verbose:
            self._print_resource_report()

    # ------------- helper: HF state -------------
    def _hf_state(self) -> np.ndarray:
        # Fill the first n_electrons orbitals
        occ = np.zeros(self.n_qubits, dtype=int)
        ne = max(0, min(self.n_qubits, self.n_electrons))
        occ[:ne] = 1
        return occ

    # ------------- helper: groups for periodic phases -------------
    def _phase_groups(self) -> List[List[int]]:
        groups: List[List[int]] = []
        N = self.n_qubits
        gsize = self.phase_period
        for start in range(0, N, gsize):
            groups.append(list(range(start, min(N, start + gsize))))
        return groups

    # ------------- helper: pair construction -------------
    def _pairs_for_distance(self, d: int) -> List[Tuple[List[int], List[int] | None]]:
        """Return list of pairs for distance d.
        Each entry is a tuple (wires_alpha, wires_beta_or_None). If spin_tie is False, beta wires may be None
        and beta will be handled as separate entries; if spin_tie True and interleaved, both are provided.
        Wires are contiguous lists [i, i+1, ..., j] for FermionicSingleExcitation.
        """
        pairs: List[Tuple[List[int], List[int] | None]] = []
        N = self.n_qubits
        if self.spin_interleaved and (N % 2 == 0):
            S = self.spatial_orbitals
            if d <= 0 or d >= S:
                return pairs
            for s in range(0, S - d):
                i_a = 2 * s
                j_a = 2 * (s + d)
                i_b = i_a + 1
                j_b = j_a + 1
                wires_a = list(range(i_a, j_a + 1))
                wires_b = list(range(i_b, j_b + 1))
                if self.spin_tie:
                    pairs.append((wires_a, wires_b))
                else:
                    pairs.append((wires_a, None))
                    pairs.append((wires_b, None))
        else:
            if d <= 0 or d >= N:
                return pairs
            for i in range(0, N - d):
                j = i + d
                wires = list(range(i, j + 1))
                pairs.append((wires, None))
        return pairs

    # ------------- helper: CNOT cost estimate -------------
    def _estimate_pair_cost(self, d: int) -> int:
        # Rough per-excitation CNOT estimate for parity compute (not including single-qubit ops)
        if self.mapping == "BK":
            parity = max(1, int(math.ceil(math.log2(max(2, self.n_qubits)))))
            return 2 * parity + 2 + int(self.routing_overhead)
        # JW baseline: 2d + 2
        return 2 * max(1, d) + 2 + int(self.routing_overhead)

    def _estimate_layer_cnot(self, d: int) -> int:
        pairs = self._pairs_for_distance(d)
        cost_per = self._estimate_pair_cost(d)
        return len(pairs) * cost_per

    def _apply_resource_safety(self) -> None:
        # Reduce D_max by trimming largest distances until within budget; else fall back to quick mode
        # Compute worst-case per-layer CNOTs across scheduled distances
        def worst_layer_cost(dist_list: List[int]) -> int:
            if not dist_list:
                return 0
            return max(self._estimate_layer_cnot(d) for d in dist_list)

        d_list = list(range(1, min(self.D_max, max(1, self.spatial_orbitals - 0)) + 1))
        if len(d_list) == 0:
            d_list = [1]
        # Greedily drop largest d until budget satisfied
        while d_list and worst_layer_cost(d_list) > self.cnot_layer_limit:
            d_list.pop()  # remove largest distance
        if not d_list:
            # fallback
            d_list = [1]
            self.L = min(self.L, self.L_quick)
        self.distances = d_list
        self.layer_distance = [self.distances[i % len(self.distances)] for i in range(self.L)]

    # ------------- helper: indexing and parameter bookkeeping -------------
    def _build_indexing(self) -> None:
        self._phase_groups_list: List[List[int]] = self._phase_groups()
        n_phase_groups = len(self._phase_groups_list)

        # Start boundary phases
        offset = 0
        self._start_phase_slice = slice(offset, offset + n_phase_groups)
        offset += n_phase_groups

        # Per-layer structures
        self._layer_slices: List[Dict[str, slice]] = []
        self._layer_pairs: List[List[Tuple[List[int], List[int] | None]]] = []

        for l in range(self.L):
            d = self.layer_distance[l]
            pairs = self._pairs_for_distance(d)
            self._layer_pairs.append(pairs)
            n_pair_params = 0
            if self.spin_tie and self.spin_interleaved and (self.n_qubits % 2 == 0):
                # one param per spatial pair (alpha/beta tied)
                n_pair_params = len(pairs)
            else:
                # already expanded as separate entries when not tied
                n_pair_params = len(pairs)

            givens_slice = slice(offset, offset + n_pair_params)
            offset += n_pair_params

            phases_slice = slice(offset, offset + n_phase_groups)
            offset += n_phase_groups

            self._layer_slices.append({"givens": givens_slice, "phases": phases_slice})

        # End boundary phases
        self._end_phase_slice = slice(offset, offset + n_phase_groups)
        offset += n_phase_groups

        self._total_params = offset

    # ------------- helper: reporting -------------
    def _print_resource_report(self) -> None:
        n_phase_groups = len(self._phase_groups_list)
        # Estimates
        per_layer_costs = [self._estimate_layer_cnot(d) for d in self.layer_distance]
        worst = max(per_layer_costs) if per_layer_costs else 0
        total_est = sum(per_layer_costs)

        print("PC-GEX+ v2 initializer report:")
        print(f"  n_qubits={self.n_qubits}, electrons={self.n_electrons}")
        print(f"  mapping={self.mapping}, ancilla_count(model only)={self.ancilla_count}")
        print(f"  L={self.L}, distances per layer={self.layer_distance}")
        print(f"  phase_period={self.phase_period} -> phase_groups={n_phase_groups}")
        print(f"  spin_interleaved={self.spin_interleaved}, spin_tie={self.spin_tie}")
        print(f"  estimated worst per-layer CNOTs={worst}, total over L={total_est}")
        print(f"  cnot_layer_limit={self.cnot_layer_limit}")
        print(f"  total parameters (n_params)={self._total_params}")

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PC-GEX+ v2 ansatz circuit.

        Structure:
          1) Prepare HF reference state
          2) Start boundary periodic RZ phases
          3) For each layer l=0..L-1:
               - Givens distance-sweep at distance d_l
               - Periodic RZ phases for this layer
          4) End boundary periodic RZ phases

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # 1) HF state
        hf = self._hf_state()
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # 2) Start phases
        phase_groups = self._phase_groups_list
        start_phases = params[self._start_phase_slice]
        for gi, group in enumerate(phase_groups):
            phi = start_phases[gi]
            for w in group:
                qml.RZ(phi=phi, wires=w)

        # 3) Layers
        for l in range(self.L):
            d = self.layer_distance[l]
            slices = self._layer_slices[l]
            pairs = self._layer_pairs[l]

            # 3a) Givens distance-sweep at distance d
            theta_vec = params[slices["givens"]]
            t_idx = 0
            if self.spin_tie and self.spin_interleaved and (self.n_qubits % 2 == 0):
                # alpha/beta use same parameter per spatial pair
                for (wires_a, wires_b) in pairs:
                    theta = theta_vec[t_idx]
                    t_idx += 1
                    if wires_a is not None:
                        qml.FermionicSingleExcitation(weight=theta, wires=wires_a)
                    if wires_b is not None:
                        qml.FermionicSingleExcitation(weight=theta, wires=wires_b)
            else:
                # parameters already expanded one-per-excitation
                for (wires_only, _) in pairs:
                    theta = theta_vec[t_idx]
                    t_idx += 1
                    qml.FermionicSingleExcitation(weight=theta, wires=wires_only)

            # 3b) Periodic RZ phases for this layer
            layer_phases = params[slices["phases"]]
            for gi, group in enumerate(phase_groups):
                phi = layer_phases[gi]
                for w in group:
                    qml.RZ(phi=phi, wires=w)

        # 4) End phases
        end_phases = params[self._end_phase_slice]
        for gi, group in enumerate(phase_groups):
            phi = end_phases[gi]
            for w in group:
                qml.RZ(phi=phi, wires=w)
