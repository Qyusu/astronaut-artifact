from typing import Dict, List, Optional, Sequence, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SHEXYV12(BaseVQEAnsatz):
    """SHE-XY v1.2: Compiler-Template-Aware, Benchmarked Symmetry-Preserving XY-Exchange Ansatz.

    Architecture per layer:
      - Local RZ on all wires
      - XY exchange gates on a selected set of o-v edges E, partitioned into conflict-free color groups

    Default behavior is device- and compiler-aware edge selection using simple cost models.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        num_layers: int = 2,
        tau: float = 0.90,
        lambda_scale: Optional[float] = None,
        device_profile: Optional[Dict[str, float]] = None,
        core_cx: int = 4,
        depth_core: int = 2,
        depth_swap_unit: int = 1,
        max_edges_per_occupied: int = 2,
        optimize_order: bool = False,
        reorder_iters: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())

        # Hyperparameters
        self.num_layers: int = max(1, int(num_layers))
        self.tau: float = float(tau)
        self.core_cx: int = int(core_cx)
        self.depth_core: int = int(depth_core)
        self.depth_swap_unit: int = int(depth_swap_unit)
        self.max_edges_per_occupied: int = max(0, int(max_edges_per_occupied))
        self.optimize_order: bool = bool(optimize_order)
        self.reorder_iters: int = max(0, int(reorder_iters))
        self.seed: int = int(seed)

        # Device profile defaults (agnostic, conservative)
        self.device_profile: Dict[str, float] = (
            device_profile.copy() if device_profile is not None else {}
        )
        if "e2q" not in self.device_profile:
            self.device_profile["e2q"] = 1e-3
        if "e1q" not in self.device_profile:
            self.device_profile["e1q"] = 1e-4
        if "gamma_decoh" not in self.device_profile:
            self.device_profile["gamma_decoh"] = 1e-3
        if "ancillas_available" not in self.device_profile:
            self.device_profile["ancillas_available"] = 1.0
        if "mid_circ_measure" not in self.device_profile:
            self.device_profile["mid_circ_measure"] = 0.0
        if "ancilla_penalty" not in self.device_profile:
            self.device_profile["ancilla_penalty"] = 1e-3
        if "alpha_bk" not in self.device_profile:
            self.device_profile["alpha_bk"] = 1.0

        # Build Hartree-Fock reference bitstring
        self._electrons = self._get_active_value(
            self.hamiltonian.get_active_electrons, self.hamiltonian.get_electrons
        )
        self._spin_orbitals = self._get_active_value(
            self.hamiltonian.get_active_spin_orbitals, self.hamiltonian.get_spin_orbitals
        )
        self._electrons = int(max(0, min(self._electrons, self.n_qubits)))
        self.hf_bitstring = self._build_hf_bitstring(self.n_qubits, self._electrons)

        # Logical wire order (for cost estimation). We do not physically reorder wires.
        self.order: List[int] = list(range(self.n_qubits))
        if self.optimize_order and self.reorder_iters > 0 and self.n_qubits > 2:
            self._optimize_order_local_2opt(self.reorder_iters)

        # Candidate o-v edges and scores
        ov_edges = self._make_ov_edges(self._electrons, self.n_qubits)
        if len(ov_edges) == 0:
            self.edge_list: List[Tuple[int, int]] = []
            self.edge_color_groups: List[List[Tuple[int, int]]] = []
            self.lambda_scale: float = 1.0
            self.n_params = self.num_layers * self.n_qubits
            return

        # Compute compile costs and importances
        costs = [self._expected_infidelity_for_edge(p, q) for (p, q) in ov_edges]
        mean_cost = float(sum(costs) / len(costs)) if len(costs) > 0 else 1.0
        self.lambda_scale: float = float(lambda_scale) if lambda_scale is not None else (
            (1.0 / mean_cost) if mean_cost > 0 else 1.0
        )
        importances = [self._importance_for_edge(p, q) for (p, q) in ov_edges]
        scores = [imp / (1.0 + self.lambda_scale * c) for imp, c in zip(importances, costs)]

        # Per-occupied selection with local thresholding
        selected = self._select_edges_per_occupied(
            edges=ov_edges, scores=scores, e_occ=self._electrons, k_per_occ=self.max_edges_per_occupied
        )

        # Final ordering of edges by global score (descending) for parameter layout stability
        if selected:
            score_map = {e: scores[ov_edges.index(e)] for e in selected}
            self.edge_list = sorted(selected, key=lambda e: (-score_map[e], e[0], e[1]))
        else:
            self.edge_list = []

        # Edge coloring (greedy) to avoid wire conflicts within a color group
        self.edge_color_groups = self._edge_coloring(self.edge_list, self.n_qubits)

        # Parameter count: per layer -> RZ on all wires + XY for each selected edge
        self.n_params = self.num_layers * (self.n_qubits + len(self.edge_list))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SHE-XY v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). The parameter vector is structured as:
                For each layer l in [0, L):
                  - n_qubits RZ angles
                  - len(edge_list) XY angles corresponding to edge_list order
        """
        # Prepare HF reference state
        qml.BasisStatePreparation(basis_state=self.hf_bitstring, wires=list(range(self.n_qubits)))

        idx = 0
        for _ in range(self.num_layers):
            # RZ layer
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

            # XY entanglers, partitioned in color groups for conflict-free application
            for group in self.edge_color_groups:
                for (p, q) in group:
                    theta = params[idx]
                    # Target unitary: exp(-i * theta/2 * (XX + YY))
                    # Pennylane IsingXY implements exp(i * phi/4 * (XX + YY)), so set phi = -2*theta.
                    qml.IsingXY(phi=-2.0 * theta, wires=[p, q])
                    idx += 1

    # ------------------------
    # Internal helper methods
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
        bs = qml.numpy.zeros((n_qubits,), dtype=int)
        if n_electrons > 0:
            bs = qml.numpy.array([1] * n_electrons + [0] * (n_qubits - n_electrons), dtype=int)
        return bs

    @staticmethod
    def _make_ov_edges(n_electrons: int, n_qubits: int) -> List[Tuple[int, int]]:
        occ = list(range(min(n_electrons, n_qubits)))
        vir = list(range(min(n_electrons, n_qubits), n_qubits))
        edges: List[Tuple[int, int]] = []
        for p in occ:
            for q in vir:
                edges.append((p, q))
        return edges

    def _order_index(self, wire: int) -> int:
        # Map original wire index to position in the current logical order (for parity length estimation)
        return self.order.index(wire)

    def _parity_length(self, p: int, q: int) -> int:
        ip = self._order_index(p)
        iq = self._order_index(q)
        d = abs(iq - ip) - 1
        return max(0, d)

    def _swap_distance(self, p: int, q: int) -> int:
        ip = self._order_index(p)
        iq = self._order_index(q)
        return abs(iq - ip)

    def _importance_for_edge(self, p: int, q: int) -> float:
        # Simple, chemistry-aware proxy: higher when parity chain is short (often near in order)
        d = self._parity_length(p, q)
        return 1.0 / (1.0 + float(d))

    def _expected_infidelity_for_edge(self, p: int, q: int) -> float:
        # Templates A-D cost models; choose min expected infidelity
        e2q = float(self.device_profile.get("e2q", 1e-3))
        gamma = float(self.device_profile.get("gamma_decoh", 1e-3))
        anc_avail = float(self.device_profile.get("ancillas_available", 1.0))
        anc_penalty = float(self.device_profile.get("ancilla_penalty", 1e-3))
        alpha_bk = float(self.device_profile.get("alpha_bk", 1.0))

        d = self._parity_length(p, q)
        dist = self._swap_distance(p, q)

        # A) Ladder (JW parity chain)
        cnot_ladder = 2 * d + self.core_cx
        depth_ladder = 2 * d + self.depth_core
        I_ladder = cnot_ladder * e2q + depth_ladder * gamma

        # B) Parity tree (balanced)
        if d <= 1:
            cnot_tree = self.core_cx
            depth_tree = self.depth_core
            anc_cost = 0.0
        else:
            cnot_tree = 2 * (d - 1)
            depth_tree = 2 * math.ceil(math.log2(d)) + self.depth_core
            anc_count = d - 1
            # Penalize if ancillas are scarce
            scarcity = max(0.0, 1.0 - float(anc_avail > 0.5))
            anc_cost = anc_count * anc_penalty * (1.0 + 4.0 * scarcity)
        I_tree = cnot_tree * e2q + depth_tree * gamma + anc_cost

        # C) SWAP network
        cnot_swap = 3 * dist + self.core_cx
        depth_swap = 3 * dist * self.depth_swap_unit + self.depth_core
        I_swap = cnot_swap * e2q + depth_swap * gamma

        # D) BK grouping (rough fallback)
        n = max(2, self.n_qubits)
        cnot_bk = alpha_bk * (math.log2(n) ** 2)
        depth_bk = 2 * math.ceil(math.log2(n)) + self.depth_core
        I_bk = cnot_bk * e2q + depth_bk * gamma

        return float(min(I_ladder, I_tree, I_swap, I_bk))

    def _select_edges_per_occupied(
        self,
        edges: List[Tuple[int, int]],
        scores: List[float],
        e_occ: int,
        k_per_occ: int,
    ) -> List[Tuple[int, int]]:
        # Group by occupied index and select top-k passing local tau threshold
        by_occ: Dict[int, List[Tuple[Tuple[int, int], float]]] = {}
        for e, s in zip(edges, scores):
            p, _ = e
            if p not in by_occ:
                by_occ[p] = []
            by_occ[p].append((e, s))

        selected: List[Tuple[int, int]] = []
        for p in range(min(e_occ, self.n_qubits)):
            cand = by_occ.get(p, [])
            if not cand:
                continue
            cand.sort(key=lambda x: -x[1])
            max_s = cand[0][1]
            thr = self.tau * max_s
            picked = [e for (e, s) in cand if s >= thr][: max(0, k_per_occ)]
            selected.extend(picked)
        # Deduplicate while preserving order (by first occurrence in edges list)
        seen = set()
        final: List[Tuple[int, int]] = []
        for e in edges:
            if e in selected and e not in seen:
                final.append(e)
                seen.add(e)
        return final

    @staticmethod
    def _edge_coloring(edges: List[Tuple[int, int]], n_qubits: int) -> List[List[Tuple[int, int]]]:
        groups: List[List[Tuple[int, int]]] = []
        used_in_group: List[set] = []
        for (u, v) in edges:
            placed = False
            for gi, g in enumerate(groups):
                occ = used_in_group[gi]
                if (u not in occ) and (v not in occ):
                    g.append((u, v))
                    occ.add(u)
                    occ.add(v)
                    placed = True
                    break
            if not placed:
                groups.append([(u, v)])
                used_in_group.append({u, v})
        return groups

    def _optimize_order_local_2opt(self, iters: int) -> None:
        # Simple 2-opt like local search minimizing average parity length over initial o-v edges
        if self.n_qubits < 3:
            return
        rng = qml.numpy.random.default_rng(self.seed)
        order = self.order[:]
        ov_edges = self._make_ov_edges(self._electrons, self.n_qubits)
        if not ov_edges:
            return

        def avg_parity_len(ordr: List[int]) -> float:
            # Temporarily set order to compute avg
            self.order = ordr
            if len(ov_edges) == 0:
                return 0.0
            vals = [self._parity_length(p, q) for (p, q) in ov_edges]
            return float(sum(vals)) / len(vals)

        best = avg_parity_len(order)
        for _ in range(iters):
            i = int(rng.integers(0, self.n_qubits - 1))
            j = int(rng.integers(i + 1, self.n_qubits))
            cand = order[:]
            cand[i], cand[j] = cand[j], cand[i]
            val = avg_parity_len(cand)
            if val < best:
                order = cand
                best = val
        self.order = order
