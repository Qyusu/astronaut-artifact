from typing import List, Tuple, Optional, Dict, Set, cast
from math import pi

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FEMA(BaseVQEAnsatz):
    """Fermionic Exchange Matching Ansatz (FEMA).

    Fixed-depth, particle-number-conserving ansatz using exchange (number-conserving)
    two-qubit mixers arranged by edge-colored matchings between occupied and virtual
    spin orbitals. Each layer applies per-qubit RZ phase shifts followed by parallel
    exchange gates within each matching.

    Hyperparameters default to values aimed at high accuracy while remaining scalable.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers (int, optional): number of FEMA layers L. Default: 3
        k_edge (int, optional): retain up to k strongest virtual connections per occupied. Default: 3
        tau (Optional[float], optional): normalized threshold in [0,1] for edge selection.
            For each occupied orbital, keep virtuals with weight >= tau * (max weight for that occupied).
            The smaller of (top-k_edge) and (thresholded) is chosen to keep O(N k_edge) edges. Default: 0.3
        use_mp2 (bool, optional): placeholder flag to prefer MP2-like ranking if classical data are available.
            Not used unless external weights are supplied. Default: True
        weights (Optional[List[List[float]]], optional): optional custom weights matrix of shape
            (n_occ, n_virt) to rank edges. If None, a heuristic (proximity-based) is used. Default: None

    Notes:
        - Only allowed MolecularHamiltonian methods are used (get_* accessors).
        - Trainable parameters are provided externally via the optimization loop; this class
          computes parameter count and wiring only.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        k_edge: int = 3,
        tau: Optional[float] = 0.3,
        use_mp2: bool = True,
        weights: Optional[List[List[float]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Determine number of occupied spin orbitals from active electrons if available
        n_occ = self.hamiltonian.get_active_electrons()
        if not isinstance(n_occ, int) or n_occ <= 0:
            n_occ = self.hamiltonian.get_electrons()
            if not isinstance(n_occ, int) or n_occ <= 0:
                # Fallback heuristic
                n_occ = min(self.n_qubits // 2, self.n_qubits)
        self.n_occ: int = max(0, min(n_occ, self.n_qubits))
        self.n_virt: int = max(0, self.n_qubits - self.n_occ)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.k_edge: int = max(1, int(k_edge)) if self.n_virt > 0 and self.n_occ > 0 else 1
        self.tau: Optional[float] = None if tau is None else float(max(0.0, min(1.0, tau)))
        self.use_mp2: bool = bool(use_mp2)

        # Build occupied/virtual partition
        self.occ_inds: List[int] = list(range(self.n_occ))
        self.virt_inds: List[int] = list(range(self.n_occ, self.n_qubits))

        # Build edge list with heuristic or provided weights
        self.edges: List[Tuple[int, int]] = self._build_edges(weights=weights)

        # Edge coloring to obtain disjoint matchings for parallel application
        self.matchings: List[List[Tuple[int, int]]] = self._edge_coloring(self.edges)
        self.K: int = len(self.matchings)

        # Parameter bookkeeping: per-layer parameters = N phases + 2 per retained edge (theta, phi)
        self._n_phase_per_layer: int = self.n_qubits
        self._n_edge_params_per_layer: int = 2 * len(self.edges)
        self._n_params_per_layer: int = self._n_phase_per_layer + self._n_edge_params_per_layer

        # Total number of trainable parameters
        self.n_params: int = self.layers * self._n_params_per_layer

    def _build_edges(self, weights: Optional[List[List[float]]] = None) -> List[Tuple[int, int]]:
        # Build ranking weights matrix (n_occ x n_virt)
        if self.n_occ == 0 or self.n_virt == 0:
            return []

        if weights is not None:
            # Use provided weights; basic shape checking
            if len(weights) != self.n_occ:
                raise ValueError("weights must have n_occ rows")
            for row in weights:
                if len(row) != self.n_virt:
                    raise ValueError("each weights row must have n_virt columns")
            W = weights
        else:
            # Heuristic weights favoring proximity in spin-orbital index
            # Map virtual index j (0..n_virt-1) to actual wire v = n_occ + j
            W = []
            for oi, o in enumerate(self.occ_inds):
                row = []
                for j, v in enumerate(self.virt_inds):
                    # proximity-based score; larger is better
                    score = 1.0 / (abs(v - o) + 1.0)
                    # slight preference for matching spin (parity heuristic)
                    if (o % 2) == (v % 2):
                        score *= 1.2
                    row.append(score)
                W.append(row)

        # Select edges per occupied by combining top-k and thresholding, then choose the smaller set
        selected_edges: Set[Tuple[int, int]] = set()
        for oi, o in enumerate(self.occ_inds):
            # build candidates list (v, weight)
            candidates: List[Tuple[int, float]] = []
            for j, v in enumerate(self.virt_inds):
                candidates.append((v, float(W[oi][j])))
            # sort by descending weight
            candidates.sort(key=lambda x: (-x[1], x[0]))

            # top-k
            topk_vs = [v for v, _ in candidates[: min(self.k_edge, len(candidates))]]
            topk_set = set(topk_vs)

            # thresholded (relative to max for this occupied)
            thr_set: Set[int] = set()
            if self.tau is not None and len(candidates) > 0:
                max_w = candidates[0][1]
                thr = self.tau * max_w
                for v, w in candidates:
                    if w >= thr:
                        thr_set.add(v)

            # choose smaller resulting set (fall back to top-k if threshold empty)
            if self.tau is not None and len(thr_set) > 0:
                chosen = thr_set if len(thr_set) <= len(topk_set) else topk_set
            else:
                chosen = topk_set

            for v in sorted(list(chosen)):
                selected_edges.add((o, v))

        # Deterministic ordering of edges: by occupied index then |v-o| then v
        edges = list(selected_edges)
        edges.sort(key=lambda e: (e[0], abs(e[1] - e[0]), e[1]))
        return edges

    def _edge_coloring(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        if not edges:
            return []
        # Greedy edge coloring for bipartite graph: assigns the smallest available color
        used_colors: List[Set[int]] = [set() for _ in range(self.n_qubits)]
        edge_colors: List[int] = [-1] * len(edges)
        max_color = -1
        for idx, (u, v) in enumerate(edges):
            c = 0
            while (c in used_colors[u]) or (c in used_colors[v]):
                c += 1
            edge_colors[idx] = c
            used_colors[u].add(c)
            used_colors[v].add(c)
            if c > max_color:
                max_color = c

        K = max_color + 1
        matchings: List[List[Tuple[int, int]]] = [[] for _ in range(K)]
        for (e, c) in zip(edges, edge_colors):
            matchings[c].append(e)
        return matchings

    def _prepare_hf_state(self) -> None:
        # Hartree–Fock reference: first n_occ spin orbitals occupied
        if self.n_qubits == 0:
            return
        occ = [1 if i < self.n_occ else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _exchange_gate(self, o: int, v: int, theta: float, phi: float) -> None:
        # Number-conserving exchange with complex phase via SingleExcitation + Z phases (Givens-style)
        # Implements, in {|01>,|10>} subspace: [[cos theta, -e^{i phi} sin theta],[e^{-i phi} sin theta, cos theta]]
        # (relative -i phases can be absorbed by surrounding RZ layers)
        qml.RZ(phi=phi / 2.0, wires=o)
        qml.RZ(phi=-phi / 2.0, wires=v)
        qml.SingleExcitation(phi=2.0 * theta, wires=[o, v])
        qml.RZ(phi=-phi / 2.0, wires=o)
        qml.RZ(phi=phi / 2.0, wires=v)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define FEMA ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flattened parameters of shape (n_params,)
                Layout per layer l=0..L-1:
                    - n_qubits phase angles beta_p^{(l)} for each wire p
                    - For each retained edge e_j=(o,v) in fixed order:
                        theta_{ov}^{(l)}, phi_{ov}^{(l)}
        """
        # Prepare HF reference state (number conserving sector)
        self._prepare_hf_state()

        if self.n_params == 0:
            return

        offset = 0
        for _layer in range(self.layers):
            # Phase layer
            for p in range(self.n_qubits):
                beta = params[offset + p]
                qml.RZ(phi=beta, wires=p)
            offset += self._n_phase_per_layer

            # Matching sublayers: apply disjoint exchanges in parallel per matching
            # The order inside each matching is irrelevant since edges are disjoint
            for matching in self.matchings:
                for j, (o, v) in enumerate(matching):
                    # Map (o,v) to its global edge index to consistently read parameters
                    # We rely on the global ordering self.edges to compute an index
                    try:
                        edge_index = self.edges.index((o, v))
                    except ValueError:
                        # Should not happen; safe-guard
                        continue
                    theta = params[offset + 2 * edge_index + 0]
                    phi = params[offset + 2 * edge_index + 1]
                    self._exchange_gate(o=o, v=v, theta=theta, phi=phi)
            offset += self._n_edge_params_per_layer

        # No measurements here