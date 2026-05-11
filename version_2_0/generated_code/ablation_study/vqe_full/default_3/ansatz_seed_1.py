from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class CoGEA(BaseVQEAnsatz):
    """Correlation-Graph Exchange Ansatz (CoGEA).

    Graph-based, number-preserving exchange ansatz using XY (IsingXY) couplings and onsite phase rotations.

    Hyperparameters are automatically chosen from system size and electron filling; users may override.

    Args:
        device: Quantum device wrapper.
        hamiltonian: Molecular Hamiltonian (use only provided get_* methods).
        mode: 'MST' (default) for a sparse tree of entanglers, or 'TopKColor' for a denser set colored into K parallel classes.
        alpha: Edge budget factor (only for 'TopKColor'). Number of candidate edges = int(alpha * N). Default 1.5.
        K: Number of color classes to use per layer (only for 'TopKColor'). Default 2.
        L: Number of layers. If None, set via electron filling heuristic (2–6).
        include_phase_layer: Whether to include onsite RZ phases per qubit per layer. Default True.
        weight_matrix: Optional custom symmetric weight matrix (NxN) guiding edge selection. If None, a distance-based heuristic is used.
        color_alternation: If True, rotate the order of color classes across layers to diversify routing. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mode: str = "MST",
        alpha: float = 1.5,
        K: int = 2,
        L: Optional[int] = None,
        include_phase_layer: bool = True,
        weight_matrix: Optional[np.ndarray] = None,
        color_alternation: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_active_elec = self.hamiltonian.get_active_electrons()
        n_total_elec = self.hamiltonian.get_electrons()
        # Prefer active electrons if available; fall back to total
        self.n_elec: int = n_active_elec if n_active_elec is not None and n_active_elec > 0 else n_total_elec
        if self.n_elec is None:
            self.n_elec = 0
        self.n_elec = int(min(max(self.n_elec, 0), max(self.n_qubits, 0)))

        # Store configuration
        self.mode: str = mode if mode in {"MST", "TopKColor"} else "MST"
        self.alpha: float = float(alpha) if alpha is not None else 1.5
        self.K: int = int(max(1, K)) if K is not None else 2
        self.include_phase_layer: bool = bool(include_phase_layer)
        self.color_alternation: bool = bool(color_alternation)

        # Default layer count heuristic based on filling f = n_elec / n_qubits
        if L is None:
            if self.n_qubits > 0:
                f = min(1.0, max(0.0, self.n_elec / max(1, self.n_qubits)))
            else:
                f = 0.0
            C_hat = 4.0 * f * (1.0 - f)  # in [0,1]; peaks at half-filling
            L_default = 1 + math.ceil(3.0 * C_hat)
            self.L: int = int(min(6, max(1, L_default)))
        else:
            self.L = int(max(1, L))

        # Build correlation graph and color classes
        self._weights: np.ndarray = self._build_weights(weight_matrix)
        self.edge_classes: List[List[Tuple[int, int]]] = self._build_edge_classes()

        # Determine edges used per layer (sum of first K classes by default, with optional alternation)
        if self.mode == "MST":
            used_classes_per_layer = 1
        else:
            used_classes_per_layer = min(self.K, len(self.edge_classes))

        self.edges_per_layer: int = 0
        if len(self.edge_classes) > 0:
            # For counting, use the first used_classes_per_layer classes
            self.edges_per_layer = sum(len(self.edge_classes[i]) for i in range(min(used_classes_per_layer, len(self.edge_classes))))

        # Total parameters per layer
        self.params_per_layer: int = self.edges_per_layer + (self.n_qubits if self.include_phase_layer else 0)

        # Total number of trainable parameters
        self.n_params = self.L * self.params_per_layer if self.params_per_layer > 0 else (self.L * (self.n_qubits if self.include_phase_layer else 0))

    def _build_weights(self, weight_matrix: Optional[np.ndarray]) -> np.ndarray:
        """Build or validate an NxN symmetric weight matrix guiding edge selection.

        If no matrix is provided, use a distance-based heuristic w_{pq} = 1 / (1 + |p-q|), p != q, else 0.
        """
        N = self.n_qubits
        if N <= 1:
            return np.zeros((N, N), dtype=float)

        if weight_matrix is not None:
            W = np.array(weight_matrix, dtype=float)
            if W.shape != (N, N):
                # Resize or ignore malformed input
                W = np.zeros((N, N), dtype=float)
            # Symmetrize and zero diagonal
            W = 0.5 * (W + W.T)
            np.fill_diagonal(W, 0.0)
            return W

        # Heuristic: nearer indices get higher weights
        W = np.zeros((N, N), dtype=float)
        for p in range(N):
            for q in range(p + 1, N):
                W[p, q] = 1.0 / (1.0 + abs(p - q))
                W[q, p] = W[p, q]
        return W

    def _mst_edges(self, W: np.ndarray) -> List[Tuple[int, int]]:
        """Maximum-weight spanning tree via Prim's algorithm.
        Returns list of edges (u, v) with u < v.
        """
        N = W.shape[0]
        if N <= 1:
            return []
        in_tree = [False] * N
        in_tree[0] = True
        edges: List[Tuple[int, int]] = []
        # At each step, pick max-weight edge crossing the cut
        for _ in range(N - 1):
            best_u, best_v, best_w = -1, -1, -np.inf
            for u in range(N):
                if not in_tree[u]:
                    continue
                for v in range(N):
                    if in_tree[v]:
                        continue
                    w = W[u, v]
                    if w > best_w:
                        best_w, best_u, best_v = w, u, v
            if best_u == -1:
                break
            in_tree[best_v] = True
            u, v = (best_u, best_v) if best_u < best_v else (best_v, best_u)
            edges.append((u, v))
        return edges

    def _topk_edges(self, W: np.ndarray, M: int) -> List[Tuple[int, int]]:
        """Select top-M edges by weight (i < j)."""
        N = W.shape[0]
        pairs: List[Tuple[float, int, int]] = []
        for i in range(N):
            for j in range(i + 1, N):
                w = W[i, j]
                if w > 0.0:
                    pairs.append((w, i, j))
        pairs.sort(key=lambda x: x[0], reverse=True)
        M = int(max(0, min(M, len(pairs))))
        return [(i, j) for (_, i, j) in pairs[:M]]

    def _greedy_edge_coloring(self, edges: List[Tuple[int, int]], N: int) -> List[List[Tuple[int, int]]]:
        """Greedy edge coloring: assign each edge the smallest color not used at its endpoints.
        Returns a list of color classes, each a list of edges.
        """
        if not edges:
            return []
        # Order edges (optional: by decreasing degree/weight); here keep given order
        color_classes: List[List[Tuple[int, int]]] = []
        # For each color, track vertex usage
        used_at_vertex: List[set] = []

        for (u, v) in edges:
            # Find smallest color not used at u or v
            color = None
            for c in range(len(color_classes)):
                if (u not in used_at_vertex[c]) and (v not in used_at_vertex[c]):
                    color = c
                    break
            if color is None:
                # Create new color class
                color = len(color_classes)
                color_classes.append([])
                used_at_vertex.append(set())
            color_classes[color].append((u, v))
            used_at_vertex[color].add(u)
            used_at_vertex[color].add(v)
        return color_classes

    def _build_edge_classes(self) -> List[List[Tuple[int, int]]]:
        """Construct edge classes according to mode and weights."""
        N = self.n_qubits
        if N <= 1:
            return []
        W = self._weights

        if self.mode == "MST":
            # If weights are all equal or zero, Prim reduces to an arbitrary tree; acceptable default
            mst = self._mst_edges(W)
            return [mst]  # single color class

        # TopKColor mode
        M = int(max(1, round(self.alpha * N)))
        candidate_edges = self._topk_edges(W, M)
        # If no positive-weight edges, fall back to nearest-neighbor chain
        if not candidate_edges:
            candidate_edges = [(i, i + 1) for i in range(N - 1)]
        color_classes = self._greedy_edge_coloring(candidate_edges, N)
        return color_classes

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the CoGEA ansatz.

        Args:
            params (qml.numpy.ndarray): Flat vector of length n_params. Index directly, do not reassign.
        """
        N = self.n_qubits
        if N == 0:
            return

        # Prepare Hartree–Fock reference: fill lowest spin-orbitals
        occ = [1] * int(min(self.n_elec, N)) + [0] * int(max(0, N - min(self.n_elec, N)))
        qml.BasisState(state=occ, wires=list(range(N)))

        if self.params_per_layer == 0:
            return

        p_idx = 0
        num_classes_total = len(self.edge_classes)

        for layer in range(self.L):
            # Determine which color classes are applied this layer
            if self.mode == "MST":
                classes_this_layer = [0] if num_classes_total > 0 else []
            else:
                if num_classes_total == 0:
                    classes_this_layer = []
                else:
                    if self.color_alternation:
                        # Rotate starting class by layer index
                        order = list(range(num_classes_total))
                        shift = layer % num_classes_total
                        order = order[shift:] + order[:shift]
                    else:
                        order = list(range(num_classes_total))
                    classes_this_layer = order[: min(self.K, num_classes_total)]

            # Exchange blocks (XY rotations) per selected class
            for c in classes_this_layer:
                for (u, v) in self.edge_classes[c]:
                    theta = params[p_idx]
                    p_idx += 1
                    # IsingXY(phi) = exp(i * phi/4 * (XX + YY))
                    # We want exp(-i * theta/2 * (XX + YY)) => phi = -2*theta
                    qml.IsingXY(phi=-2.0 * theta, wires=(u, v))

            # Onsite phase layer
            if self.include_phase_layer:
                for w in range(N):
                    phi = params[p_idx]
                    p_idx += 1
                    qml.RZ(phi=phi, wires=w)

        # Sanity (not a measurement): ensure all parameters consumed if shapes matched
        # No return; expectation measured externally
