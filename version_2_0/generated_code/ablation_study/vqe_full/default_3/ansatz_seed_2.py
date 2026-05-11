from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import math
import numpy as np


class JECL(BaseVQEAnsatz):
    """Jastrow–Exchange Compound Layers (JECL).

    Layer structure per L:
      - Jastrow ZZ phases on screened pair set P: exp(-i * alpha_ij * Z_i Z_j)
      - Exchange XY rotations on sparsified set Q: exp(-i * beta_kl/2 * (X_k X_l + Y_k Y_l))
      - Optional per-qubit phases RZ(gamma_i)

    Pair screening uses a score matrix; if not provided, a distance-based heuristic is used.

    Args:
        device: Backend device wrapper.
        hamiltonian: Molecular Hamiltonian (use only get_* methods).
        alpha_J: ZZ pair budget factor; selects M_J = floor(alpha_J * N) pairs. Default 1.0.
        alpha_X: XY pair budget factor when xy_mode='TopKColor'; M_X = floor(alpha_X * N). Default 1.0.
        eta: Mix factor for local-bias in default scores. Default 0.2.
        L: Number of layers. If None, set via filling heuristic to 2 or 3. Default None.
        include_phase_layer: Include final RZ per qubit in each layer. Default True.
        score_matrix: Optional (N x N) symmetric scores guiding screening; diagonal ignored.
        xy_mode: 'MST' (default) for minimal XY set (|Q|=N-1), or 'TopKColor' for denser set.
        K_J: If not None, limit ZZ to first K_J edge-color classes per layer. Default None (use all).
        K_X: If not None, limit XY to first K_X edge-color classes per layer. Default None (use all).
        color_alternation: Rotate color-class order across layers to diversify routing. Default True.
        knee_ratio_tol: Optional elbow detection for trimming top-M lists; if None, disabled. Default 0.5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        alpha_J: float = 1.0,
        alpha_X: float = 1.0,
        eta: float = 0.2,
        L: Optional[int] = None,
        include_phase_layer: bool = True,
        score_matrix: Optional[np.ndarray] = None,
        xy_mode: str = "MST",
        K_J: Optional[int] = None,
        K_X: Optional[int] = None,
        color_alternation: bool = True,
        knee_ratio_tol: Optional[float] = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_active_elec = self.hamiltonian.get_active_electrons()
        n_total_elec = self.hamiltonian.get_electrons()
        ne = n_active_elec if n_active_elec is not None and n_active_elec > 0 else n_total_elec
        self.n_elec: int = int(ne) if ne is not None else 0
        self.n_elec = int(max(0, min(self.n_elec, self.n_qubits)))

        # Hyperparameters
        self.alpha_J: float = float(alpha_J)
        self.alpha_X: float = float(alpha_X)
        self.eta: float = float(eta)
        self.include_phase_layer: bool = bool(include_phase_layer)
        self.xy_mode: str = xy_mode if xy_mode in {"MST", "TopKColor"} else "MST"
        self.K_J: Optional[int] = int(K_J) if K_J is not None and K_J > 0 else None
        self.K_X: Optional[int] = int(K_X) if K_X is not None and K_X > 0 else None
        self.color_alternation: bool = bool(color_alternation)
        self.knee_ratio_tol: Optional[float] = float(knee_ratio_tol) if knee_ratio_tol is not None else None

        # Default L via filling heuristic (2 or 3 typical)
        if L is None:
            if self.n_qubits > 0:
                f = self.n_elec / max(1, self.n_qubits)
            else:
                f = 0.0
            # More layers near half filling
            self.L: int = 3 if 0.35 <= f <= 0.65 else 2
        else:
            self.L = int(max(1, L))

        # Build pair scores (symmetric, zero diagonal)
        self._scores: np.ndarray = self._build_scores(score_matrix)

        # Screen ZZ pairs P and color them
        self.zz_classes: List[List[Tuple[int, int]]] = self._build_zz_classes()
        # Screen XY pairs Q (MST or TopK) and color them
        self.xy_classes: List[List[Tuple[int, int]]] = self._build_xy_classes()

        # Determine how many classes are used per layer
        self.num_zz_classes: int = len(self.zz_classes)
        self.num_xy_classes: int = len(self.xy_classes)
        self.used_zz_classes: int = self.num_zz_classes if self.K_J is None else min(self.K_J, self.num_zz_classes)
        self.used_xy_classes: int = self.num_xy_classes if self.K_X is None else min(self.K_X, self.num_xy_classes)

        # Count parameters per layer
        self.edges_per_layer_zz: int = sum(len(self.zz_classes[i]) for i in range(self.used_zz_classes)) if self.num_zz_classes > 0 else 0
        self.edges_per_layer_xy: int = sum(len(self.xy_classes[i]) for i in range(self.used_xy_classes)) if self.num_xy_classes > 0 else 0
        self.params_per_layer: int = self.edges_per_layer_zz + self.edges_per_layer_xy + (self.n_qubits if self.include_phase_layer else 0)

        # Total parameters
        self.n_params = self.L * self.params_per_layer

    def _build_scores(self, score_matrix: Optional[np.ndarray]) -> np.ndarray:
        """Construct an (N x N) symmetric score matrix for pair screening.

        If not provided, use a distance-based heuristic with a local bias:
          s_ij = 1/(1 + |i-j|) + eta * 1_{|i-j|=1}
        """
        N = self.n_qubits
        S = np.zeros((N, N), dtype=float)
        if N <= 1:
            return S
        if score_matrix is not None:
            A = np.array(score_matrix, dtype=float)
            if A.shape != (N, N):
                # Malformed input: ignore and fallback
                A = None
            if A is not None:
                A = 0.5 * (A + A.T)
                np.fill_diagonal(A, 0.0)
                return A
        # Default heuristic
        for i in range(N):
            for j in range(i + 1, N):
                base = 1.0 / (1.0 + abs(i - j))
                local = 1.0 if abs(i - j) == 1 else 0.0
                s = base + self.eta * local
                S[i, j] = s
                S[j, i] = s
        np.fill_diagonal(S, 0.0)
        return S

    def _pairs_sorted(self, S: np.ndarray) -> List[Tuple[float, int, int]]:
        N = S.shape[0]
        pairs: List[Tuple[float, int, int]] = []
        for i in range(N):
            for j in range(i + 1, N):
                w = float(S[i, j])
                if w > 0.0:
                    pairs.append((w, i, j))
        pairs.sort(key=lambda x: x[0], reverse=True)
        return pairs

    def _apply_knee(self, pairs: List[Tuple[float, int, int]], M: int) -> List[Tuple[int, int]]:
        if not pairs or M <= 0:
            return []
        K = min(M, len(pairs))
        if self.knee_ratio_tol is not None and K >= 2:
            # Find earliest sharp drop in weights within top-M
            K_eff = K
            for idx in range(K - 1):
                w_cur = pairs[idx][0]
                w_nxt = pairs[idx + 1][0]
                if w_cur > 0.0 and (w_nxt / w_cur) < self.knee_ratio_tol:
                    K_eff = idx + 1
                    break
            K = max(1, K_eff)
        return [(i, j) for (_, i, j) in pairs[:K]]

    def _greedy_edge_coloring(self, edges: List[Tuple[int, int]], N: int) -> List[List[Tuple[int, int]]]:
        if not edges:
            return []
        color_classes: List[List[Tuple[int, int]]] = []
        used_at_vertex: List[set] = []
        for (u, v) in edges:
            assigned = False
            for c in range(len(color_classes)):
                if (u not in used_at_vertex[c]) and (v not in used_at_vertex[c]):
                    color_classes[c].append((u, v))
                    used_at_vertex[c].add(u)
                    used_at_vertex[c].add(v)
                    assigned = True
                    break
            if not assigned:
                color_classes.append([(u, v)])
                used_at_vertex.append({u, v})
        return color_classes

    def _mst_edges(self, S: np.ndarray) -> List[Tuple[int, int]]:
        N = S.shape[0]
        if N <= 1:
            return []
        in_tree = [False] * N
        in_tree[0] = True
        edges: List[Tuple[int, int]] = []
        for _ in range(N - 1):
            best_u, best_v, best_w = -1, -1, -np.inf
            for u in range(N):
                if not in_tree[u]:
                    continue
                for v in range(N):
                    if in_tree[v]:
                        continue
                    w = S[u, v]
                    if w > best_w:
                        best_w, best_u, best_v = w, u, v
            if best_u == -1:
                break
            in_tree[best_v] = True
            u, v = (best_u, best_v) if best_u < best_v else (best_v, best_u)
            edges.append((u, v))
        return edges

    def _build_zz_classes(self) -> List[List[Tuple[int, int]]]:
        N = self.n_qubits
        if N <= 1:
            return []
        pairs_sorted = self._pairs_sorted(self._scores)
        M_J = int(max(1, round(self.alpha_J * N)))
        M_J = min(M_J, len(pairs_sorted))
        top_edges = self._apply_knee(pairs_sorted, M_J)
        if not top_edges:
            # Fallback to chain
            top_edges = [(i, i + 1) for i in range(N - 1)]
        return self._greedy_edge_coloring(top_edges, N)

    def _build_xy_classes(self) -> List[List[Tuple[int, int]]]:
        N = self.n_qubits
        if N <= 1:
            return []
        if self.xy_mode == "MST":
            edges = self._mst_edges(self._scores)
            if not edges:
                edges = [(i, i + 1) for i in range(N - 1)]
            return self._greedy_edge_coloring(edges, N)
        # TopKColor
        pairs_sorted = self._pairs_sorted(self._scores)
        M_X = int(max(1, round(self.alpha_X * N)))
        M_X = min(M_X, len(pairs_sorted))
        top_edges = self._apply_knee(pairs_sorted, M_X)
        if not top_edges:
            top_edges = [(i, i + 1) for i in range(N - 1)]
        return self._greedy_edge_coloring(top_edges, N)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the JECL ansatz circuit.

        Params are provided as a flat array of length n_params. They are consumed in the order:
            for each layer:
              - ZZ edges (by selected color classes)
              - XY edges (by selected color classes)
              - per-qubit RZ phases (if enabled)
        """
        N = self.n_qubits
        if N == 0:
            return

        # Prepare Hartree–Fock reference state (fill lowest spin-orbitals)
        occ = [1] * int(min(self.n_elec, N)) + [0] * int(max(0, N - min(self.n_elec, N)))
        qml.BasisState(state=occ, wires=list(range(N)))

        if self.params_per_layer == 0:
            return

        p_idx = 0
        for layer in range(self.L):
            # Determine ZZ class order for this layer
            zz_indices = list(range(self.num_zz_classes))
            if self.color_alternation and self.num_zz_classes > 0:
                shift = layer % self.num_zz_classes
                zz_indices = zz_indices[shift:] + zz_indices[:shift]
            zz_indices = zz_indices[: self.used_zz_classes]

            # Jastrow ZZ sub-block: IsingZZ(phi = 2 * alpha)
            for c in zz_indices:
                for (i, j) in self.zz_classes[c]:
                    alpha = params[p_idx]
                    p_idx += 1
                    qml.IsingZZ(phi=2.0 * alpha, wires=(i, j))

            # Determine XY class order for this layer
            xy_indices = list(range(self.num_xy_classes))
            if self.color_alternation and self.num_xy_classes > 0:
                shift = layer % self.num_xy_classes
                xy_indices = xy_indices[shift:] + xy_indices[:shift]
            xy_indices = xy_indices[: self.used_xy_classes]

            # Exchange XY sub-block: IsingXY(phi = -2 * beta)
            for c in xy_indices:
                for (i, j) in self.xy_classes[c]:
                    beta = params[p_idx]
                    p_idx += 1
                    qml.IsingXY(phi=-2.0 * beta, wires=(i, j))

            # Per-qubit phase layer
            if self.include_phase_layer:
                for w in range(N):
                    gamma = params[p_idx]
                    p_idx += 1
                    qml.RZ(phi=gamma, wires=w)
        # No return; measurements handled externally
