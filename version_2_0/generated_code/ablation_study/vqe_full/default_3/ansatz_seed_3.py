from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import numpy as np
import math


class FGTE(BaseVQEAnsatz):
    """Fragmented Gaussian + Tree Entangler (FGTE).

    Two-stage layer: intra-fragment brickwork XY rotations + inter-fragment tree entanglers on boundary orbitals.

    Args:
        device: Backend device wrapper.
        hamiltonian: Molecular Hamiltonian (use only get_* methods).
        fragment_size: Target fragment size (3–8 reasonable). Default 4.
        boundary_size: Number of boundary orbitals per fragment used per tree edge (B). Default 2.
        L: Number of layers. If None, auto-select from intra/inter coupling ratio if weight_matrix provided; else 3.
        include_local_rz: Include per-qubit RZ phases each layer. Default True.
        inter_gate_type: One of {'XY','ZZ','Both'}. Default 'XY'.
        weight_matrix: Optional (N x N) symmetric matrix guiding fragmentation and boundary selection. Diagonal ignored.
        alt_tree_levels: If True, rotate the order of tree edges across layers (helps diversity). Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        fragment_size: int = 4,
        boundary_size: int = 2,
        L: Optional[int] = None,
        include_local_rz: bool = True,
        inter_gate_type: str = "XY",
        weight_matrix: Optional[np.ndarray] = None,
        alt_tree_levels: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_active_elec = self.hamiltonian.get_active_electrons()
        n_total_elec = self.hamiltonian.get_electrons()
        ne = n_active_elec if n_active_elec is not None and n_active_elec > 0 else n_total_elec
        self.n_elec: int = int(ne) if ne is not None else 0
        self.n_elec = int(max(0, min(self.n_elec, self.n_qubits)))

        # Hyperparameters
        self.fragment_size: int = max(2, int(fragment_size))
        self.boundary_size: int = max(1, int(boundary_size))
        self.include_local_rz: bool = bool(include_local_rz)
        self.inter_gate_type: str = inter_gate_type if inter_gate_type in {"XY", "ZZ", "Both"} else "XY"
        self.alt_tree_levels: bool = bool(alt_tree_levels)

        # Prepare guiding weights if provided
        self._W: Optional[np.ndarray] = None
        if weight_matrix is not None:
            W = np.array(weight_matrix, dtype=float)
            if W.shape == (self.n_qubits, self.n_qubits):
                W = 0.5 * (W + W.T)
                np.fill_diagonal(W, 0.0)
                self._W = W

        # Build fragments (list of lists of wire indices)
        self.fragments: List[List[int]] = self._build_fragments()
        self.F: int = len(self.fragments)

        # Build a balanced binary tree over fragments (edges between fragment indices)
        self.tree_edges: List[Tuple[int, int]] = self._build_balanced_tree(self.F)

        # Precompute intra-fragment brickwork pairs per fragment
        self.intra_pairs: List[List[Tuple[int, int]]] = [self._brickwork_pairs(frag) for frag in self.fragments]

        # Precompute boundary pairs for each tree edge
        self.boundary_pairs_per_edge: List[List[Tuple[int, int]]] = []
        for (fu, fv) in self.tree_edges:
            pairs = self._select_boundary_pairs(self.fragments[fu], self.fragments[fv], self.boundary_size)
            self.boundary_pairs_per_edge.append(pairs)

        # Auto layer count
        if L is None:
            if self._W is not None and self.F > 0:
                intra_w = 0.0
                inter_w = 0.0
                for frag in self.fragments:
                    for i_idx in range(len(frag)):
                        for j_idx in range(i_idx + 1, len(frag)):
                            i, j = frag[i_idx], frag[j_idx]
                            intra_w += abs(self._W[i, j])
                # sum over fragment pairs (avoid double-count)
                for ei, (fu, fv) in enumerate(self.tree_edges):
                    for (p, q) in self.boundary_pairs_per_edge[ei]:
                        inter_w += abs(self._W[p, q])
                R = inter_w / (inter_w + intra_w + 1e-12)
                self.L: int = 2 + (1 if R > 0.4 else 0)
                self.L = int(min(4, max(2, self.L)))
            else:
                self.L = 3
        else:
            self.L = int(max(1, L))

        # Count parameters per layer
        intra_params_per_layer = sum(len(pairs) for pairs in self.intra_pairs)
        inter_pairs_per_layer = sum(len(pairs) for pairs in self.boundary_pairs_per_edge)
        inter_params_per_pair = 2 if self.inter_gate_type == "Both" else 1
        inter_params_per_layer = inter_pairs_per_layer * inter_params_per_pair
        rz_params_per_layer = self.n_qubits if self.include_local_rz else 0

        self.params_per_layer: int = intra_params_per_layer + inter_params_per_layer + rz_params_per_layer
        self.n_params = self.L * self.params_per_layer

    def _build_fragments(self) -> List[List[int]]:
        N = self.n_qubits
        if N <= 0:
            return []
        order = list(range(N))
        if self._W is not None and N > 1:
            # Greedy seriation: start at node of max degree, then add the node most connected to the last
            deg = np.sum(self._W, axis=1)
            start = int(np.argmax(deg))
            remaining = set(range(N))
            seq = [start]
            remaining.remove(start)
            last = start
            while remaining:
                # pick node with max weight to last
                nxt = max(remaining, key=lambda v: self._W[last, v])
                seq.append(nxt)
                remaining.remove(nxt)
                last = nxt
            order = seq
        # Partition contiguous in the derived order
        fragments: List[List[int]] = []
        f = max(2, int(self.fragment_size))
        for k in range(0, N, f):
            fragments.append(order[k : min(k + f, N)])
        return fragments

    def _build_balanced_tree(self, F: int) -> List[Tuple[int, int]]:
        # Returns edges between fragment indices forming a balanced binary tree (F-1 edges)
        edges: List[Tuple[int, int]] = []
        if F <= 1:
            return edges

        def connect_range(l: int, r: int) -> int:
            # returns representative fragment index of the subtree [l, r) and appends edges
            if r - l == 1:
                return l
            m = (l + r) // 2
            left_rep = connect_range(l, m)
            right_rep = connect_range(m, r)
            edges.append((left_rep, right_rep))
            return left_rep

        connect_range(0, F)
        return edges

    def _brickwork_pairs(self, frag: List[int]) -> List[Tuple[int, int]]:
        # Two sublayers: even and odd couplings -> total len = len(frag)-1
        pairs: List[Tuple[int, int]] = []
        s = len(frag)
        if s <= 1:
            return pairs
        # even
        for a in range(0, s - 1, 2):
            pairs.append((frag[a], frag[a + 1]))
        # odd
        for a in range(1, s - 1, 2):
            pairs.append((frag[a], frag[a + 1]))
        return pairs

    def _select_boundary_pairs(self, frag_u: List[int], frag_v: List[int], B: int) -> List[Tuple[int, int]]:
        if not frag_u or not frag_v:
            return []
        Bu = min(B, len(frag_u))
        Bv = min(B, len(frag_v))
        if self._W is None:
            # Simple zipped selection
            usel = frag_u[:Bu]
            vsel = frag_v[:Bv]
            k = min(len(usel), len(vsel))
            return [(usel[i], vsel[i]) for i in range(k)]
        # Use weights to pick up to B non-overlapping pairs with largest inter weight
        pairs_all: List[Tuple[float, int, int]] = []
        for i in frag_u:
            for j in frag_v:
                w = float(abs(self._W[i, j]))
                if w > 0.0:
                    pairs_all.append((w, i, j))
        pairs_all.sort(key=lambda x: x[0], reverse=True)
        used_u = set()
        used_v = set()
        selected: List[Tuple[int, int]] = []
        for (_, i, j) in pairs_all:
            if len(selected) >= min(Bu, Bv):
                break
            if i in used_u or j in used_v:
                continue
            used_u.add(i)
            used_v.add(j)
            selected.append((i, j))
        if not selected:
            # Fallback to zipped if weights are all zero
            usel = frag_u[:Bu]
            vsel = frag_v[:Bv]
            k = min(len(usel), len(vsel))
            selected = [(usel[i], vsel[i]) for i in range(k)]
        return selected

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """FGTE circuit definition.

        Parameter ordering per layer:
          - Intra-fragment XY angles (brickwork across all fragments, in fragment order)
          - Inter-fragment tree boundary pairs: for each tree edge, boundary pairs in order
              * If inter_gate_type == 'XY' -> one angle per pair
              * If 'ZZ' -> one angle per pair
              * If 'Both' -> XY angle then ZZ angle per pair
          - Optional per-qubit RZ (if include_local_rz)
        """
        N = self.n_qubits
        if N == 0:
            return

        # Hartree–Fock reference (fill the lowest spin-orbitals)
        occ = [1] * int(min(self.n_elec, N)) + [0] * int(max(0, N - min(self.n_elec, N)))
        qml.BasisState(state=occ, wires=list(range(N)))

        if self.params_per_layer == 0:
            return

        p_idx = 0
        E = len(self.tree_edges)

        for layer in range(self.L):
            # Intra-fragment Gaussian (XY) rotors
            for pairs in self.intra_pairs:
                for (i, j) in pairs:
                    kappa = params[p_idx]
                    p_idx += 1
                    qml.IsingXY(phi=-2.0 * kappa, wires=(i, j))

            # Determine tree edge order for this layer (optional alternation)
            edge_indices = list(range(E))
            if self.alt_tree_levels and E > 0:
                sh = layer % max(1, E)
                edge_indices = edge_indices[sh:] + edge_indices[:sh]

            # Inter-fragment entanglers on boundary pairs
            for ei in edge_indices:
                pairs = self.boundary_pairs_per_edge[ei]
                for (p, q) in pairs:
                    if self.inter_gate_type in {"XY", "Both"}:
                        lam = params[p_idx]
                        p_idx += 1
                        qml.IsingXY(phi=-2.0 * lam, wires=(p, q))
                    if self.inter_gate_type in {"ZZ", "Both"}:
                        chi = params[p_idx]
                        p_idx += 1
                        qml.IsingZZ(phi=2.0 * chi, wires=(p, q))

            # Optional local phases
            if self.include_local_rz:
                for w in range(N):
                    phi = params[p_idx]
                    p_idx += 1
                    qml.RZ(phi=phi, wires=w)
        # End circuit; measurements handled externally
