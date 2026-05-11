from typing import cast, List, Tuple, Optional, Dict, Set

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GCFEAAnsatz(BaseVQEAnsatz):
    """GC-FEA: Graph-Convolutional Filtered Entangler Ansatz

    Per layer structure:
      - For each active edge bin (by magnitude and optional distance):
          * Weighted IsingXY exchanges with shared angle per bin
          * Weighted IsingZZ Jastrow phases with shared angle per bin
      - Node phases: shared per node-degree class, optionally scaled by normalized degree

    Edge weights and bins are derived from surrogate metrics (active-index distance and
    Fermi proximity) to remain integral-free while preserving chemical locality.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 3
        B (int, optional): magnitude bins (quantile-based). Default: 4
        D (int, optional): distance bins (quantile-based). Default: 1 (disabled)
        C (int, optional): node-degree classes (quantile-based). Default: 2
        xi (float, optional): length scale for distance-based edge weight exp(-d/xi). Default: 2.5
        beta_blend (float, optional): small blend factor to boost edges near Fermi boundary. Default: 0.05
        zeta (float, optional): Fermi proximity length scale. Default: 1.5
        active_space (Optional[List[int]], optional): active spin-orbital wires; None -> all. Default: None
        split_spin (bool, optional): restrict edges to same-spin (even-even, odd-odd). Default: True
        enable_node_phases (bool, optional): include per-class RZ node phases. Default: True
        scale_node_by_degree (bool, optional): scale RZ by normalized node degree. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        B: int = 4,
        D: int = 1,
        C: int = 2,
        xi: float = 2.5,
        beta_blend: float = 0.05,
        zeta: float = 1.5,
        active_space: Optional[List[int]] = None,
        split_spin: bool = True,
        enable_node_phases: bool = True,
        scale_node_by_degree: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.B: int = max(1, int(B))
        self.D: int = max(1, int(D))
        self.C: int = max(1, int(C))
        self.xi: float = max(1e-6, float(xi))
        self.beta_blend: float = float(beta_blend)
        self.zeta: float = max(1e-6, float(zeta))
        self.split_spin: bool = bool(split_spin)
        self.enable_node_phases: bool = bool(enable_node_phases)
        self.scale_node_by_degree: bool = bool(scale_node_by_degree)

        # Active space (default: all wires)
        if active_space is None:
            self.active_wires: List[int] = list(range(self.n_qubits))
        else:
            filt = [int(i) for i in active_space if 0 <= int(i) < self.n_qubits]
            self.active_wires = sorted(list(dict.fromkeys(filt)))
            if len(self.active_wires) == 0:
                self.active_wires = list(range(self.n_qubits))
        self.n_active: int = len(self.active_wires)
        self._pos_in_active: Dict[int, int] = {w: i for i, w in enumerate(self.active_wires)}

        # HF reference occupancy: first n_electrons are occupied
        self.n_occ_spin: int = max(0, min(self.n_electrons, self.n_qubits))

        # Build graph, bins, schedules, and node classes
        (
            self.bin_keys,
            self.bin_edges,
            self.bin_weights,
            self.bin_sublayers,
            self.node_class_of,
            self.node_degree_norm,
            self.C_eff,
        ) = self._build_graph_and_bins()

        # Parameter counting per layer: 2 per active bin (alpha, beta) + C_eff gammas if enabled
        self.n_active_bins: int = len(self.bin_keys)
        self.n_params_per_layer: int = 2 * self.n_active_bins
        if self.enable_node_phases:
            self.n_params_per_layer += self.C_eff
        self.n_params: int = self.L * self.n_params_per_layer

    # -------------------------- helpers --------------------------
    def _sectorize(self) -> List[List[int]]:
        if not self.split_spin:
            return [self.active_wires]
        even = [w for w in self.active_wires if (w % 2) == 0]
        odd = [w for w in self.active_wires if (w % 2) == 1]
        sectors: List[List[int]] = []
        if len(even) > 0:
            sectors.append(even)
        if len(odd) > 0:
            sectors.append(odd)
        return sectors if len(sectors) > 0 else [self.active_wires]

    def _edge_weight(self, p: int, q: int) -> float:
        # Distance-based kernel
        dp = self._pos_in_active[p]
        dq = self._pos_in_active[q]
        d = abs(dp - dq)
        w = math.exp(-float(d) / self.xi)
        # Fermi proximity boost (proxy for one-body blend)
        fermi = max(0.0, float(self.n_occ_spin - 1))
        fp = math.exp(-abs(dp - fermi) / self.zeta)
        fq = math.exp(-abs(dq - fermi) / self.zeta)
        w *= (1.0 + self.beta_blend * 0.5 * (fp + fq))
        return float(w)

    def _assign_bins_by_rank(self, values: List[float], B: int) -> List[int]:
        if len(values) == 0:
            return []
        order = sorted(range(len(values)), key=lambda i: values[i])
        bins = [0] * len(values)
        m = len(values)
        for rank, idx in enumerate(order):
            b = int((rank * B) // m)
            if b >= B:
                b = B - 1
            bins[idx] = b
        return bins

    def _build_matchings(self, edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        remaining = list(edges)
        matchings: List[List[Tuple[int, int]]] = []
        while remaining:
            used: Set[int] = set()
            layer: List[Tuple[int, int]] = []
            next_remaining: List[Tuple[int, int]] = []
            for (u, v) in remaining:
                if (u not in used) and (v not in used):
                    layer.append((u, v))
                    used.add(u)
                    used.add(v)
                else:
                    next_remaining.append((u, v))
            if len(layer) > 0:
                matchings.append(layer)
            remaining = next_remaining
        return matchings

    def _build_graph_and_bins(
        self,
    ) -> Tuple[
        List[Tuple[int, int]],
        Dict[Tuple[int, int], List[Tuple[int, int]]],
        Dict[Tuple[int, int], Dict[Tuple[int, int], float]],
        Dict[Tuple[int, int], List[List[Tuple[int, int]]]],
        Dict[int, int],
        Dict[int, float],
        int,
    ]:
        # Gather candidate edges within sectors
        all_edges: List[Tuple[int, int]] = []
        all_weights: List[float] = []
        all_dists: List[int] = []
        for sector in self._sectorize():
            m = len(sector)
            for i in range(m):
                p = sector[i]
                for j in range(i + 1, m):
                    q = sector[j]
                    w = self._edge_weight(p, q)
                    all_edges.append((p, q))
                    all_weights.append(w)
                    all_dists.append(abs(self._pos_in_active[p] - self._pos_in_active[q]))

        # If no edges, still build trivial node classes
        if len(all_edges) == 0:
            node_degree = {w: 0.0 for w in self.active_wires}
            deg_vals = list(node_degree.values())
            deg_norm = {w: 0.0 for w in self.active_wires}
            node_classes, C_eff = self._node_classes_from_degrees(node_degree)
            return (
                [],
                {},
                {},
                {},
                node_classes,
                deg_norm,
                C_eff,
            )

        # Magnitude binning by rank (quantile-like)
        mag_bins = self._assign_bins_by_rank(all_weights, max(1, self.B))

        # Distance binning by rank over distances if D>1
        if self.D > 1:
            dist_bins = self._assign_bins_by_rank([float(d) for d in all_dists], self.D)
        else:
            dist_bins = [0] * len(all_edges)

        # Group edges by (b_mag, b_dist)
        bin_edges: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for idx, e in enumerate(all_edges):
            key = (mag_bins[idx], dist_bins[idx])
            bin_edges.setdefault(key, []).append(e)

        # Normalize weights within each bin
        bin_weights: Dict[Tuple[int, int], Dict[Tuple[int, int], float]] = {}
        for key, edges in bin_edges.items():
            wmap: Dict[Tuple[int, int], float] = {}
            wmax = 0.0
            for e in edges:
                w = all_weights[all_edges.index(e)]  # safe since edges unique by construction
                if w > wmax:
                    wmax = w
                wmap[e] = w
            if wmax <= 0.0:
                wmax = 1.0
            for e in list(wmap.keys()):
                wmap[e] = float(wmap[e] / wmax)
            bin_weights[key] = wmap

        # Build matchings per bin
        bin_sublayers: Dict[Tuple[int, int], List[List[Tuple[int, int]]]] = {}
        for key, edges in bin_edges.items():
            bin_sublayers[key] = self._build_matchings(edges)

        # Order bin keys deterministically: by mag bin then dist bin
        bin_keys: List[Tuple[int, int]] = sorted(list(bin_edges.keys()), key=lambda t: (t[0], t[1]))

        # Node degrees (weighted) and classes
        node_degree: Dict[int, float] = {w: 0.0 for w in self.active_wires}
        for edges in bin_edges.values():
            for (p, q) in edges:
                # Use globally normalized weight for degree accumulation
                w = all_weights[all_edges.index((p, q))]
                node_degree[p] += w
                node_degree[q] += w
        # Normalize degrees to [0,1]
        dmax = max(node_degree.values()) if len(node_degree) > 0 else 1.0
        if dmax <= 0.0:
            dmax = 1.0
        node_degree_norm: Dict[int, float] = {w: float(node_degree[w] / dmax) for w in node_degree}
        node_class_of, C_eff = self._node_classes_from_degrees(node_degree)

        return (
            bin_keys,
            bin_edges,
            bin_weights,
            bin_sublayers,
            node_class_of,
            node_degree_norm,
            C_eff,
        )

    def _node_classes_from_degrees(self, node_degree: Dict[int, float]) -> Tuple[Dict[int, int], int]:
        if len(node_degree) == 0:
            return {}, 0
        nodes = list(node_degree.keys())
        vals = [node_degree[n] for n in nodes]
        order = sorted(range(len(nodes)), key=lambda i: vals[i])
        classes = {n: 0 for n in nodes}
        C_eff = min(self.C, len(nodes))
        for rank, idx in enumerate(order):
            c = int((rank * C_eff) // len(nodes))
            if c >= C_eff:
                c = C_eff - 1
            classes[nodes[idx]] = c
        return classes, C_eff

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the GC-FEA circuit.

        Parameter order per layer:
          - For each active bin key in self.bin_keys:
              alpha_b (XY) then beta_b (ZZ)
          - Node phases: gamma_c for c=0..C_eff-1 (if enabled)
        """
        # Prepare HF reference |1..1 0..0|
        if self.n_qubits > 0:
            occ = [1 if i < self.n_occ_spin else 0 for i in range(self.n_qubits)]
            qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

        if self.n_active == 0:
            return

        idx = 0
        for _ in range(self.L):
            # Edge-binned entanglers
            for key in self.bin_keys:
                edges = self.bin_edges[key]
                wmap = self.bin_weights[key]
                sublayers = self.bin_sublayers[key]
                # Shared XY parameter for this bin
                alpha = params[idx]
                idx += 1
                for sub in sublayers:
                    for (p, q) in sub:
                        wtilde = wmap.get((p, q), 0.0)
                        if wtilde <= 0.0:
                            continue
                        qml.IsingXY(phi=-2.0 * alpha * wtilde, wires=(p, q))
                # Shared ZZ parameter for this bin
                beta = params[idx]
                idx += 1
                for sub in sublayers:
                    for (p, q) in sub:
                        wtilde = wmap.get((p, q), 0.0)
                        if wtilde <= 0.0:
                            continue
                        qml.IsingZZ(phi=beta * wtilde, wires=(p, q))

            # Node phases per degree class
            if self.enable_node_phases and self.C_eff > 0:
                gammas = []
                for _c in range(self.C_eff):
                    gammas.append(params[idx])
                    idx += 1
                for w in self.active_wires:
                    c = self.node_class_of.get(w, 0)
                    scale = self.node_degree_norm.get(w, 1.0) if self.scale_node_by_degree else 1.0
                    qml.RZ(phi=gammas[c] * scale, wires=w)
        # end circuit
