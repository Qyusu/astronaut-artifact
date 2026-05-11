from typing import cast, List, Tuple, Optional, Dict, Set

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class JBNCAnsatz(BaseVQEAnsatz):
    """JB-NC: Jastrow–Backflow Number-Conserving Ansatz.

    Per layer structure:
      1) Jastrow ZZ on sparse intra-spin edges with either per-edge params or bin-shared params scaled by edge weights.
      2) Backflow (number-conserving) IsingXY on sparse intra-spin pairs (brickwork schedule).
      3) Optional on-site RZ phases.

    Parameter order per layer:
      - If share_bins=True: [lambda_bin[0..B-1]]
        Else: [lambda_edge for each Jastrow edge in schedule order]
      - [theta_edge for each Backflow edge in schedule order]
      - Optional: [gamma_p for p in active_wires]

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 3
        k_J (int, optional): top-k Jastrow neighbors per node (intra-spin). Default: 3
        B (int, optional): number of Jastrow magnitude bins (if share_bins). Default: 3
        share_bins (bool, optional): share one parameter per bin and scale by edge weight. Default: True
        xi_J (float, optional): Jastrow weight length scale (in active-index distance). Default: 2.0
        k_B (int, optional): top-k Backflow neighbors per node (intra-spin). Default: 2
        xi_B (float, optional): Backflow neighbor scoring length scale. Default: 2.0
        active_space (Optional[List[int]], optional): list of active spin-orbital wires; if None, use all wires. Default: None
        split_spin (bool, optional): restrict interactions to same-spin wires (even-even, odd-odd). Default: True
        enable_onsite (bool, optional): include on-site RZ phases per active qubit. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        k_J: int = 3,
        B: int = 3,
        share_bins: bool = True,
        xi_J: float = 2.0,
        k_B: int = 2,
        xi_B: float = 2.0,
        active_space: Optional[List[int]] = None,
        split_spin: bool = True,
        enable_onsite: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.k_J: int = max(0, int(k_J))
        self.B: int = max(1, int(B))
        self.share_bins: bool = bool(share_bins)
        self.xi_J: float = max(1e-6, float(xi_J))
        self.k_B: int = max(0, int(k_B))
        self.xi_B: float = max(1e-6, float(xi_B))
        self.split_spin: bool = bool(split_spin)
        self.enable_onsite: bool = bool(enable_onsite)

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

        # HF reference: fill lowest n_electrons spin orbitals
        self.n_occ_spin: int = max(0, min(self.n_electrons, self.n_qubits))

        # Build Jastrow graph (intra-spin) and schedule
        (
            self.jastrow_edges,
            self.jastrow_weights,
            self.jastrow_bins_idx,
            self.jastrow_sublayers,
        ) = self._build_jastrow()

        # Build Backflow graph (intra-spin) and schedule
        self.backflow_edges, self.backflow_sublayers = self._build_backflow()

        # Parameter counting per layer
        if self.share_bins:
            n_lambda = self.B if len(self.jastrow_edges) > 0 else 0
        else:
            n_lambda = len(self.jastrow_edges)
        n_theta = len(self.backflow_edges)
        n_gamma = self.n_active if self.enable_onsite else 0
        self.n_params_per_layer: int = n_lambda + n_theta + n_gamma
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

    def _weight_from_distance(self, d: int, xi: float) -> float:
        return math.exp(-float(d) / float(xi))

    def _topk_edges_in_sector(self, nodes: List[int], k: int, xi: float) -> Tuple[Set[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        edges: Set[Tuple[int, int]] = set()
        weights: Dict[Tuple[int, int], float] = {}
        if len(nodes) < 2 or k <= 0:
            return edges, weights
        # Precompute positions
        pos = {w: self._pos_in_active[w] for w in nodes}
        for p in nodes:
            # candidate neighbors
            cand: List[Tuple[int, int, float]] = []  # (w, j, wgt)
            for q in nodes:
                if q == p:
                    continue
                d = abs(pos[p] - pos[q])
                wgt = self._weight_from_distance(d=d, xi=xi)
                cand.append((p, q, wgt))
            # sort: larger weight first, then closer
            cand.sort(key=lambda t: (-t[2], abs(pos[t[0]] - pos[t[1]]), t[1]))
            # pick top-k
            for _, q, wgt in cand[:k]:
                a, b = (p, q) if p < q else (q, p)
                if (a, b) not in edges:
                    edges.add((a, b))
                    weights[(a, b)] = wgt
        # Normalize weights to [0,1]
        if len(weights) > 0:
            wmax = max(abs(v) for v in weights.values())
            if wmax > 0:
                for e in list(weights.keys()):
                    weights[e] = float(abs(weights[e]) / wmax)
        return edges, weights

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
            matchings.append(layer)
            remaining = next_remaining
        return matchings

    def _build_jastrow(self) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float], Dict[Tuple[int, int], int], List[List[Tuple[int, int]]]]:
        all_edges: Set[Tuple[int, int]] = set()
        weights: Dict[Tuple[int, int], float] = {}
        for sector in self._sectorize():
            e_set, w_map = self._topk_edges_in_sector(sector, k=self.k_J, xi=self.xi_J)
            all_edges |= e_set
            weights.update(w_map)
        edges = sorted(list(all_edges))
        # Ensure every edge has a weight entry
        for e in edges:
            if e not in weights:
                # fallback weight from distance
                p, q = e
                d = abs(self._pos_in_active[p] - self._pos_in_active[q])
                weights[e] = self._weight_from_distance(d=d, xi=self.xi_J)
        # Re-normalize to [0,1]
        if len(edges) > 0:
            wmax = max(abs(weights[e]) for e in edges)
            if wmax > 0:
                for e in edges:
                    weights[e] = float(abs(weights[e]) / wmax)
        # Bin assignment
        bins_idx: Dict[Tuple[int, int], int] = {}
        if len(edges) > 0:
            for e in edges:
                w = max(0.0, min(1.0, float(weights[e])))
                b = int(math.floor(w * self.B))
                b = min(self.B - 1, max(0, b))
                bins_idx[e] = b
        # Schedule into disjoint matchings
        sublayers = self._build_matchings(edges)
        return edges, weights, bins_idx, sublayers

    def _build_backflow(self) -> Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]]]:
        all_edges: Set[Tuple[int, int]] = set()
        for sector in self._sectorize():
            e_set, _ = self._topk_edges_in_sector(sector, k=self.k_B, xi=self.xi_B)
            all_edges |= e_set
        edges = sorted(list(all_edges))
        sublayers = self._build_matchings(edges)
        return edges, sublayers

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the JB-NC ansatz.

        Args:
            params (qml.numpy.ndarray): parameters of shape (n_params,).
        """
        # Prepare HF reference |1..1 0..0|
        if self.n_qubits > 0:
            occ = [1 if i < self.n_occ_spin else 0 for i in range(self.n_qubits)]
            qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

        if self.n_active == 0:
            return

        idx = 0
        for _ in range(self.L):
            # Jastrow stage
            if len(self.jastrow_edges) > 0:
                if self.share_bins:
                    # Read bin parameters
                    lam_bins: List[float] = []
                    for _b in range(self.B):
                        lam_bins.append(params[idx])
                        idx += 1
                    for sub in self.jastrow_sublayers:
                        for (p, q) in sub:
                            e = (p, q) if p < q else (q, p)
                            b = self.jastrow_bins_idx.get(e, 0)
                            w = self.jastrow_weights.get(e, 1.0)
                            phi = lam_bins[b] * w
                            qml.IsingZZ(phi=phi, wires=(p, q))
                else:
                    for sub in self.jastrow_sublayers:
                        for (p, q) in sub:
                            lam = params[idx]
                            idx += 1
                            qml.IsingZZ(phi=lam, wires=(p, q))

            # Backflow (IsingXY) stage
            if len(self.backflow_edges) > 0:
                for sub in self.backflow_sublayers:
                    for (p, q) in sub:
                        theta = params[idx]
                        idx += 1
                        qml.IsingXY(phi=-2.0 * theta, wires=(p, q))

            # On-site Z phases
            if self.enable_onsite:
                for w in self.active_wires:
                    gamma = params[idx]
                    idx += 1
                    qml.RZ(phi=gamma, wires=w)
        # end of circuit
