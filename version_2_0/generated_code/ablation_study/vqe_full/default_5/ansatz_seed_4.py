from typing import Dict, List, Optional, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OCRJAnsatz(BaseVQEAnsatz):
    """Orbital-Clustered Ring-Exchange with Inter-Cluster Jastrow (OCRJ).

    Clusters spin orbitals and applies per-cluster ring-exchange (IsingXY) with tied angles,
    plus inter-cluster Jastrow (IsingZZ) with angles tied per cluster pair. Optional per-qubit
    Z phases are included (tied by spin by default). Particle number and S_z are preserved.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        L (int, optional): Number of layers. Defaults to 2.
        cluster_size (int, optional): Target cluster size per spin sector. Defaults to 4.
        include_reverse_cycle (bool, optional): Add a second ring cycle per cluster. Defaults to True.
        inter_prune_threshold (float, optional): Relative threshold [0,1] to prune weak inter-cluster
            connections by aggregate weight. Defaults to 0.0 (keep all).
        inter_top_k_pairs (Optional[int], optional): Cap on number of inter-cluster pairs (global).
            If None, keep all above threshold. Defaults to None.
        jastrow_sample_mode (str, optional): Sampling of ZZ pairs between clusters: {'all','match_min','cap_k'}.
            'all' applies ZZ to all pairs (most accurate). 'match_min' applies min(|Cc|,|Cd|) pairs matched by
            proximity; 'cap_k' applies up to jastrow_sample_cap strongest pairs. Defaults to 'all'.
        jastrow_sample_cap (Optional[int], optional): Cap for 'cap_k' mode. Ignored otherwise. Defaults to None.
        tie_phi_mode (str, optional): Tying of local RZ phases: {'none','by-spin'}. Defaults to 'by-spin'.
        spin_order (str, optional): Spin-wire ordering: {'interleaved','block'}. Defaults to 'interleaved'.
        weights_alpha (Optional[np.ndarray], optional): Optional intra-spin weight matrix for alpha sector
            (shape [N_alpha, N_alpha]). Used for clustering heuristics. Defaults to None.
        weights_beta (Optional[np.ndarray], optional): Optional intra-spin weight matrix for beta sector
            (shape [N_beta, N_beta]). Defaults to None.
        inter_weights (Optional[np.ndarray], optional): Optional inter-wire weight matrix (shape [n_qubits, n_qubits])
            to score inter-cluster connections and pair sampling. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        cluster_size: int = 4,
        include_reverse_cycle: bool = True,
        inter_prune_threshold: float = 0.0,
        inter_top_k_pairs: Optional[int] = None,
        jastrow_sample_mode: str = "all",
        jastrow_sample_cap: Optional[int] = None,
        tie_phi_mode: str = "by-spin",
        spin_order: str = "interleaved",
        weights_alpha: Optional[np.ndarray] = None,
        weights_beta: Optional[np.ndarray] = None,
        inter_weights: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        self.cluster_size = max(2, int(cluster_size))
        self.include_reverse_cycle = bool(include_reverse_cycle)
        self.inter_prune_threshold = max(0.0, min(1.0, float(inter_prune_threshold)))
        self.inter_top_k_pairs = None if inter_top_k_pairs is None else max(0, int(inter_top_k_pairs))
        self.jastrow_sample_mode = jastrow_sample_mode if jastrow_sample_mode in {"all", "match_min", "cap_k"} else "all"
        self.jastrow_sample_cap = jastrow_sample_cap if jastrow_sample_cap is None else max(1, int(jastrow_sample_cap))
        self.tie_phi_mode = tie_phi_mode if tie_phi_mode in {"none", "by-spin"} else "by-spin"
        self.spin_order = spin_order if spin_order in {"interleaved", "block"} else "interleaved"
        self.weights_alpha = weights_alpha
        self.weights_beta = weights_beta
        self.inter_weights = inter_weights

        # Electron counts and spin partition (closed-shell by default when needed)
        ne_active = self._safe_int(self.hamiltonian.get_active_electrons())
        ne_total = self._safe_int(self.hamiltonian.get_electrons())
        ne = ne_active if ne_active > 0 else ne_total
        self.n_alpha = math.ceil(ne / 2)
        self.n_beta = math.floor(ne / 2)

        # Spin wires
        self.alpha_wires, self.beta_wires = self._build_spin_wires(self.n_qubits, self.spin_order)
        self.n_alpha = min(self.n_alpha, len(self.alpha_wires))
        self.n_beta = min(self.n_beta, len(self.beta_wires))

        # HF reference occupancy
        self.occ_alpha = self.alpha_wires[: self.n_alpha]
        self.virt_alpha = self.alpha_wires[self.n_alpha :]
        self.occ_beta = self.beta_wires[: self.n_beta]
        self.virt_beta = self.beta_wires[self.n_beta :]

        # Build clusters per spin sector (simple contiguous partition; robust and locality-aware)
        self.clusters_alpha = self._cluster_wires(self.alpha_wires, self.cluster_size)
        self.clusters_beta = self._cluster_wires(self.beta_wires, self.cluster_size)
        # Unified cluster list across both spins
        self.clusters: List[List[int]] = self.clusters_alpha + self.clusters_beta
        self.C = len(self.clusters)

        # Build ring edges per cluster (unique undirected)
        self.ring_edges_per_cluster: List[List[Tuple[int, int]]] = [self._ring_edges(ws) for ws in self.clusters]

        # Inter-cluster pair selection based on aggregate weights
        cluster_pairs_all = [(c, d) for c in range(self.C) for d in range(c + 1, self.C)]
        agg_weights = [self._aggregate_cluster_weight(self.clusters[c], self.clusters[d]) for (c, d) in cluster_pairs_all]
        # Thresholding
        if len(agg_weights) > 0:
            maxw = max(agg_weights)
        else:
            maxw = 0.0
        selected_pairs: List[Tuple[int, int]] = []
        selected_weights: List[float] = []
        for (pair, w) in zip(cluster_pairs_all, agg_weights):
            if maxw == 0.0 or w >= self.inter_prune_threshold * maxw:
                selected_pairs.append(pair)
                selected_weights.append(w)
        # Top-k pruning if requested
        if self.inter_top_k_pairs is not None and len(selected_pairs) > self.inter_top_k_pairs:
            order = np.argsort(np.array(selected_weights))[::-1]
            order = order[: self.inter_top_k_pairs]
            selected_pairs = [selected_pairs[i] for i in order]
        self.cluster_pairs: List[Tuple[int, int]] = selected_pairs

        # Build ZZ sampling lists per cluster pair and scale factors
        self.zz_samples_per_pair: List[List[Tuple[int, int]]] = []
        self.zz_scale_per_pair: List[float] = []
        for (c, d) in self.cluster_pairs:
            pairs_all = self._all_pairs(self.clusters[c], self.clusters[d])
            M_all = len(pairs_all)
            if M_all == 0:
                self.zz_samples_per_pair.append([])
                self.zz_scale_per_pair.append(0.0)
                continue
            if self.jastrow_sample_mode == "all":
                pairs_sample = pairs_all
            elif self.jastrow_sample_mode == "match_min":
                pairs_sample = self._match_min_pairs(self.clusters[c], self.clusters[d])
            else:  # cap_k
                cap = self.jastrow_sample_cap if self.jastrow_sample_cap is not None else min(4, M_all)
                pairs_sample = self._top_k_pairs_by_weight(self.clusters[c], self.clusters[d], cap)
            M = max(1, len(pairs_sample))
            scale = float(M_all) / float(M)  # scale per-pair angle to approximate full sum
            self.zz_samples_per_pair.append(pairs_sample)
            self.zz_scale_per_pair.append(scale)

        # Parameter indexing per layer
        self.theta_idx_per_layer: List[List[Optional[int]]] = []  # per cluster
        self.vartheta_idx_per_layer: List[List[Optional[int]]] = []  # per cluster (optional)
        self.lambda_idx_per_layer: List[List[Optional[int]]] = []  # per selected cluster pair
        self.phi_idx_map_per_layer: List[List[int]] = []  # per wire

        param_counter = 0
        for _ in range(self.L):
            # Ring params per cluster
            theta_idx_list: List[Optional[int]] = []
            vartheta_idx_list: List[Optional[int]] = []
            for ci in range(self.C):
                # Skip degenerate clusters of size <2
                if len(self.clusters[ci]) < 2 or len(self.ring_edges_per_cluster[ci]) == 0:
                    theta_idx_list.append(None)
                    vartheta_idx_list.append(None)
                    continue
                theta_idx_list.append(param_counter)
                param_counter += 1
                if self.include_reverse_cycle:
                    vartheta_idx_list.append(param_counter)
                    param_counter += 1
                else:
                    vartheta_idx_list.append(None)
            self.theta_idx_per_layer.append(theta_idx_list)
            self.vartheta_idx_per_layer.append(vartheta_idx_list)

            # Lambda per cluster pair
            lambda_idx_list: List[Optional[int]] = []
            for _pair in self.cluster_pairs:
                lambda_idx_list.append(param_counter)
                param_counter += 1
            self.lambda_idx_per_layer.append(lambda_idx_list)

            # Local phases mapping
            phi_idx_map: List[int] = [0] * self.n_qubits
            if self.tie_phi_mode == "by-spin":
                # One phase for alpha wires, one for beta wires (if present)
                if len(self.alpha_wires) > 0:
                    phi_a = param_counter
                    param_counter += 1
                    for w in self.alpha_wires:
                        phi_idx_map[w] = phi_a
                if len(self.beta_wires) > 0:
                    phi_b = param_counter
                    param_counter += 1
                    for w in self.beta_wires:
                        phi_idx_map[w] = phi_b
            else:  # none => per-wire
                for w in range(self.n_qubits):
                    phi_idx_map[w] = param_counter
                    param_counter += 1
            self.phi_idx_map_per_layer.append(phi_idx_map)

        self.n_params = param_counter

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OCRJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare Hartree–Fock reference in JW mapping
        for w in self.occ_alpha:
            qml.PauliX(wires=w)
        for w in self.occ_beta:
            qml.PauliX(wires=w)

        # Apply layers
        for layer in range(self.L):
            # Intra-cluster ring exchanges
            theta_idx_list = self.theta_idx_per_layer[layer]
            vartheta_idx_list = self.vartheta_idx_per_layer[layer]
            for ci, edges in enumerate(self.ring_edges_per_cluster):
                if len(edges) == 0:
                    continue
                t_idx = theta_idx_list[ci]
                if t_idx is not None:
                    for (u, v) in edges:
                        qml.IsingXY(phi=4.0 * params[t_idx], wires=[u, v])
                v_idx = vartheta_idx_list[ci]
                if v_idx is not None:
                    # Apply reversed order for a second cycle
                    for (u, v) in reversed(edges):
                        qml.IsingXY(phi=4.0 * params[v_idx], wires=[u, v])

            # Inter-cluster Jastrow
            lambda_idx_list = self.lambda_idx_per_layer[layer]
            for k, (c, d) in enumerate(self.cluster_pairs):
                lam_idx = lambda_idx_list[k]
                if lam_idx is None:
                    continue
                scale = self.zz_scale_per_pair[k]
                for (p, q) in self.zz_samples_per_pair[k]:
                    # IsingZZ: exp(-i * phi/2 ZZ); target: exp(i * lambda * sum ZZ)
                    qml.IsingZZ(phi=-2.0 * params[lam_idx] * scale, wires=[p, q])

            # Local phases
            phi_idx_map = self.phi_idx_map_per_layer[layer]
            for w in range(self.n_qubits):
                qml.RZ(phi=params[phi_idx_map[w]], wires=w)

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _safe_int(x: Optional[int]) -> int:
        try:
            return int(x) if x is not None else 0
        except Exception:
            return 0

    @staticmethod
    def _build_spin_wires(n_qubits: int, spin_order: str) -> Tuple[List[int], List[int]]:
        if spin_order == "block":
            half = n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, n_qubits))
        else:  # interleaved: even -> alpha, odd -> beta
            alpha = [w for w in range(n_qubits) if w % 2 == 0]
            beta = [w for w in range(n_qubits) if w % 2 == 1]
        return alpha, beta

    @staticmethod
    def _cluster_wires(wires: List[int], cluster_size: int) -> List[List[int]]:
        if len(wires) == 0:
            return []
        clusters: List[List[int]] = []
        s = max(2, cluster_size)
        for i in range(0, len(wires), s):
            block = wires[i : i + s]
            if len(block) >= 2:
                clusters.append(block)
            else:
                # Attach singleton to previous cluster if exists; otherwise drop
                if len(clusters) > 0:
                    clusters[-1] = clusters[-1] + block
        return clusters

    @staticmethod
    def _ring_edges(cluster_wires: List[int]) -> List[Tuple[int, int]]:
        s = len(cluster_wires)
        if s < 2:
            return []
        edges: List[Tuple[int, int]] = []
        seen = set()
        for t in range(s):
            u = cluster_wires[t]
            v = cluster_wires[(t + 1) % s]
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if (a, b) not in seen:
                seen.add((a, b))
                edges.append((a, b))
        return edges

    def _inter_weight(self, p: int, q: int) -> float:
        if self.inter_weights is not None:
            n = self.inter_weights.shape[0]
            if 0 <= p < n and 0 <= q < n:
                return float(self.inter_weights[p, q])
        # Fallback: distance-based locality heuristic
        return 1.0 / (1.0 + float(abs(p - q)))

    def _aggregate_cluster_weight(self, A: List[int], B: List[int]) -> float:
        w = 0.0
        for i in A:
            for j in B:
                if i == j:
                    continue
                w += abs(self._inter_weight(i, j))
        return w

    @staticmethod
    def _all_pairs(A: List[int], B: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        seen = set()
        for i in A:
            for j in B:
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append((a, b))
        return pairs

    def _top_k_pairs_by_weight(self, A: List[int], B: List[int], k: int) -> List[Tuple[int, int]]:
        cands: List[Tuple[float, Tuple[int, int]]] = []
        for i in A:
            for j in B:
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                cands.append((abs(self._inter_weight(a, b)), (a, b)))
        if len(cands) == 0:
            return []
        cands.sort(key=lambda t: t[0], reverse=True)
        out: List[Tuple[int, int]] = []
        seen = set()
        for _, e in cands:
            if e in seen:
                continue
            out.append(e)
            seen.add(e)
            if len(out) >= k:
                break
        return out

    def _match_min_pairs(self, A: List[int], B: List[int]) -> List[Tuple[int, int]]:
        # Greedy nearest-neighbor matching by index distance as a proxy
        if len(A) == 0 or len(B) == 0:
            return []
        A_sorted = sorted(A)
        B_sorted = sorted(B)
        used_B = set()
        pairs: List[Tuple[int, int]] = []
        for i in A_sorted:
            # pick best j in B not used
            best_j = None
            best_w = -1.0
            for j in B_sorted:
                if j in used_B:
                    continue
                w = abs(self._inter_weight(i, j))
                if w > best_w:
                    best_w = w
                    best_j = j
            if best_j is not None:
                a, b = (i, best_j) if i < best_j else (best_j, i)
                pairs.append((a, b))
                used_B.add(best_j)
            if len(pairs) >= min(len(A), len(B)):
                break
        return pairs
