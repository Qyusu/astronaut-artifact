from typing import cast, List, Tuple, Optional, Dict

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CASUNJ(BaseVQEAnsatz):
    """Active-Space Universal NC-HEA with Jastrow Bridges (CAS-UNJ).

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of layers L. Defaults to 3.
        m_max_spin (int, optional): max CAS size in spin orbitals. Defaults to 12.
        tau_occ (float, optional): occupation deviation threshold (heuristic). Defaults to 0.05.
        cas_k_j (int, optional): top-k ZZ neighbors per node within CAS. Defaults to 3.
        cas_jastrow_bins (int, optional): number of bins for CAS ZZ parameter sharing. Defaults to 3.
        share_cas_jastrow_bins (bool, optional): share one parameter per CAS bin per layer. Defaults to True.
        cas_givens_depth (Optional[int], optional): depth of brickwork in CAS per spin sector. Defaults to None (auto = n_cas_per_spin-1).
        include_gamma (bool, optional): include Z phases in CAS. Defaults to True.
        share_gamma_per_spin (bool, optional): if True, one gamma for alpha and one for beta per layer. Defaults to True.
        bridge_tau (float, optional): top fraction of CAS-env edges kept by weight. Defaults to 0.1.
        bridge_bins (int, optional): number of bins for bridge parameter sharing. Defaults to 2.
        env_k_j (int, optional): top-k ZZ neighbors per node in environment. Defaults to 2.
        include_env_backflow (bool, optional): include XY backflow in environment. Defaults to True.
        env_k_b (int, optional): number of backflow neighbors per env node (per spin). Defaults to 1.
        include_pre_mix (bool, optional): add a single CAS pre-mix sublayer before main layers. Defaults to True.
        k_ref (int, optional): number of top occupied-virtual pre-mix pairs per spin in CAS. Defaults to 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        m_max_spin: int = 12,
        tau_occ: float = 0.05,
        cas_k_j: int = 3,
        cas_jastrow_bins: int = 3,
        share_cas_jastrow_bins: bool = True,
        cas_givens_depth: Optional[int] = None,
        include_gamma: bool = True,
        share_gamma_per_spin: bool = True,
        bridge_tau: float = 0.1,
        bridge_bins: int = 2,
        env_k_j: int = 2,
        include_env_backflow: bool = True,
        env_k_b: int = 1,
        include_pre_mix: bool = True,
        k_ref: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from Hamiltonian
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active and n_so_active > 0:
            n_spin_orbitals = n_so_active
        else:
            n_spin_orbitals = self.hamiltonian.get_spin_orbitals()
            if not n_spin_orbitals or n_spin_orbitals <= 0:
                n_spin_orbitals = self.n_qubits
        n_spatial = max(1, n_spin_orbitals // 2)

        n_elec_active = self.hamiltonian.get_active_electrons()
        if n_elec_active and n_elec_active > 0:
            n_elec = int(n_elec_active)
        else:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, n_elec)

        # Store hyperparameters
        self.layers: int = max(1, int(layers))
        self.m_max_spin: int = max(4, int(m_max_spin))
        self.tau_occ: float = float(tau_occ)
        self.cas_k_j: int = max(0, int(cas_k_j))
        self.cas_jastrow_bins: int = max(1, int(cas_jastrow_bins))
        self.share_cas_jastrow_bins: bool = bool(share_cas_jastrow_bins)
        self.include_gamma: bool = bool(include_gamma)
        self.share_gamma_per_spin: bool = bool(share_gamma_per_spin)
        self.bridge_tau: float = max(0.0, min(1.0, float(bridge_tau)))
        self.bridge_bins: int = max(1, int(bridge_bins))
        self.env_k_j: int = max(0, int(env_k_j))
        self.include_env_backflow: bool = bool(include_env_backflow)
        self.env_k_b: int = max(0, int(env_k_b))
        self.include_pre_mix: bool = bool(include_pre_mix)
        self.k_ref: int = max(0, int(k_ref))

        # HF reference state (closed-shell greedy fill)
        self.hf_state: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        n_occ_spatial = n_elec // 2
        for s in range(n_spatial):
            if n_elec >= 2:
                up, dn = 2 * s, 2 * s + 1
                if up < self.n_qubits:
                    self.hf_state[up] = 1
                if dn < self.n_qubits:
                    self.hf_state[dn] = 1
                n_elec -= 2
            elif n_elec == 1:
                up = 2 * s
                if up < self.n_qubits:
                    self.hf_state[up] = 1
                n_elec -= 1
            if n_elec <= 0:
                break

        # CAS selection: window around HOMO/LUMO capped by m_max_spin
        s_cas_max = max(2, min(n_spatial, self.m_max_spin // 2))
        # choose balanced window
        occ_win = min(n_occ_spatial, math.ceil(s_cas_max / 2))
        vir_win = min(n_spatial - n_occ_spatial, s_cas_max - occ_win)
        if occ_win + vir_win < s_cas_max:
            extra = s_cas_max - (occ_win + vir_win)
            vir_add = min(extra, max(0, (n_spatial - n_occ_spatial) - vir_win))
            vir_win += vir_add
            occ_win += max(0, extra - vir_add)
        occ_sel = list(range(max(0, n_occ_spatial - occ_win), n_occ_spatial))
        vir_sel = list(range(n_occ_spatial, min(n_spatial, n_occ_spatial + vir_win)))
        cas_spatial = sorted(set(occ_sel + vir_sel))
        if len(cas_spatial) == 0:
            cas_spatial = [min(0, n_spatial - 1)] if n_spatial > 0 else [0]

        def wires_of_spatial(sidx: int) -> Tuple[int, int]:
            return 2 * sidx, 2 * sidx + 1

        self.cas_wires: List[int] = []
        for s in cas_spatial:
            u, d = wires_of_spatial(s)
            if u < self.n_qubits:
                self.cas_wires.append(u)
            if d < self.n_qubits:
                self.cas_wires.append(d)
        self.cas_wires = sorted(set(self.cas_wires))
        self.cas_alpha: List[int] = [w for w in self.cas_wires if w % 2 == 0]
        self.cas_beta: List[int] = [w for w in self.cas_wires if w % 2 == 1]

        self.env_wires: List[int] = [w for w in range(self.n_qubits) if w not in self.cas_wires]
        self.env_alpha: List[int] = [w for w in self.env_wires if w % 2 == 0]
        self.env_beta: List[int] = [w for w in self.env_wires if w % 2 == 1]

        # Utilities
        def spatial_of_wire(w: int) -> int:
            return w // 2

        def score_by_distance(p: int, q: int) -> float:
            return 1.0 / (1.0 + abs(spatial_of_wire(p) - spatial_of_wire(q)))

        def build_matchings(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
            mats: List[List[Tuple[int, int]]] = []
            for e in edges:
                ew = set(e)
                placed = False
                for m in mats:
                    mw = set()
                    for me in m:
                        mw.update(me)
                    if ew.isdisjoint(mw):
                        m.append(e)
                        placed = True
                        break
                if not placed:
                    mats.append([e])
            return mats

        def brickwork_sublayers(ws: List[int], depth: int) -> List[List[Tuple[int, int]]]:
            sublayers: List[List[Tuple[int, int]]] = []
            if len(ws) < 2 or depth <= 0:
                return sublayers
            ws_sorted = list(ws)
            ws_sorted.sort()
            even_pairs = [(ws_sorted[i], ws_sorted[i + 1]) for i in range(0, len(ws_sorted) - 1, 2)]
            odd_pairs = [(ws_sorted[i], ws_sorted[i + 1]) for i in range(1, len(ws_sorted) - 1, 2)]
            for d in range(depth):
                if d % 2 == 0 and len(even_pairs) > 0:
                    sublayers.append(even_pairs)
                elif d % 2 == 1 and len(odd_pairs) > 0:
                    sublayers.append(odd_pairs)
            return sublayers

        # CAS pre-mix (occupied-virtual within CAS)
        self.premix_edges: List[Tuple[int, int]] = []
        if self.include_pre_mix and self.k_ref > 0:
            occ_spatial_cas = [s for s in cas_spatial if s < n_occ_spatial]
            vir_spatial_cas = [s for s in cas_spatial if s >= n_occ_spatial]
            def top_k_ov_pairs(spatial_occ: List[int], spatial_vir: List[int], k: int, spin: int) -> List[Tuple[int, int]]:
                pairs: List[Tuple[Tuple[int, int], float]] = []
                for i in spatial_occ:
                    for a in spatial_vir:
                        w_i = 2 * i + spin
                        w_a = 2 * a + spin
                        if w_i < self.n_qubits and w_a < self.n_qubits:
                            pairs.append(((w_i, w_a), 1.0 / (1.0 + abs(a - i))))
                pairs.sort(key=lambda x: -x[1])
                return [p for (p, _) in pairs[:k]]
            self.premix_edges.extend(top_k_ov_pairs(occ_spatial_cas, vir_spatial_cas, self.k_ref, 0))
            self.premix_edges.extend(top_k_ov_pairs(occ_spatial_cas, vir_spatial_cas, self.k_ref, 1))
            # deduplicate
            self.premix_edges = list(dict.fromkeys(self.premix_edges))

        # CAS Givens network depth
        if cas_givens_depth is None:
            depth_alpha = max(1, len(self.cas_alpha) - 1)
            depth_beta = max(1, len(self.cas_beta) - 1)
        else:
            depth_alpha = max(1, int(cas_givens_depth))
            depth_beta = max(1, int(cas_givens_depth))
        self.cas_givens_sublayers_alpha: List[List[Tuple[int, int]]] = brickwork_sublayers(self.cas_alpha, depth_alpha)
        self.cas_givens_sublayers_beta: List[List[Tuple[int, int]]] = brickwork_sublayers(self.cas_beta, depth_beta)
        def count_sublayers_edges(sls: List[List[Tuple[int, int]]]) -> int:
            return sum(len(sl) for sl in sls)
        n_cas_givens_alpha = count_sublayers_edges(self.cas_givens_sublayers_alpha)
        n_cas_givens_beta = count_sublayers_edges(self.cas_givens_sublayers_beta)

        # CAS Jastrow edges (sparse, binned)
        cas_edges_set: set = set()
        for p in self.cas_wires:
            cands = [q for q in self.cas_wires if q != p]
            if len(cands) == 0:
                continue
            cands.sort(key=lambda q: (-score_by_distance(p, q), abs(p - q)))
            take = cands[: self.cas_k_j] if self.cas_k_j > 0 else []
            for q in take:
                a, b = (p, q) if p < q else (q, p)
                cas_edges_set.add((a, b))
        self.cas_jastrow_edges: List[Tuple[int, int]] = sorted(list(cas_edges_set))
        if len(self.cas_jastrow_edges) > 0:
            cas_scores = np.array([score_by_distance(p, q) for (p, q) in self.cas_jastrow_edges], dtype=float)
            smin, smax = float(cas_scores.min()), float(cas_scores.max())
            eps = 1e-12
            w = (cas_scores - smin) / (max(eps, smax - smin))
            w = 0.5 * (w + 0.1)
            self.cas_jastrow_weights: List[float] = [float(x) for x in w]
            if self.cas_jastrow_bins > 1:
                qs = [np.quantile(w, q) for q in np.linspace(0.0, 1.0, self.cas_jastrow_bins + 1)]
                bins_idx: List[int] = []
                for val in w:
                    bidx = 0
                    while bidx < self.cas_jastrow_bins - 1 and val > qs[bidx + 1] + 1e-12:
                        bidx += 1
                    bins_idx.append(bidx)
                self.cas_jastrow_bins_idx: List[int] = bins_idx
            else:
                self.cas_jastrow_bins_idx = [0 for _ in self.cas_jastrow_edges]
        else:
            self.cas_jastrow_weights = []
            self.cas_jastrow_bins_idx = []
        self.cas_jastrow_matchings: List[List[Tuple[int, int]]] = build_matchings(self.cas_jastrow_edges)

        # Bridges CAS-env: select top fraction, bin, and schedule
        bridge_candidates: List[Tuple[Tuple[int, int], float]] = []
        for p in self.cas_wires:
            for q in self.env_wires:
                bridge_candidates.append(((min(p, q), max(p, q)), score_by_distance(p, q)))
        # unique edges
        bridge_dict: Dict[Tuple[int, int], float] = {}
        for (e, sc) in bridge_candidates:
            if e not in bridge_dict or sc > bridge_dict[e]:
                bridge_dict[e] = sc
        all_br_edges = list(bridge_dict.items())
        all_br_edges.sort(key=lambda x: -x[1])
        if len(all_br_edges) > 0:
            keep = max(1, int(math.ceil(self.bridge_tau * len(all_br_edges))))
            sel = all_br_edges[:keep]
            # ensure at least one bridge per CAS wire if possible
            cas_to_edge = {c: None for c in self.cas_wires}
            for (e, sc) in sel:
                a, b = e
                if a in cas_to_edge:
                    cas_to_edge[a] = e
                if b in cas_to_edge:
                    cas_to_edge[b] = e
            for c in self.cas_wires:
                if cas_to_edge.get(c) is None:
                    # pick best partner from env
                    best = None
                    best_sc = -1.0
                    for q in self.env_wires:
                        e = (min(c, q), max(c, q))
                        sc = bridge_dict.get(e, 0.0)
                        if sc > best_sc:
                            best, best_sc = e, sc
                    if best is not None:
                        sel.append((best, best_sc))
            # finalize
            sel_edges = [e for (e, _) in sel]
            sel_scores = np.array([sc for (_, sc) in sel], dtype=float)
        else:
            sel_edges = []
            sel_scores = np.array([], dtype=float)
        self.bridge_edges: List[Tuple[int, int]] = sorted(list(dict.fromkeys(sel_edges)))
        if len(self.bridge_edges) > 0:
            smin, smax = float(sel_scores.min()), float(sel_scores.max()) if sel_scores.size > 0 else (0.0, 1.0)
            rng = max(1e-12, smax - smin)
            weights = []
            for e in self.bridge_edges:
                sc = bridge_dict.get(e, smin)
                val = (sc - smin) / rng
                val = 0.5 * (val + 0.2)
                weights.append(float(val))
            self.bridge_weights: List[float] = weights
            # binning by quantiles
            if self.bridge_bins > 1:
                qs = [np.quantile(weights, q) for q in np.linspace(0.0, 1.0, self.bridge_bins + 1)]
                self.bridge_bins_idx: List[int] = []
                for val in weights:
                    bidx = 0
                    while bidx < self.bridge_bins - 1 and val > qs[bidx + 1] + 1e-12:
                        bidx += 1
                    self.bridge_bins_idx.append(bidx)
            else:
                self.bridge_bins_idx = [0 for _ in self.bridge_edges]
        else:
            self.bridge_weights = []
            self.bridge_bins_idx = []
        # organize edges by bin and schedule
        self.bridge_bins_edges: Dict[int, List[Tuple[int, int]]] = {b: [] for b in range(self.bridge_bins)}
        self.bridge_bins_edge_indices: Dict[int, List[int]] = {b: [] for b in range(self.bridge_bins)}
        for idx, e in enumerate(self.bridge_edges):
            b = self.bridge_bins_idx[idx] if len(self.bridge_bins_idx) == len(self.bridge_edges) else 0
            self.bridge_bins_edges[b].append(e)
            self.bridge_bins_edge_indices[b].append(idx)
        self.bridge_bins_matchings: Dict[int, List[List[Tuple[int, int]]]] = {
            b: build_matchings(self.bridge_bins_edges[b]) for b in range(self.bridge_bins)
        }

        # Environment Jastrow (sparse ZZ)
        env_j_edges_set: set = set()
        for p in self.env_wires:
            cands = [q for q in self.env_wires if q != p]
            if len(cands) == 0:
                continue
            cands.sort(key=lambda q: (-score_by_distance(p, q), abs(p - q)))
            take = cands[: self.env_k_j] if self.env_k_j > 0 else []
            for q in take:
                a, b = (p, q) if p < q else (q, p)
                env_j_edges_set.add((a, b))
        self.env_jastrow_edges: List[Tuple[int, int]] = sorted(list(env_j_edges_set))
        self.env_jastrow_matchings: List[List[Tuple[int, int]]] = build_matchings(self.env_jastrow_edges)

        # Environment backflow (XY), sparse within spin sectors
        env_bf_edges_set: set = set()
        if self.include_env_backflow and self.env_k_b > 0:
            def add_sector_bf(ws: List[int]) -> None:
                for p in ws:
                    cands = [q for q in ws if q != p]
                    if len(cands) == 0:
                        continue
                    cands.sort(key=lambda q: (abs(spatial_of_wire(p) - spatial_of_wire(q)), abs(p - q)))
                    for q in cands[: self.env_k_b]:
                        a, b = (p, q) if p < q else (q, p)
                        env_bf_edges_set.add((a, b))
            add_sector_bf(self.env_alpha)
            add_sector_bf(self.env_beta)
        self.env_backflow_edges: List[Tuple[int, int]] = sorted(list(env_bf_edges_set))
        self.env_backflow_matchings: List[List[Tuple[int, int]]] = build_matchings(self.env_backflow_edges)

        # Parameter counting
        n_premix = len(self.premix_edges)
        n_cas_givens_per_layer = n_cas_givens_alpha + n_cas_givens_beta
        if self.share_cas_jastrow_bins:
            n_cas_jastrow_per_layer = self.cas_jastrow_bins if len(self.cas_jastrow_edges) > 0 else 0
        else:
            n_cas_jastrow_per_layer = len(self.cas_jastrow_edges)
        n_bridge_per_layer = 0
        if len(self.bridge_edges) > 0:
            # shared XY and ZZ per bin
            # Only count bins that have edges
            active_bins = [b for b in range(self.bridge_bins) if len(self.bridge_bins_edges[b]) > 0]
            n_bridge_per_layer = 2 * len(active_bins)
        n_env_jastrow_per_layer = len(self.env_jastrow_edges)
        n_env_backflow_per_layer = len(self.env_backflow_edges)
        if self.include_gamma:
            n_gamma_per_layer = 2 if self.share_gamma_per_spin else len(self.cas_wires)
        else:
            n_gamma_per_layer = 0

        self._per_layer_counts: Dict[str, int] = dict(
            cas_givens=n_cas_givens_per_layer,
            cas_jastrow=n_cas_jastrow_per_layer,
            bridges=n_bridge_per_layer,
            env_jastrow=n_env_jastrow_per_layer,
            env_backflow=n_env_backflow_per_layer,
            gamma=n_gamma_per_layer,
        )

        self.n_params = n_premix + self.layers * (
            n_cas_givens_per_layer
            + n_cas_jastrow_per_layer
            + n_bridge_per_layer
            + n_env_jastrow_per_layer
            + n_env_backflow_per_layer
            + n_gamma_per_layer
        )
        if self.n_params == 0:
            self.n_params = 1

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the CAS-UNJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        offset = 0

        # Pre-mix sublayer (single, before main layers)
        if len(self.premix_edges) > 0:
            for (p, q) in self.premix_edges:
                theta = params[offset]
                offset += 1
                qml.IsingXY(phi=-2.0 * theta, wires=(p, q))

        # Main layers
        for _ in range(self.layers):
            # 1) CAS universal NC-HEA: brickwork Givens within CAS (alpha then beta)
            for sub in self.cas_givens_sublayers_alpha:
                for (p, q) in sub:
                    theta = params[offset]
                    offset += 1
                    qml.IsingXY(phi=-2.0 * theta, wires=(p, q))
            for sub in self.cas_givens_sublayers_beta:
                for (p, q) in sub:
                    theta = params[offset]
                    offset += 1
                    qml.IsingXY(phi=-2.0 * theta, wires=(p, q))

            # CAS Jastrow (ZZ)
            if len(self.cas_jastrow_edges) > 0:
                if self.share_cas_jastrow_bins:
                    lambdas = [params[offset + b] for b in range(self.cas_jastrow_bins)]
                    offset += self.cas_jastrow_bins
                else:
                    lambdas = []
                # schedule
                for matching in self.cas_jastrow_matchings:
                    for (p, q) in matching:
                        if self.share_cas_jastrow_bins:
                            eidx = self.cas_jastrow_edges.index((p, q))
                            b = self.cas_jastrow_bins_idx[eidx]
                            lam = lambdas[b] * self.cas_jastrow_weights[eidx]
                        else:
                            eidx = self.cas_jastrow_edges.index((p, q))
                            lam = params[offset + eidx]
                        qml.IsingZZ(phi=lam, wires=(p, q))
                if not self.share_cas_jastrow_bins:
                    offset += len(self.cas_jastrow_edges)

            # 2) Bridges CAS-env: shared per bin (XY and ZZ)
            if len(self.bridge_edges) > 0:
                # collect active bins (those with edges)
                active_bins = [b for b in range(self.bridge_bins) if len(self.bridge_bins_edges[b]) > 0]
                thetas_b = {}
                lambdas_b = {}
                for b in active_bins:
                    thetas_b[b] = params[offset]
                    lambdas_b[b] = params[offset + 1]
                    offset += 2
                for b in active_bins:
                    edges_b = self.bridge_bins_edges[b]
                    idxs_b = self.bridge_bins_edge_indices[b]
                    matchings_b = self.bridge_bins_matchings[b]
                    for matching in matchings_b:
                        for e in matching:
                            eidx_local = edges_b.index(e)
                            gidx = idxs_b[eidx_local]
                            wgt = self.bridge_weights[gidx]
                            qml.IsingXY(phi=-2.0 * (thetas_b[b] * wgt), wires=e)
                            qml.IsingZZ(phi=(lambdas_b[b] * wgt), wires=e)

            # 3) Environment dressing: ZZ (sparse) and optional backflow XY
            if len(self.env_jastrow_edges) > 0:
                # per-edge parameters
                for matching in self.env_jastrow_matchings:
                    for (u, v) in matching:
                        lam = params[offset]
                        offset += 1
                        qml.IsingZZ(phi=lam, wires=(u, v))
            if len(self.env_backflow_edges) > 0:
                betas = [params[offset + k] for k in range(len(self.env_backflow_edges))]
                offset += len(self.env_backflow_edges)
                for matching in self.env_backflow_matchings:
                    for (u, v) in matching:
                        eidx = self.env_backflow_edges.index((u, v))
                        qml.IsingXY(phi=-2.0 * betas[eidx], wires=(u, v))

            # 4) Optional CAS on-site phases
            if self.include_gamma:
                if self.share_gamma_per_spin:
                    gamma_alpha = params[offset]
                    gamma_beta = params[offset + 1]
                    offset += 2
                    for w in self.cas_alpha:
                        qml.RZ(phi=gamma_alpha, wires=w)
                    for w in self.cas_beta:
                        qml.RZ(phi=gamma_beta, wires=w)
                else:
                    for w in self.cas_wires:
                        gamma_w = params[offset]
                        offset += 1
                        qml.RZ(phi=gamma_w, wires=w)
