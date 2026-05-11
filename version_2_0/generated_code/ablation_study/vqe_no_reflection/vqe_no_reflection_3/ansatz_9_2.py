from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SafeCKDkPHBFLiteAnsatz(BaseVQEAnsatz):
    """Safe‑CKD‑kPH+BF‑Lite ansatz.

    Butterfly pair-hopping with global |k| sharing (kappa global-only), minimal cluster offsets
    for k-pair (eta offsets only on the lowest |k| shell), tail Jastrow up to d=4 (added when
    O* graph diameter ≥ 4), and safety-hardened backbone. Layers:
      1) U_FLO → 2) U_XY^(1) → 3) U_pair^(1) → 4) U_J^lr → 5) U_XY^(2) → 6) U_pair^bf →
      7) U_k^Cluster,Shared+η-offset → 8) U_XY^xc → 9) U_XY^NN → 10) U_EX^bin & U_J^pair,tail →
      11) U_pair^(2)

    Args:
        device: execution device wrapper
        hamiltonian: molecular Hamiltonian
        mapping: 'bk' or 'jw' (informational; qubit-space circuit)
        max_degree_main: degree cap for primary XY (O*)
        max_degree_flo: degree cap for FLO edges
        max_degree_j: degree cap for long-range Jastrow graph
        k_clusters_max: maximum number of clusters in k-space stage (≤3 typical)
        use_butterfly: include butterfly pair-hopping stage
        use_k_cluster: include clustered k-space delocalizer stage
        use_ring_connectors: include inter-cluster XY connectors
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        max_degree_main: int = 3,
        max_degree_flo: int = 3,
        max_degree_j: int = 3,
        k_clusters_max: int = 3,
        use_butterfly: bool = True,
        use_k_cluster: bool = True,
        use_ring_connectors: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        # Clamp to device wires to avoid WireError when device has fewer wires
        try:
            dev_wires = getattr(self.device, "wires", None)
            if dev_wires is None and hasattr(self.device, "qml_device"):
                dev_wires = getattr(self.device.qml_device, "wires", None)
            if dev_wires is None and hasattr(self.device, "device"):
                dev_wires = getattr(self.device.device, "wires", None)
            if dev_wires is not None:
                self.n_qubits = min(self.n_qubits, len(dev_wires))
        except Exception:
            pass
        self.mapping = mapping.lower()
        self.max_degree_main = int(max(1, max_degree_main))
        self.max_degree_flo = int(max(1, max_degree_flo))
        self.max_degree_j = int(max(1, max_degree_j))
        self.k_clusters_max = int(max(1, k_clusters_max))
        self.use_butterfly = bool(use_butterfly)
        self.use_k_cluster = bool(use_k_cluster)
        self.use_ring_connectors = bool(use_ring_connectors)

        # System sizes and occupations
        n_spin_orbs = self.hamiltonian.get_spin_orbitals()
        if n_spin_orbs is None or n_spin_orbs <= 0:
            n_spin_orbs = self.n_qubits
        self.M = max(0, n_spin_orbs // 2)  # number of spatial orbitals

        n_act_e = self.hamiltonian.get_active_electrons()
        if n_act_e is None or n_act_e <= 0:
            n_act_e = self.hamiltonian.get_electrons()
        if n_act_e is None:
            n_act_e = 0
        self.n_electrons = int(max(0, n_act_e))
        self.n_occ_spatial = int(min(self.M, self.n_electrons // 2))
        self.n_vir_spatial = max(0, self.M - self.n_occ_spatial)

        # spin-wire helpers
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Build connectivity sets and compute parameterization
        (
            self.flo_pairs,
            self.xy_pairs,
            self.j_pairs,
            self.early_pair_bins,
            self.late_pair_bins,
            self.bf_distances,
            self.clusters,
            self.k_shells,
            self.k_eta_offset_mask,
            self.boundary_D,
            self.connector_short_pairs,
            self.connector_long_pairs,
            self.use_xy_nn_safe,
        ) = self._build_all_sets()

        # Parameter packing
        self.param_slices = {}
        idx = 0

        # 1) FLO angles
        self.param_slices["flo"] = slice(idx, idx + len(self.flo_pairs))
        idx += len(self.flo_pairs)

        # 2) XY^(1)
        self.param_slices["xy1"] = slice(idx, idx + len(self.xy_pairs))
        idx += len(self.xy_pairs)

        # 3) Early pair-hopping bins
        self.param_slices["pair1"] = slice(idx, idx + len(self.early_pair_bins))
        idx += len(self.early_pair_bins)

        # Safety NN-XY before diagonals if occ==0 or vir==0
        self.param_slices["xy_nn_safe"] = slice(idx, idx + (1 if self.use_xy_nn_safe else 0))
        idx += 1 if self.use_xy_nn_safe else 0

        # 4) Long-range Jastrow per-orbital (mu, nu)
        self.param_slices["j_mu"] = slice(idx, idx + self.M)
        idx += self.M
        self.param_slices["j_nu"] = slice(idx, idx + self.M)
        idx += self.M

        # 5) XY^(2)
        self.param_slices["xy2"] = slice(idx, idx + len(self.xy_pairs))
        idx += len(self.xy_pairs)

        # 6) Butterfly pair-hopping stages
        self.param_slices["bf"] = slice(idx, idx + len(self.bf_distances))
        idx += len(self.bf_distances)

        # 7) k-space clustered delocalizer
        # global kappa shells
        self.param_slices["k_kappa"] = slice(idx, idx + len(self.k_shells))
        idx += len(self.k_shells)
        # global eta shells
        self.param_slices["k_eta"] = slice(idx, idx + len(self.k_shells))
        idx += len(self.k_shells)
        # minimal eta offsets: only lowest shell with cluster size>=2
        n_eta_offsets = sum(1 for m in self.k_eta_offset_mask if m)
        self.param_slices["k_deta"] = slice(idx, idx + n_eta_offsets)
        idx += n_eta_offsets
        # boundary circulant gamma1, gamma2 (D={1,(2)})
        self.param_slices["k_gamma"] = slice(idx, idx + len(self.boundary_D))
        idx += len(self.boundary_D)

        # 8) Inter-cluster XY connectors (short/long)
        n_xc = (1 if len(self.connector_short_pairs) > 0 else 0) + (
            1 if len(self.connector_long_pairs) > 0 else 0
        )
        self.param_slices["xy_xc"] = slice(idx, idx + n_xc)
        idx += n_xc

        # 9) NN XY booster
        self.param_slices["xy_nn"] = slice(idx, idx + (1 if self.M > 1 else 0))
        idx += 1 if self.M > 1 else 0

        # 10a) Exchange micro-layer
        has_ex_bin = self.M > 1
        self.param_slices["ex_bin"] = slice(idx, idx + (1 if has_ex_bin else 0))
        idx += 1 if has_ex_bin else 0

        # 10b) Tail pair-density Jastrow D={1,2,(4)}
        self.tail_pd_bins = self._tail_pd_bins()
        self.param_slices["j_pair_tail"] = slice(idx, idx + len(self.tail_pd_bins))
        idx += len(self.tail_pd_bins)

        # 11) Late pair-hopping bins (all present bins)
        self.param_slices["pair2"] = slice(idx, idx + len(self.late_pair_bins))
        idx += len(self.late_pair_bins)

        self.n_params = idx

    # ------------------------- helpers -------------------------
    def _degree_capped_pairs(self, M: int, cap: int, distances: List[int]) -> List[Tuple[int, int]]:
        if M <= 1:
            return []
        deg = {p: 0 for p in range(M)}
        edges: List[Tuple[int, int]] = []
        for d in distances:
            for p in range(M - d):
                q = p + d
                if deg[p] < cap and deg[q] < cap:
                    e = (p, q)
                    edges.append(e)
                    deg[p] += 1
                    deg[q] += 1
        edges = list({tuple(sorted(e)) for e in edges})
        edges.sort()
        return edges

    def _two_color_pairs(self, M: int, d: int) -> List[List[Tuple[int, int]]]:
        layers: List[List[Tuple[int, int]]] = []
        layer0 = [(p, p + d) for p in range(0, max(0, M - d), 2)]
        layer1 = [(p, p + d) for p in range(1, max(0, M - d), 2)]
        if layer0:
            layers.append(layer0)
        if layer1:
            layers.append(layer1)
        return layers

    def _graph_diameter(self, M: int, edges: List[Tuple[int, int]]) -> int:
        if M <= 1 or len(edges) == 0:
            return 0
        adj = [[] for _ in range(M)]
        for (u, v) in edges:
            adj[u].append(v)
            adj[v].append(u)
        def bfs(s: int) -> int:
            from collections import deque
            dist = [-1] * M
            dist[s] = 0
            dq = deque([s])
            far = 0
            while dq:
                u = dq.popleft()
                for w in adj[u]:
                    if dist[w] == -1:
                        dist[w] = dist[u] + 1
                        far = max(far, dist[w])
                        dq.append(w)
            return far
        diam = 0
        for i in range(M):
            diam = max(diam, bfs(i))
        return diam

    def _tail_pd_bins(self) -> List[int]:
        # D_pd={1,2,(4 when diam(O*)>=4)}
        M = self.M
        bins: List[int] = []
        if M > 1:
            bins.append(1)
        if M > 2:
            bins.append(2)
        diam = self._graph_diameter(M, self.xy_pairs)
        if diam >= 4:
            bins.append(4)
        return bins

    def _build_all_sets(self):
        M = self.M
        n_occ = self.n_occ_spatial

        # 1) FLO edges (occ→vir), screened, degree-capped, s per occupied
        flo_pairs: List[Tuple[int, int]] = []
        s = min(3, max(1, math.ceil(math.log2(max(2, M)))))
        if n_occ > 0 and M - n_occ > 0:
            deg_v = {a: 0 for a in range(n_occ, M)}
            for i in range(n_occ):
                added = 0
                for a in range(n_occ, M):
                    if added >= s:
                        break
                    if deg_v[a] >= self.max_degree_flo:
                        continue
                    flo_pairs.append((i, a))
                    deg_v[a] += 1
                    added += 1
        if len(flo_pairs) == 0 and (n_occ > 0 and M - n_occ > 0):
            for i in range(n_occ):
                a = n_occ
                if a < M:
                    flo_pairs.append((i, a))

        # 2) XY O* with degree cap and safety augmentation (NN ring)
        xy_pairs = self._degree_capped_pairs(M, self.max_degree_main, distances=[1, 2])
        if len(xy_pairs) < max(1, M - 1):
            ring = [(p, p + 1) for p in range(0, max(0, M - 1))]
            xy_pairs = list({tuple(sorted(e)) for e in (xy_pairs + ring)})
            xy_pairs.sort()

        # 3) Jastrow graph J*
        j_pairs = self._degree_capped_pairs(M, self.max_degree_j, distances=[1, 2])
        if len(j_pairs) == 0 and M > 1:
            j_pairs = [(p, p + 1) for p in range(M - 1)]

        # 4) Pair-hopping bins
        early_pair_bins = [1] if M > 1 else []
        late_pair_bins = [d for d in [1, 2, 4] if d < M]

        # 5) Butterfly dyadic distances
        bf_distances: List[int] = []
        if self.use_butterfly and M > 1:
            d = 1
            while d < M:
                bf_distances.append(d)
                d *= 2
            if len(bf_distances) == 0:
                bf_distances = [1]
        if len(bf_distances) == 0 and M > 1:
            bf_distances = [1]

        # 6) Clusters for k-space stage
        clusters: List[List[int]] = []
        if self.use_k_cluster and M > 1:
            K = min(self.k_clusters_max, max(1, 2 if M < 8 else 3))
            K = min(K, M)
            sizes = [M // K + (1 if i < M % K else 0) for i in range(K)]
            start = 0
            for s_ in sizes:
                clusters.append(list(range(start, start + s_)))
                start += s_
        else:
            clusters = [list(range(M))] if M > 0 else []

        # k-shells: compact set, global |k| sharing; prefer [1,(2)]
        max_c = max((len(c) for c in clusters), default=0)
        if self.use_k_cluster and max_c >= 2:
            k_shells = [1]
            if max_c >= 4:
                k_shells.append(2)
        else:
            k_shells = []

        # minimal eta offsets: only lowest shell per cluster if size>=2
        k_eta_offset_mask: List[bool] = []
        if self.use_k_cluster and len(k_shells) > 0:
            for c in clusters:
                k_eta_offset_mask.append(len(c) >= 2)
        else:
            k_eta_offset_mask = [False for _ in clusters]

        # boundary circulant distances always include d=1; include d=2 if size permits
        boundary_D: List[int] = []
        if M > 1:
            boundary_D.append(1)
        if M > 2:
            boundary_D.append(2)

        # 8) Inter-cluster connectors (short ring and optional long)
        connector_short_pairs: List[Tuple[int, int]] = []
        connector_long_pairs: List[Tuple[int, int]] = []
        if self.use_ring_connectors and len(clusters) > 1:
            K = len(clusters)
            for c in range(K):
                left = clusters[c][-1]
                right = clusters[(c + 1) % K][0]
                connector_short_pairs.append((left, right))
            if K > 2:
                for c in range(K):
                    medoid = clusters[c][len(clusters[c]) // 2]
                    other = clusters[(c + 2) % K][0]
                    connector_long_pairs.append((medoid, other))
        if len(clusters) > 1 and len(connector_short_pairs) == 0:
            a = clusters[0][len(clusters[0]) // 2]
            b = clusters[1][len(clusters[1]) // 2]
            connector_short_pairs = [(a, b)]

        # 9) Safety NN-XY prior to diagonals if empty occ or vir
        use_xy_nn_safe = (n_occ == 0 or (M - n_occ) == 0) and M > 1

        return (
            flo_pairs,
            xy_pairs,
            j_pairs,
            early_pair_bins,
            late_pair_bins,
            bf_distances,
            clusters,
            k_shells,
            k_eta_offset_mask,
            boundary_D,
            connector_short_pairs,
            connector_long_pairs,
            use_xy_nn_safe,
        )

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        M = self.M
        if self.n_qubits <= 0:
            return

        # Prepare Hartree-Fock reference (use plain Python list to avoid NumPy subclass warnings)
        occ_so = int(min(self.n_qubits, self.n_electrons))
        hf_bits = [1 if i < occ_so else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        s_flo = self.param_slices["flo"]
        s_xy1 = self.param_slices["xy1"]
        s_pair1 = self.param_slices["pair1"]
        s_xy_nn_safe = self.param_slices["xy_nn_safe"]
        s_j_mu = self.param_slices["j_mu"]
        s_j_nu = self.param_slices["j_nu"]
        s_xy2 = self.param_slices["xy2"]
        s_bf = self.param_slices["bf"]
        s_k_kappa = self.param_slices["k_kappa"]
        s_k_eta = self.param_slices["k_eta"]
        s_k_deta = self.param_slices["k_deta"]
        s_k_gamma = self.param_slices["k_gamma"]
        s_xy_xc = self.param_slices["xy_xc"]
        s_xy_nn = self.param_slices["xy_nn"]
        s_ex_bin = self.param_slices["ex_bin"]
        s_j_pair_tail = self.param_slices["j_pair_tail"]
        s_pair2 = self.param_slices["pair2"]

        # 1) U_FLO (α/β tied)
        theta_flo = params[s_flo]
        for (k, (i, a)) in enumerate(self.flo_pairs):
            t = theta_flo[k]
            qml.SingleExcitation(phi=t, wires=[self.alpha(i), self.alpha(a)])
            qml.SingleExcitation(phi=t, wires=[self.beta(i), self.beta(a)])

        # 2) U_XY^(1)
        theta_xy1 = params[s_xy1]
        for (k, (p, q)) in enumerate(self.xy_pairs):
            ang = theta_xy1[k]
            qml.SingleExcitation(phi=ang, wires=[self.alpha(p), self.alpha(q)])
            qml.SingleExcitation(phi=ang, wires=[self.beta(p), self.beta(q)])

        # 3) Early thin pair-hopping (shortest bins)
        eta1 = params[s_pair1]
        for (k, d) in enumerate(self.early_pair_bins):
            angle = eta1[k]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.FermionicDoubleExcitation(
                        angle, wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)]
                    )

        # Safety NN-XY before diagonals if needed
        if self.use_xy_nn_safe and (s_xy_nn_safe.stop - s_xy_nn_safe.start) == 1:
            lam_safe = params[s_xy_nn_safe][0]
            for layer in self._two_color_pairs(M, 1):
                for (p, q) in layer:
                    qml.SingleExcitation(phi=lam_safe, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=lam_safe, wires=[self.beta(p), self.beta(q)])

        # 4) Long-range Jastrow (additive ZZ-like)
        mu = params[s_j_mu]
        nu = params[s_j_nu]
        for (p, q) in self.j_pairs:
            mu_sum = float(mu[p] + mu[q]) if len(mu) >= self.M else 0.0
            nu_sum = float(nu[p] + nu[q]) if len(nu) >= self.M else 0.0
            qml.CPhase(phi=mu_sum + nu_sum, wires=[self.alpha(p), self.alpha(q)])
            qml.CPhase(phi=mu_sum + nu_sum, wires=[self.beta(p), self.beta(q)])
            qml.CPhase(phi=mu_sum - nu_sum, wires=[self.alpha(p), self.beta(q)])
            qml.CPhase(phi=mu_sum - nu_sum, wires=[self.beta(p), self.alpha(q)])

        # 5) U_XY^(2)
        theta_xy2 = params[s_xy2]
        for (k, (p, q)) in enumerate(self.xy_pairs):
            ang = theta_xy2[k]
            qml.SingleExcitation(phi=ang, wires=[self.alpha(p), self.alpha(q)])
            qml.SingleExcitation(phi=ang, wires=[self.beta(p), self.beta(q)])

        # 6) Butterfly pair-hopping (dyadic distances)
        eta_bf = params[s_bf]
        for (k, d) in enumerate(self.bf_distances):
            angle = eta_bf[k]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.FermionicDoubleExcitation(
                        angle, wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)]
                    )

        # 7) Clustered k-space delocalizer: global kappa, global eta + minimal cluster eta-offsets (lowest shell)
        kappa = params[s_k_kappa]
        eta_k = params[s_k_eta]
        deta = params[s_k_deta]
        off_ptr = 0
        for (ci, cl) in enumerate(self.clusters):
            if len(self.k_shells) == 0 or len(cl) < 2:
                continue
            a_w = [self.alpha(p) for p in cl]
            b_w = [self.beta(p) for p in cl]
            qml.QFT(wires=a_w)
            qml.QFT(wires=b_w)
            for (sj, shell_d) in enumerate(self.k_shells):
                k_angle = kappa[sj]
                p_angle = eta_k[sj]
                if sj == 0 and self.k_eta_offset_mask[ci]:
                    p_angle = p_angle + deta[off_ptr]
                n_c = len(cl)
                for start in range(0, n_c - shell_d, 2):
                    p = cl[start]
                    q = cl[start + shell_d]
                    qml.SingleExcitation(phi=k_angle, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=k_angle, wires=[self.beta(p), self.beta(q)])
                    qml.FermionicDoubleExcitation(
                        p_angle, wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)]
                    )
                if sj == 0 and self.k_eta_offset_mask[ci]:
                    off_ptr += 1
            qml.adjoint(qml.QFT)(wires=a_w)
            qml.adjoint(qml.QFT)(wires=b_w)

        # boundary circulant U_circ (D={1,(2)})
        gamma = params[s_k_gamma]
        for (gi, d) in enumerate(self.boundary_D):
            g = gamma[gi]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.SingleExcitation(phi=g, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=g, wires=[self.beta(p), self.beta(q)])

        # 8) Inter-cluster XY connectors: two shared angles (short, long)
        xc_params = params[s_xy_xc]
        xc_idx = 0
        if len(self.connector_short_pairs) > 0:
            lam_s = xc_params[xc_idx]
            xc_idx += 1
            for (p, q) in self.connector_short_pairs:
                qml.SingleExcitation(phi=lam_s, wires=[self.alpha(p), self.alpha(q)])
                qml.SingleExcitation(phi=lam_s, wires=[self.beta(p), self.beta(q)])
        if len(self.connector_long_pairs) > 0:
            lam_l = xc_params[xc_idx]
            for (p, q) in self.connector_long_pairs:
                qml.SingleExcitation(phi=lam_l, wires=[self.alpha(p), self.alpha(q)])
                qml.SingleExcitation(phi=lam_l, wires=[self.beta(p), self.beta(q)])

        # 9) NN XY booster
        if self.M > 1 and (s_xy_nn.stop - s_xy_nn.start) == 1:
            lam = params[s_xy_nn][0]
            for layer in self._two_color_pairs(M, 1):
                for (p, q) in layer:
                    qml.SingleExcitation(phi=lam, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=lam, wires=[self.beta(p), self.beta(q)])

        # 10a) Tail SU(2) exchange micro-layer
        if self.M > 1 and (s_ex_bin.stop - s_ex_bin.start) == 1:
            chi = params[s_ex_bin][0]
            k = max(0, (self.M // 2) - 1)
            p, q = k, k + 1
            qml.IsingXX(phi=chi, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingYY(phi=chi, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXX(phi=chi, wires=[self.beta(p), self.beta(q)])
            qml.IsingYY(phi=chi, wires=[self.beta(p), self.beta(q)])

        # 10b) Tail pair-density Jastrow up to d=4 when available
        xi = params[s_j_pair_tail]
        for (bi, d) in enumerate(self.tail_pd_bins):
            ang = xi[bi]
            for (p, q) in [(p, p + d) for p in range(0, max(0, M - d))]:
                qml.CPhase(phi=0.25 * ang, wires=[self.alpha(p), self.beta(p)])
                qml.CPhase(phi=0.25 * ang, wires=[self.alpha(q), self.beta(q)])
                qml.CPhase(phi=0.25 * ang, wires=[self.alpha(p), self.alpha(q)])
                qml.CPhase(phi=0.25 * ang, wires=[self.beta(p), self.beta(q)])

        # 11) Late pair-hopping (all bins present)
        eta2 = params[s_pair2]
        for (k, d) in enumerate(self.late_pair_bins):
            angle = eta2[k]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.FermionicDoubleExcitation(
                        angle, wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)]
                    )
