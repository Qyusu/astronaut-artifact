from typing import cast, List, Tuple, Dict, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CKD_r2lrJ_PairJlr_EXbin_2PH_xPH_NN_Scale(BaseVQEAnsatz):
    """CKD-r2lrJ+PairJ(lr)-EXbin-2PH+xPH-NN-Scale ansatz.

    Fixed layer order:
        1) U_FLO               2) U_XY^(1)      3) U_pair^(1)
        4) U_J^{r2}            5) U_k^Cluster   6) U_XY^NN
        7) U_XY^(2)            8) U_EX^bin      9) U_J^{pair,lr}
        10) U_pair^x           11) U_pair^(2)

    Per-block scales (always 12 parameters in this order):
        s_FLO, s_XY1, s_PH1, s_r2, s_k, s_bc, s_NN, s_XY2, s_EX, s_pJ, s_xPH, s_PH2

    Hyperparameters are auto-sized from the Hamiltonian via allowed get_* API only.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        max_virtuals_per_occ: Optional[int] = None,
        delta_FLO: int = 3,
        delta_main: int = 3,
        delta_J: int = 3,
        delta_pair: int = 1,
        delta_pairJ: int = 2,
        K_ex: Optional[int] = None,
        K_pairJ: Optional[int] = None,
        D_PH: Optional[List[int]] = None,
        D_ex: Optional[List[int]] = None,
        D_pd: Optional[List[int]] = None,
        K_cl: Optional[int] = None,
        use_boundary_circulant: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # spatial orbitals

        # Electrons for HF preparation
        try:
            ae = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ae = 0
        if ae > 0:
            self.nelec: int = min(ae, self.n_qubits)
        else:
            self.nelec = min(int(self.hamiltonian.get_electrons()), self.n_qubits)
        self.N_occ_spatial: int = max(0, min(self.M, self.nelec // 2))

        # Hyperparameters
        self.mapping: str = mapping.lower()
        self.delta_FLO: int = int(delta_FLO)
        self.delta_main: int = int(delta_main)
        self.delta_J: int = int(delta_J)
        self.delta_pair: int = int(delta_pair)
        self.delta_pairJ: int = int(delta_pairJ)
        self.use_boundary_circulant: bool = bool(use_boundary_circulant)

        if max_virtuals_per_occ is None:
            self.s_virtuals_per_occ: int = max(1, min(3, math.ceil(math.log2(self.M)) if self.M > 1 else 1))
        else:
            self.s_virtuals_per_occ = max(1, int(max_virtuals_per_occ))

        if K_ex is None:
            self.K_ex: int = max(0, math.ceil(0.5 * self.M))
        else:
            self.K_ex = max(0, int(K_ex))

        if K_pairJ is None:
            self.K_pairJ: int = max(0, math.ceil(0.5 * self.M))
        else:
            self.K_pairJ = max(0, int(K_pairJ))

        if D_PH is None:
            self.D_PH: List[int] = [d for d in [1, 2] if d < self.M]
        else:
            self.D_PH = [int(d) for d in D_PH if 0 < d < self.M]

        if D_ex is None:
            self.D_ex: List[int] = [1] if self.M < 6 else [d for d in [1, 2] if d < self.M]
        else:
            self.D_ex = [int(d) for d in D_ex if 0 < d < self.M]

        if D_pd is None:
            # Distance bins for pair-density low-rank: {1,2,4,8,... < M}
            bins: List[int] = []
            val = 1
            while val < self.M:
                bins.append(val)
                val *= 2
            self.D_pd: List[int] = bins
        else:
            self.D_pd = sorted({int(d) for d in D_pd if 0 < d < self.M})

        if K_cl is None:
            self.K_cl: int = 1 if self.M <= 6 else (2 if self.M <= 12 else 3)
        else:
            self.K_cl = max(1, min(3, int(K_cl)))

        # Build topology and sparse operator graphs
        self._build_graphs_and_topology()

        # Parameter accounting
        self._n_scales: int = 12
        self.n_flo: int = len(self.E_FLO)
        self.n_xy_edges: int = len(self.O_edges)
        self.n_ph1_bins: int = len(self.PH1_bins)
        # Rank-2 Jastrow: 4M + 2 global (alpha,beta)
        self.n_mu: int = self.M
        self.n_nu: int = self.M
        self.n_u: int = self.M
        self.n_v: int = self.M
        self.n_r2_globals: int = 2  # alpha, beta
        # Cluster delocalizer
        self.n_k_cluster: int = sum(len(v) for v in self.kcluster_params_per_cluster.values())
        self.n_boundary: int = 2 if (self.use_boundary_circulant and len(self.clusters) > 1) else 0
        # NN
        self.n_nn: int = 1 if self.M > 1 else 0
        # XY2
        self.n_xy2_edges: int = len(self.O_edges)
        # Exchange
        self.n_ex_bins: int = len(self.EX_bins)
        # Pair-density low-rank: w_p (M) + gamma per bin
        self.n_w: int = self.M
        self.n_gamma_pd: int = len(self.D_pd)
        # xPH
        self.n_xph: int = 1 if len(self.xph_connectors) > 0 else 0
        # PH2 bins
        self.n_ph2_bins: int = len(self.PH2_bins)

        self.n_params = (
            self._n_scales
            + self.n_flo
            + self.n_xy_edges
            + self.n_ph1_bins
            + self.n_mu
            + self.n_nu
            + self.n_u
            + self.n_v
            + self.n_r2_globals
            + self.n_k_cluster
            + self.n_boundary
            + self.n_nn
            + self.n_xy2_edges
            + self.n_ex_bins
            + self.n_w
            + self.n_gamma_pd
            + self.n_xph
            + self.n_ph2_bins
        )

    # ------------------------ helpers: indices and graphs ------------------------
    def _w_alpha(self, p: int) -> int:
        return 2 * p

    def _w_beta(self, p: int) -> int:
        return 2 * p + 1

    def _pairs_by_distance(self, max_dist: Optional[int] = None) -> Dict[int, List[Tuple[int, int]]]:
        pairs: Dict[int, List[Tuple[int, int]]] = {}
        md = self.M - 1 if max_dist is None else min(max_dist, self.M - 1)
        for d in range(1, md + 1):
            lst: List[Tuple[int, int]] = []
            for p in range(self.M - d):
                q = p + d
                lst.append((p, q))
            if lst:
                pairs[d] = lst
        return pairs

    def _select_edges_with_caps(
        self,
        distances: List[int],
        cap: int,
        limit: Optional[int] = None,
    ) -> List[Tuple[int, int]]:
        if cap <= 0:
            return []
        deg = [0] * self.M
        selected: List[Tuple[int, int]] = []
        for d in sorted(distances):
            for (p, q) in self._pairs_by_distance().get(d, []):
                if deg[p] < cap and deg[q] < cap:
                    selected.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
                    if limit is not None and len(selected) >= limit:
                        return selected
        return selected

    def _split_clusters(self, K: int) -> List[List[int]]:
        K = max(1, min(K, self.M))
        sizes = [self.M // K] * K
        for i in range(self.M % K):
            sizes[i] += 1
        clusters: List[List[int]] = []
        start = 0
        for s in sizes:
            clusters.append(list(range(start, start + s)))
            start += s
        return [c for c in clusters if len(c) > 0]

    def _cluster_medoids(self, clusters: List[List[int]]) -> List[int]:
        meds: List[int] = []
        for c in clusters:
            meds.append(c[len(c) // 2])
        return meds

    def _bin_distance(self, d: int, bins: List[int]) -> int:
        # Map a distance d to the largest bin value <= d (fallback to smallest)
        if not bins:
            return d
        b = bins[0]
        for x in bins:
            if x <= d:
                b = x
            else:
                break
        return b

    def _build_graphs_and_topology(self) -> None:
        # FLO edges: connect occupied i to top s virtuals (heuristic by proximity)
        self.E_FLO: List[Tuple[int, int]] = []
        if self.N_occ_spatial > 0 and self.N_occ_spatial < self.M:
            deg = [0] * self.M
            for i in range(self.N_occ_spatial):
                vcount = 0
                for off in range(self.M - self.N_occ_spatial):
                    a = self.N_occ_spatial + ((i + off) % (self.M - self.N_occ_spatial))
                    if deg[i] < self.delta_FLO and deg[a] < self.delta_FLO:
                        self.E_FLO.append((i, a))
                        deg[i] += 1
                        deg[a] += 1
                        vcount += 1
                    if vcount >= self.s_virtuals_per_occ:
                        break

        # O* edges for XY (degree-capped, distances 1 and 2)
        O_distances = [d for d in [1, 2] if d < self.M]
        O_all: List[Tuple[int, int]] = []
        deg = [0] * self.M
        for d in O_distances:
            for p, q in self._pairs_by_distance().get(d, []):
                if deg[p] < self.delta_main and deg[q] < self.delta_main:
                    O_all.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        self.O_edges: List[Tuple[int, int]] = O_all
        self.O_edges_by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in O_distances}
        for (p, q) in self.O_edges:
            d = abs(q - p)
            if d in self.O_edges_by_d:
                self.O_edges_by_d[d].append((p, q))

        # Pair-hopping selection using O* edges, per-orbital cap Δ_pair
        ph_deg = [0] * self.M
        PH_selected_by_d: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.D_PH}
        for d in sorted(self.D_PH):
            for (p, q) in self.O_edges_by_d.get(d, []):
                if ph_deg[p] < self.delta_pair and ph_deg[q] < self.delta_pair:
                    PH_selected_by_d[d].append((p, q))
                    ph_deg[p] += 1
                    ph_deg[q] += 1
        present_d = [d for d, lst in PH_selected_by_d.items() if len(lst) > 0]
        if len(present_d) == 0 and len(self.O_edges) > 0:
            min_d = min(abs(q - p) for (p, q) in self.O_edges)
            PH_selected_by_d[min_d] = [e for e in self.O_edges if abs(e[1] - e[0]) == min_d]
            present_d = [min_d]
        self.PH1_bins: List[int] = ([] if len(present_d) == 0 else [min(present_d)])
        self.PH2_bins: List[int] = sorted(set(present_d))
        self.PH_edges_by_bin: Dict[int, List[Tuple[int, int]]] = PH_selected_by_d

        # Rank-2 Jastrow pairs J* (Δ_J cap, prefer d=1..3)
        J_distances = [d for d in [1, 2, 3] if d < self.M]
        self.J_edges: List[Tuple[int, int]] = self._select_edges_with_caps(J_distances, self.delta_J)

        # Exchange edges by bins, limited to K_ex
        EX_edges_all: List[Tuple[int, int]] = []
        for d in sorted(self.D_ex):
            EX_edges_all.extend(self._pairs_by_distance().get(d, []))
        EX_edges_all = EX_edges_all[: self.K_ex] if self.K_ex > 0 else []
        self.EX_bins: List[int] = sorted({abs(q - p) for (p, q) in EX_edges_all})
        self.EX_edges_by_bin: Dict[int, List[Tuple[int, int]]] = {d: [] for d in self.EX_bins}
        for (p, q) in EX_edges_all:
            d = abs(q - p)
            if d in self.EX_edges_by_bin:
                self.EX_edges_by_bin[d].append((p, q))

        # Pair-density low-rank selection J_pair* with per-orbital cap Δ_pairJ, prioritize short distances
        pd_deg = [0] * self.M
        PairJ_edges: List[Tuple[int, int]] = []
        for d in range(1, max(2, min(self.M, 4))):  # d=1..3 prioritized
            for (p, q) in self._pairs_by_distance().get(d, []):
                if len(PairJ_edges) >= self.K_pairJ:
                    break
                if pd_deg[p] < self.delta_pairJ and pd_deg[q] < self.delta_pairJ:
                    PairJ_edges.append((p, q))
                    pd_deg[p] += 1
                    pd_deg[q] += 1
            if len(PairJ_edges) >= self.K_pairJ:
                break
        # Bin these pairs according to D_pd (power-of-two bins)
        self.PairJ_edges_by_bin: Dict[int, List[Tuple[int, int]]] = {b: [] for b in self.D_pd}
        for (p, q) in PairJ_edges:
            d = abs(q - p)
            b = self._bin_distance(d, self.D_pd)
            if b in self.PairJ_edges_by_bin:
                self.PairJ_edges_by_bin[b].append((p, q))
        # ensure bins list for params
        self.PairJ_bins: List[int] = [b for b in self.D_pd if len(self.PairJ_edges_by_bin.get(b, [])) > 0]

        # Clusters: contiguous partition
        self.clusters: List[List[int]] = self._split_clusters(self.K_cl)
        self.kcluster_params_per_cluster: Dict[int, List[int]] = {}
        for ci, c in enumerate(self.clusters):
            dmax = min(2, max(0, len(c) - 1))
            self.kcluster_params_per_cluster[ci] = [d for d in range(1, dmax + 1)]
        # Boundary circulant connectors
        self.boundary_pairs_d1: List[Tuple[int, int]] = []
        self.boundary_pairs_d2: List[Tuple[int, int]] = []
        if self.use_boundary_circulant and len(self.clusters) > 1:
            for ci in range(len(self.clusters) - 1):
                left = self.clusters[ci]
                right = self.clusters[ci + 1]
                if len(left) > 0 and len(right) > 0:
                    self.boundary_pairs_d1.append((left[-1], right[0]))
                    if len(left) > 1:
                        self.boundary_pairs_d2.append((left[-2], right[0]))
                    if len(right) > 1:
                        self.boundary_pairs_d2.append((left[-1], right[1]))
        # Inter-cluster pair-hopping connectors: medoids of adjacent clusters
        self.xph_connectors: List[Tuple[int, int]] = []
        meds = self._cluster_medoids(self.clusters)
        for ci in range(len(meds) - 1):
            self.xph_connectors.append((meds[ci], meds[ci + 1]))

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the CKD-r2lrJ+PairJ(lr)-EXbin-2PH+xPH-NN-Scale ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # Hartree-Fock reference |HF> in interleaved spin ordering
        bitstr = qml.numpy.zeros(self.n_qubits, dtype=int)
        for p in range(self.N_occ_spatial):
            bitstr[self._w_alpha(p)] = 1
            bitstr[self._w_beta(p)] = 1
        qml.BasisState(state=bitstr, wires=range(self.n_qubits))

        idx = 0
        # Per-block scales (12)
        s_FLO = params[idx]; idx += 1
        s_XY1 = params[idx]; idx += 1
        s_PH1 = params[idx]; idx += 1
        s_r2 = params[idx]; idx += 1
        s_k = params[idx]; idx += 1
        s_bc = params[idx]; idx += 1
        s_NN = params[idx]; idx += 1
        s_XY2 = params[idx]; idx += 1
        s_EX = params[idx]; idx += 1
        s_pJ = params[idx]; idx += 1
        s_xPH = params[idx]; idx += 1
        s_PH2 = params[idx]; idx += 1

        # FLO
        flo_angles = [params[idx + i] for i in range(self.n_flo)]
        idx += self.n_flo
        # XY^(1)
        xy1_angles = [params[idx + i] for i in range(self.n_xy_edges)]
        idx += self.n_xy_edges
        # PH1 (bins)
        ph1_angles_by_bin: Dict[int, float] = {}
        for b in self.PH1_bins:
            ph1_angles_by_bin[b] = params[idx]
            idx += 1
        # Rank-2 Jastrow params: μ, ν, u, v, and globals α, β
        mu = [params[idx + i] for i in range(self.n_mu)]
        idx += self.n_mu
        nu = [params[idx + i] for i in range(self.n_nu)]
        idx += self.n_nu
        uvec = [params[idx + i] for i in range(self.n_u)]
        idx += self.n_u
        vvec = [params[idx + i] for i in range(self.n_v)]
        idx += self.n_v
        alpha_val = params[idx]; idx += 1
        beta_val = params[idx]; idx += 1
        # k-Cluster per cluster per |d|
        kcluster_angles: Dict[int, Dict[int, float]] = {}
        for ci, dlist in self.kcluster_params_per_cluster.items():
            kcluster_angles[ci] = {}
            for d in dlist:
                kcluster_angles[ci][d] = params[idx]
                idx += 1
        # boundary circulant (gamma1, gamma2)
        gamma1 = gamma2 = 0.0
        if self.n_boundary == 2:
            gamma1 = params[idx]; idx += 1
            gamma2 = params[idx]; idx += 1
        # NN booster
        lam_NN = 0.0
        if self.n_nn == 1:
            lam_NN = params[idx]
            idx += 1
        # XY^(2)
        xy2_angles = [params[idx + i] for i in range(self.n_xy2_edges)]
        idx += self.n_xy2_edges
        # EX bins
        ex_angles_by_bin: Dict[int, float] = {}
        for b in self.EX_bins:
            ex_angles_by_bin[b] = params[idx]
            idx += 1
        # Pair-density low-rank params
        w_vec = [params[idx + i] for i in range(self.n_w)]
        idx += self.n_w
        gamma_pd_by_bin: Dict[int, float] = {}
        for b in self.D_pd:
            gamma_pd_by_bin[b] = params[idx]
            idx += 1
        # xPH shared angle
        eta_x = 0.0
        if self.n_xph == 1:
            eta_x = params[idx]
            idx += 1
        # PH2 (bins)
        ph2_angles_by_bin: Dict[int, float] = {}
        for b in self.PH2_bins:
            ph2_angles_by_bin[b] = params[idx]
            idx += 1

        # 1) U_FLO: occ-vir XY per pair (α/β tied)
        for (phi, (i, a)) in zip(flo_angles, self.E_FLO):
            ang = s_FLO * phi
            qml.IsingXY(phi=ang, wires=[self._w_alpha(i), self._w_alpha(a)])
            qml.IsingXY(phi=ang, wires=[self._w_beta(i), self._w_beta(a)])

        # 2) U_XY^(1): screened XY on O*
        for (ang0, (p, q)) in zip(xy1_angles, self.O_edges):
            ang = s_XY1 * ang0
            qml.IsingXY(phi=ang, wires=[self._w_alpha(p), self._w_alpha(q)])
            qml.IsingXY(phi=ang, wires=[self._w_beta(p), self._w_beta(q)])

        # 3) U_pair^(1): early thin singlet pair-hopping (shortest bin)
        for d in self.PH1_bins:
            eta = s_PH1 * ph1_angles_by_bin.get(d, 0.0)
            for (p, q) in self.PH_edges_by_bin.get(d, []):
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self._w_alpha(p), self._w_beta(p)],
                    wires2=[self._w_alpha(q), self._w_beta(q)],
                )

        # 4) U_J^{r2}: rank-2 low-rank spin-resolved Jastrow (ZZ-type compilation)
        def zz(c: float, w1: int, w2: int):
            if c != 0.0:
                qml.IsingZZ(phi=2.0 * c, wires=[w1, w2])

        for (p, q) in self.J_edges:
            # zeta for density-density, xi for spin-spin (n_a-n_b)(n_a'-n_b')
            zeta = s_r2 * (mu[p] + mu[q]) + (s_r2 * alpha_val) * (s_r2 * uvec[p]) * (s_r2 * uvec[q])
            xi = s_r2 * (nu[p] + nu[q]) + (s_r2 * beta_val) * (s_r2 * vvec[p]) * (s_r2 * vvec[q])
            pa, qa = self._w_alpha(p), self._w_alpha(q)
            pb, qb = self._w_beta(p), self._w_beta(q)
            # density-density (same-spin ZZ)
            zz(zeta, pa, qa)
            zz(zeta, pb, qb)
            # spin-spin via combination of ZZ terms
            zz(xi, pa, qa)
            zz(xi, pb, qb)
            zz(-xi, pa, qb)
            zz(-xi, pb, qa)

        # 5) U_k^Cluster: intra-cluster XY by |d| plus boundary circulant (D={1,2})
        for ci, c in enumerate(self.clusters):
            dlist = self.kcluster_params_per_cluster.get(ci, [])
            for d in dlist:
                kappa = s_k * kcluster_angles[ci][d]
                for i in range(len(c) - d):
                    p = c[i]
                    q = c[i + d]
                    qml.IsingXY(phi=kappa, wires=[self._w_alpha(p), self._w_alpha(q)])
                    qml.IsingXY(phi=kappa, wires=[self._w_beta(p), self._w_beta(q)])
        if self.n_boundary == 2:
            if abs(gamma1) > 0.0:
                for (p, q) in self.boundary_pairs_d1:
                    qml.IsingXY(phi=s_bc * gamma1, wires=[self._w_alpha(p), self._w_alpha(q)])
                    qml.IsingXY(phi=s_bc * gamma1, wires=[self._w_beta(p), self._w_beta(q)])
            if abs(gamma2) > 0.0:
                for (p, q) in self.boundary_pairs_d2:
                    qml.IsingXY(phi=s_bc * gamma2, wires=[self._w_alpha(p), self._w_alpha(q)])
                    qml.IsingXY(phi=s_bc * gamma2, wires=[self._w_beta(p), self._w_beta(q)])

        # 6) U_XY^NN: nearest-neighbor XY booster
        if self.M > 1 and self.n_nn == 1:
            for p in range(self.M - 1):
                q = p + 1
                qml.IsingXY(phi=s_NN * lam_NN, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingXY(phi=s_NN * lam_NN, wires=[self._w_beta(p), self._w_beta(q)])

        # 7) U_XY^(2): second XY on O*
        for (ang0, (p, q)) in zip(xy2_angles, self.O_edges):
            ang = s_XY2 * ang0
            qml.IsingXY(phi=ang, wires=[self._w_alpha(p), self._w_alpha(q)])
            qml.IsingXY(phi=ang, wires=[self._w_beta(p), self._w_beta(q)])

        # 8) U_EX^bin: exchange micro-layer (binned by distance)
        for d in self.EX_bins:
            chi = s_EX * ex_angles_by_bin.get(d, 0.0)
            for (p, q) in self.EX_edges_by_bin.get(d, []):
                qml.IsingXY(phi=chi, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingXY(phi=chi, wires=[self._w_beta(p), self._w_beta(q)])

        # 9) U_J^{pair,lr}: low-rank pair-density Jastrow (4-body ZZZZ per pair)
        for b in self.PairJ_bins:
            gamma_b = s_pJ * gamma_pd_by_bin.get(b, 0.0)
            for (p, q) in self.PairJ_edges_by_bin.get(b, []):
                xi_lr = s_pJ * (w_vec[p] + w_vec[q]) + gamma_b
                wires = [self._w_alpha(p), self._w_beta(p), self._w_alpha(q), self._w_beta(q)]
                qml.PauliRot(theta=xi_lr, pauli_word="ZZZZ", wires=wires)

        # 10) U_pair^x: inter-cluster pair-hopping across connectors
        if self.n_xph == 1 and abs(eta_x) > 0.0:
            for (p, q) in self.xph_connectors:
                qml.FermionicDoubleExcitation(
                    weight=s_xPH * eta_x,
                    wires1=[self._w_alpha(p), self._w_beta(p)],
                    wires2=[self._w_alpha(q), self._w_beta(q)],
                )

        # 11) U_pair^(2): late thin pair-hopping with all bins
        for d in self.PH2_bins:
            eta = s_PH2 * ph2_angles_by_bin.get(d, 0.0)
            for (p, q) in self.PH_edges_by_bin.get(d, []):
                qml.FermionicDoubleExcitation(
                    weight=eta,
                    wires1=[self._w_alpha(p), self._w_beta(p)],
                    wires2=[self._w_alpha(q), self._w_beta(q)],
                )
