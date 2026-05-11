from typing import cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Dict


class Cluster_kDeloc_lrJ_EXbin_2PH_NN(BaseVQEAnsatz):
    """Cluster-kDeloc-lrJ-EXbin-2PH-NN: FLO–2XY with Clustered Hybrid Delocalization,
    Low-Rank Jastrow, Exchange Micro-Layer, Split Pair-Hopping, and NN Booster.

    Fixed layer order:
      1) U_FLO
      2) U_XY^(1)
      3) U_pair^(1)
      4) U_J^lr
      5) U_EX^bin
      6) U_XY^(2)
      7) U_k^Cluster (per-cluster k-delocalizer + boundary short circulant)
      8) U_XY^NN
      9) U_pair^(2)

    Hyperparameters use screened, degree-capped sparse graphs and are independent of qubit count.

    Args:
        device: QXMT device
        hamiltonian: MolecularHamiltonian
        s: virtuals per occupied for FLO (default min(3, ceil(log2 M)))
        delta_FLO: degree cap for FLO edges (default 3)
        delta_main: degree cap for XY edges per orbital (default 3)
        delta_J: max distance for Jastrow edges (default 3)
        delta_pair: degree cap per orbital for pair-hopping matchings (default 1)
        tau_pair: screening threshold placeholder for pair-hopping (default 0.2)
        D_ex: exchange distance bins; choose from {1} or {1,2} (default [1])
        K_cl: number of clusters; if None, chosen automatically with cap 3
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        s: int | None = None,
        delta_FLO: int = 3,
        delta_main: int = 3,
        delta_J: int = 3,
        delta_pair: int = 1,
        tau_pair: float = 0.2,
        D_ex: List[int] | None = None,
        K_cl: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes from allowed methods
        self.n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if self.n_spin_orb is None:
            self.n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.M = self.n_spin_orb // 2
        self.n_elec = self.hamiltonian.get_active_electrons()
        if self.n_elec is None:
            self.n_elec = self.hamiltonian.get_electrons()
        # Closed-shell estimate
        self.n_occ = max(0, min(self.M, self.n_elec // 2))

        # Hyperparameters (sanitized)
        self.delta_FLO = max(1, int(delta_FLO))
        self.delta_main = max(1, int(delta_main))
        self.delta_J = max(0, int(delta_J))
        self.delta_pair = max(1, int(delta_pair))
        self.tau_pair = float(tau_pair)
        self.D_ex = list(D_ex) if D_ex is not None else [1]
        self.D_ex = [d for d in self.D_ex if d in (1, 2)] or [1]
        # FLO screening width
        self.s = s if (s is not None and s > 0) else max(1, min(3, math.ceil(math.log2(self.M)) if self.M > 1 else 1))
        # Clustering choice (cap 3)
        if K_cl is None:
            if self.M <= 4:
                self.K_cl = 1
            elif self.M <= 8:
                self.K_cl = 2
            else:
                self.K_cl = 3
        else:
            self.K_cl = max(1, min(3, int(K_cl)))

        # Build clusters and sparse operator graphs
        self._build_clusters()
        self._build_graphs()

        # Build parameter layout and total count
        self._build_param_layout()

    # ---------------------------- index helpers ----------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # ---------------------------- clustering ----------------------------
    def _build_clusters(self) -> None:
        # Equal-size partition into K_cl consecutive clusters
        M = self.M
        K = min(self.K_cl, max(1, M))
        sizes = [M // K] * K
        for i in range(M % K):
            sizes[i] += 1
        clusters: List[Tuple[int, int]] = []  # (start, end) inclusive in spatial index
        start = 0
        for sz in sizes:
            if sz <= 0:
                continue
            clusters.append((start, start + sz - 1))
            start += sz
        self.clusters = clusters

        # Per-cluster kappa counts and k-pairs
        self.cluster_kappa_counts: List[int] = []
        self.cluster_k_pairs: List[List[Tuple[int, int]]] = []
        for (s, e) in self.clusters:
            m = max(0, e - s + 1)
            if m < 2:
                self.cluster_kappa_counts.append(0)
                self.cluster_k_pairs.append([])
                continue
            kcnt = max(1, int(math.floor(math.log2(m))))
            pairs: List[Tuple[int, int]] = []
            for j in range(min(kcnt, m // 2)):
                pairs.append((s + j, e - j))
            self.cluster_kappa_counts.append(len(pairs))
            self.cluster_k_pairs.append(pairs)

        # Boundary circulant edges across adjacent clusters (D=1,2)
        boundary_d1: List[Tuple[int, int]] = []
        boundary_d2: List[Tuple[int, int]] = []
        for ci in range(len(self.clusters) - 1):
            s1, e1 = self.clusters[ci]
            s2, e2 = self.clusters[ci + 1]
            # D=1: last of cluster ci to first of cluster ci+1
            boundary_d1.append((e1, s2))
            # D=2: near-boundary neighbors if exist
            if e1 - 1 >= s1:
                boundary_d2.append((e1 - 1, s2))
            if s2 + 1 <= e2:
                boundary_d2.append((e1, s2 + 1))
        self.boundary_circ: Dict[int, List[Tuple[int, int]]] = {1: boundary_d1, 2: boundary_d2}

    # ---------------------------- sparse graphs ----------------------------
    def _build_graphs(self) -> None:
        M = self.M
        # FLO edges: from occupied i to up to s virtual a (degree-capped per i)
        flo_edges: List[Tuple[int, int]] = []
        for i in range(min(self.n_occ, M)):
            deg = 0
            for t in range(M - self.n_occ):
                if deg >= min(self.s, self.delta_FLO):
                    break
                a = self.n_occ + ((i + t) % max(1, (M - self.n_occ)))
                if a >= M:
                    continue
                e = (i, a) if i < a else (a, i)
                if e not in flo_edges:
                    flo_edges.append(e)
                    deg += 1
        self.flo_edges = flo_edges

        # XY screened edges within clusters (d=1,2) plus boundary d=1; degree-capped
        degrees = {p: 0 for p in range(M)}
        xy_edges: List[Tuple[int, int]] = []
        # Intra-cluster
        for (s, e) in self.clusters:
            for d in (1, 2):
                for p in range(s, e - d + 1):
                    q = p + d
                    if degrees[p] < self.delta_main and degrees[q] < self.delta_main:
                        edge = (p, q)
                        xy_edges.append(edge)
                        degrees[p] += 1
                        degrees[q] += 1
        # Boundary d=1 between clusters
        for (p, q) in self.boundary_circ[1]:
            if 0 <= p < M and 0 <= q < M and degrees[p] < self.delta_main and degrees[q] < self.delta_main:
                xy_edges.append((p, q))
                degrees[p] += 1
                degrees[q] += 1
        self.xy_edges = xy_edges

        # Jastrow edges: global open-chain distances up to delta_J
        j_edges: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_J, max(0, M - 1)) + 1):
            for p in range(M - d):
                j_edges.append((p, p + d))
        self.j_edges = j_edges

        # Exchange micro-layer bins by distance with small quota
        K_ex = max(1, math.ceil(0.5 * M))
        ex_bins: Dict[int, List[Tuple[int, int]]] = {}
        if len(self.D_ex) > 0:
            quota = max(1, K_ex // len(self.D_ex))
            for d in self.D_ex:
                edges_d: List[Tuple[int, int]] = []
                # Prefer intra-cluster then boundary
                for (s, e) in self.clusters:
                    for p in range(s, e - d + 1):
                        edges_d.append((p, p + d))
                if d in self.boundary_circ:
                    for (p, q) in self.boundary_circ[d]:
                        edges_d.append((p, q))
                ex_bins[d] = edges_d[:quota]
        self.ex_bins = ex_bins
        self.ex_bins_list = sorted(list(self.ex_bins.keys()))

        # Pair-hopping bins: disjoint matchings for distances 1 and 2 (global)
        ph_bins_all: Dict[int, List[Tuple[int, int]]] = {}
        for d in (1, 2):
            pairs: List[Tuple[int, int]] = []
            p = 0
            while p + d < M:
                pairs.append((p, p + d))
                p += 2 * d
            if pairs:
                ph_bins_all[d] = pairs
        self.ph_bins_all = ph_bins_all
        # Early layer uses only the shortest bin if present
        self.ph_bins_early = {d: ph_bins_all[d] for d in ph_bins_all.keys() if d == 1}

    # ---------------------------- parameter layout ----------------------------
    def _build_param_layout(self) -> None:
        self.param_offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        # FLO
        self.param_offsets["flo"] = (off, len(self.flo_edges))
        off += len(self.flo_edges)
        # XY layer 1
        self.param_offsets["xy1"] = (off, len(self.xy_edges))
        off += len(self.xy_edges)
        # Pair-hopping early: one angle per active bin (usually d=1)
        self.ph_bins_early_list = sorted(list(self.ph_bins_early.keys()))
        self.param_offsets["ph1"] = (off, len(self.ph_bins_early_list))
        off += len(self.ph_bins_early_list)
        # Jastrow per-orbital mu, nu
        self.param_offsets["mu"] = (off, self.M)
        off += self.M
        self.param_offsets["nu"] = (off, self.M)
        off += self.M
        # Exchange micro-layer: one per bin
        self.param_offsets["exbin"] = (off, len(self.ex_bins_list))
        off += len(self.ex_bins_list)
        # XY layer 2
        self.param_offsets["xy2"] = (off, len(self.xy_edges))
        off += len(self.xy_edges)
        # Cluster kappa parameters: sum over clusters
        self.cluster_kappa_counts_nonzero_idx: List[int] = []
        kappa_total = 0
        for idx, cnt in enumerate(self.cluster_kappa_counts):
            if cnt > 0:
                self.cluster_kappa_counts_nonzero_idx.append(idx)
                kappa_total += cnt
        self.param_offsets["kappa"] = (off, kappa_total)
        off += kappa_total
        # Boundary circulant gamma (two shared angles)
        self.param_offsets["gamma"] = (off, 2)
        off += 2
        # NN booster lambda
        self.param_offsets["nn"] = (off, 1)
        off += 1
        # Pair-hopping late: one angle per available bin (d=1 and/or d=2)
        self.ph_bins_all_list = sorted(list(self.ph_bins_all.keys()))
        self.param_offsets["ph2"] = (off, len(self.ph_bins_all_list))
        off += len(self.ph_bins_all_list)

        self.n_params = off

    # ---------------------------- primitive applications ----------------------------
    def _apply_single_exc_pair(self, phi: float, p: int, q: int) -> None:
        # Spin-tied XY between spatial orbitals p and q
        qml.SingleExcitation(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_double_exc_pair(self, phi: float, p: int, q: int) -> None:
        # Singlet pair hopping between spatial orbitals p and q
        qml.DoubleExcitation(phi=phi, wires=[self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)])

    def _apply_jastrow_pair(self, mu_eff: float, nu_eff: float, p: int, q: int) -> None:
        # Diagonal, Sz-preserving: combine density-like and spin-resolved ZZ couplings
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        # density-like terms across spins
        for (i, j) in ((pa, qa), (pb, qb), (pa, qb), (pb, qa)):
            qml.IsingZZ(phi=mu_eff, wires=[i, j])
        # spin-resolved structure
        qml.IsingZZ(phi=nu_eff, wires=[pa, qa])
        qml.IsingZZ(phi=nu_eff, wires=[pb, qb])
        qml.IsingZZ(phi=-nu_eff, wires=[pa, qb])
        qml.IsingZZ(phi=-nu_eff, wires=[pb, qa])

    def _apply_exchange_pair(self, chi: float, p: int, q: int) -> None:
        # SU(2)-invariant micro-layer approximated with same-spin Heisenberg-like couplings
        for (i, j) in ((self._alpha(p), self._alpha(q)), (self._beta(p), self._beta(q))):
            qml.IsingXX(phi=chi, wires=[i, j])
            qml.IsingYY(phi=chi, wires=[i, j])
            qml.IsingZZ(phi=chi, wires=[i, j])

    def _prepare_hf(self) -> None:
        # Closed-shell HF in interleaved spin ordering
        bitstring = [0] * self.n_spin_orb
        for p in range(min(self.n_occ, self.M)):
            bitstring[self._alpha(p)] = 1
            bitstring[self._beta(p)] = 1
        bitstring = qml.numpy.array(bitstring, dtype=int)
        qml.BasisState(state=bitstring, wires=list(range(self.n_spin_orb)))

    # ---------------------------- circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Cluster-kDeloc-lrJ-EXbin-2PH-NN ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape = (n_params,).
        """
        # Prepare reference
        self._prepare_hf()

        # Offsets
        off_flo, n_flo = self.param_offsets["flo"]
        off_xy1, n_xy1 = self.param_offsets["xy1"]
        off_ph1, n_ph1 = self.param_offsets["ph1"]
        off_mu, n_mu = self.param_offsets["mu"]
        off_nu, n_nu = self.param_offsets["nu"]
        off_ex, n_ex = self.param_offsets["exbin"]
        off_xy2, n_xy2 = self.param_offsets["xy2"]
        off_kap, n_kap = self.param_offsets["kappa"]
        off_gam, n_gam = self.param_offsets["gamma"]
        off_nn, _ = self.param_offsets["nn"]
        off_ph2, n_ph2 = self.param_offsets["ph2"]

        # 1) U_FLO
        for idx, (i, a) in enumerate(self.flo_edges):
            phi = params[off_flo + idx]
            self._apply_single_exc_pair(phi=phi, p=i, q=a)

        # 2) U_XY^(1)
        for idx, (p, q) in enumerate(self.xy_edges):
            phi = params[off_xy1 + idx]
            self._apply_single_exc_pair(phi=phi, p=p, q=q)

        # 3) U_pair^(1) (early, shortest bin only)
        for b_idx, d in enumerate(self.ph_bins_early_list):
            eta = params[off_ph1 + b_idx]
            for (p, q) in self.ph_bins_early[d]:
                self._apply_double_exc_pair(phi=eta, p=p, q=q)

        # 4) U_J^lr (per-orbital mu, nu)
        mu = [params[off_mu + i] for i in range(n_mu)]
        nu = [params[off_nu + i] for i in range(n_nu)]
        for (p, q) in self.j_edges:
            mu_eff = mu[p] + mu[q]
            nu_eff = nu[p] + nu[q]
            self._apply_jastrow_pair(mu_eff=mu_eff, nu_eff=nu_eff, p=p, q=q)

        # 5) U_EX^bin
        for b_idx, d in enumerate(self.ex_bins_list):
            chi = params[off_ex + b_idx]
            for (p, q) in self.ex_bins[d]:
                self._apply_exchange_pair(chi=chi, p=p, q=q)

        # 6) U_XY^(2)
        for idx, (p, q) in enumerate(self.xy_edges):
            phi = params[off_xy2 + idx]
            self._apply_single_exc_pair(phi=phi, p=p, q=q)

        # 7) U_k^Cluster: per-cluster k-delocalizer + boundary short circulant
        # Per-cluster kappas are packed in order of clusters that have nonzero counts
        kap_ptr = 0
        for ci, pairs in enumerate(self.cluster_k_pairs):
            cnt = self.cluster_kappa_counts[ci]
            for j in range(cnt):
                if kap_ptr + j >= n_kap:
                    break
                p, q = pairs[j]
                kappa = params[off_kap + kap_ptr + j]
                self._apply_single_exc_pair(phi=kappa, p=p, q=q)
            kap_ptr += cnt
        # Boundary short circulant (two shared angles)
        gamma1 = params[off_gam + 0] if n_gam >= 1 else 0.0
        gamma2 = params[off_gam + 1] if n_gam >= 2 else 0.0
        for (p, q) in self.boundary_circ[1]:
            self._apply_single_exc_pair(phi=gamma1, p=p, q=q)
        for (p, q) in self.boundary_circ[2]:
            self._apply_single_exc_pair(phi=gamma2, p=p, q=q)

        # 8) U_XY^NN booster
        lam = params[off_nn]
        for p in range(self.M - 1):
            self._apply_single_exc_pair(phi=lam, p=p, q=p + 1)

        # 9) U_pair^(2) (late, all bins available)
        for b_idx, d in enumerate(self.ph_bins_all_list):
            eta2 = params[off_ph2 + b_idx]
            for (p, q) in self.ph_bins_all[d]:
                self._apply_double_exc_pair(phi=eta2, p=p, q=q)
