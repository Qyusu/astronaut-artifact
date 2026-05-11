from typing import cast, Dict, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress specific NumPy deprecation warnings seen during optimization
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__.*return_scalar.*",
)


class CKD2XYEXbin2PH_kCluster_XYxc_NN_tailPDJ_T7A(BaseVQEAnsatz):
    """CKD-2XY-EXbin-2PH + kCluster + XYxc + NN + tail Pair-Density Jastrow (T7-A)

    A number-conserving, Sz-preserving chemistry-oriented ansatz built from
    screened XY/FLO-style mixers, pair-hopping micro-layers, sparse Jastrow,
    compact cluster delocalization, inter-cluster XY connector, NN booster,
    and a tail pair-density Jastrow.

    Defaults are size-adaptive and independent of qubit number.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "BK",  # mapping hint (not used explicitly; kept for compatibility)
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_J: int = 3,
        delta_pair: int = 1,
        delta_pairJ: int = 2,
        s_flo: Optional[int] = None,
        ex_bins: int = 1,  # 1 or 2
        nn_booster: bool = True,
        use_xc: bool = True,
        early_max_distance: int = 1,  # earliest pair-hopping bins (distance <= this)
        tail_start: int = 2,  # tail Jastrow starts from this spatial distance
        max_tail_bins: int = 3,  # cap number of tail bins
        k_clusters: Optional[int] = None,  # if None: auto <= 3
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = self.hamiltonian.get_molecular_orbitals()
        self.spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        self.electrons: int = self.hamiltonian.get_electrons()

        # Ensure spatial-orbital count matches the active-space qubit count
        # This avoids creating wires not present on the device (e.g., when using an active space).
        self.M = min(self.M, self.n_qubits // 2)

        # Hyperparameters
        self.mapping = mapping
        self.delta_flo = max(1, int(delta_flo))
        self.delta_main = max(1, int(delta_main))
        self.delta_J = max(1, int(delta_J))
        self.delta_pair = max(1, int(delta_pair))
        self.delta_pairJ = max(1, int(delta_pairJ))
        self.ex_bins = 1 if ex_bins is None else int(max(1, min(2, ex_bins)))
        self.nn_booster = bool(nn_booster)
        self.use_xc = bool(use_xc)
        self.early_max_distance = max(1, int(early_max_distance))
        self.tail_start = max(1, int(tail_start))
        self.max_tail_bins = max(1, int(max_tail_bins))

        if s_flo is None:
            # heuristic default: s = min(3, ceil(log2 M))
            self.s_flo = int(min(3, max(1, int(np.ceil(np.log2(max(2, self.M)))))))
        else:
            self.s_flo = max(1, int(s_flo))

        # Choose number of clusters (<= 3)
        if k_clusters is None:
            if self.M <= 4:
                self.k_clusters = 1
            elif self.M <= 8:
                self.k_clusters = 2
            else:
                self.k_clusters = 3
        else:
            self.k_clusters = int(max(1, min(3, k_clusters)))

        # Derived
        self.n_params: int = 0
        self._build_topology_and_param_count()

    # ---------------------- helpers: topology and geometry ----------------------
    def _a(self, p: int) -> int:
        # alpha wire for spatial orbital p
        return 2 * p

    def _b(self, p: int) -> int:
        # beta wire for spatial orbital p
        return 2 * p + 1

    def _hf_bitstring(self) -> np.ndarray:
        # Prepare closed/open-shell HF population under (1a,1b,2a,2b,...) ordering
        n_a = int(np.ceil(self.electrons / 2))
        n_b = int(np.floor(self.electrons / 2))
        occ_alpha_spatial = list(range(min(self.M, n_a)))
        occ_beta_spatial = list(range(min(self.M, n_b)))
        bits = np.zeros(self.n_qubits, dtype=int)
        for p in occ_alpha_spatial:
            if self._a(p) < self.n_qubits:
                bits[self._a(p)] = 1
        for p in occ_beta_spatial:
            if self._b(p) < self.n_qubits:
                bits[self._b(p)] = 1
        return bits

    def _all_pairs_by_distance(self) -> List[Tuple[int, int, int]]:
        pairs: List[Tuple[int, int, int]] = []
        for p in range(self.M):
            for q in range(p + 1, self.M):
                pairs.append((p, q, q - p))
        pairs.sort(key=lambda x: (x[2], x[0], x[1]))
        return pairs

    def _degree_capped_select(
        self,
        pairs_sorted: List[Tuple[int, int, int]],
        max_degree: int,
        allow_pairs: Optional[set] = None,
    ) -> List[Tuple[int, int]]:
        deg = {p: 0 for p in range(self.M)}
        out: List[Tuple[int, int]] = []
        for p, q, _ in pairs_sorted:
            if allow_pairs is not None and (p, q) not in allow_pairs:
                continue
            if deg[p] < max_degree and deg[q] < max_degree:
                out.append((p, q))
                deg[p] += 1
                deg[q] += 1
        return out

    def _bin_pairs(self, pairs: List[Tuple[int, int]]) -> Dict[int, List[Tuple[int, int]]]:
        bins: Dict[int, List[Tuple[int, int]]] = {}
        for p, q in pairs:
            d = abs(q - p)
            bins.setdefault(d, []).append((p, q))
        return bins

    def _clusters_contiguous(self) -> List[List[int]]:
        K = min(self.k_clusters, self.M) if self.M > 0 else 1
        sizes = []
        base = self.M // K
        rem = self.M % K
        for c in range(K):
            sizes.append(base + (1 if c < rem else 0))
        clusters: List[List[int]] = []
        s = 0
        for sz in sizes:
            clusters.append(list(range(s, s + sz)))
            s += sz
        return clusters

    def _flo_pairs(self, occ: List[int], vir: List[int]) -> List[Tuple[int, int]]:
        # Select per occupied orbital up to s_flo nearest virtuals; degree-capped globally by delta_flo
        pairs_sorted = []
        for i in occ:
            for a in vir:
                pairs_sorted.append((i, a, abs(a - i)))
        pairs_sorted.sort(key=lambda x: (x[2], x[0], x[1]))
        # For per-occupied cap s_flo
        count_per_occ: Dict[int, int] = {i: 0 for i in occ}
        selected: List[Tuple[int, int]] = []
        deg = {p: 0 for p in range(self.M)}
        for i, a, _ in pairs_sorted:
            if count_per_occ[i] >= self.s_flo:
                continue
            if deg[i] < self.delta_flo and deg[a] < self.delta_flo:
                selected.append((i, a))
                count_per_occ[i] += 1
                deg[i] += 1
                deg[a] += 1
        return selected

    def _build_topology_and_param_count(self) -> None:
        # HF occupancy in spatial orbitals
        n_a = int(np.ceil(self.electrons / 2))
        n_b = int(np.floor(self.electrons / 2))
        occ_max = max(n_a, n_b)
        occ = list(range(min(self.M, occ_max)))
        vir = list(range(min(self.M, occ_max), self.M))

        all_pairs = self._all_pairs_by_distance()

        # O*: main XY screened graph (degree-capped)
        ostar_pairs = self._degree_capped_select(all_pairs, self.delta_main)
        self._ostar_pairs: List[Tuple[int, int]] = ostar_pairs
        self._ostar_bins: Dict[int, List[Tuple[int, int]]] = self._bin_pairs(ostar_pairs)

        # FLO: occ-vir screened
        flo_pairs = self._flo_pairs(occ, vir)
        self._flo_pairs_spatial: List[Tuple[int, int]] = flo_pairs

        # J*: Jastrow sparse pairs (degree-capped)
        jastrow_pairs = self._degree_capped_select(all_pairs, self.delta_J)
        self._j_pairs: List[Tuple[int, int]] = jastrow_pairs
        self._j_bins: Dict[int, List[Tuple[int, int]]] = self._bin_pairs(jastrow_pairs)

        # P*: pair-hopping screened (degree-capped by delta_pair)
        pstar_pairs = self._degree_capped_select(all_pairs, self.delta_pair)
        self._pstar_pairs: List[Tuple[int, int]] = pstar_pairs
        self._pstar_bins: Dict[int, List[Tuple[int, int]]] = self._bin_pairs(pstar_pairs)

        # Early PH bins: shortest distances only (<= early_max_distance)
        self._ph1_bins: List[int] = [
            d for d in sorted(self._pstar_bins.keys()) if d <= self.early_max_distance
        ]

        # Late PH bins: all present distances
        self._ph2_bins: List[int] = sorted(self._pstar_bins.keys())

        # Exchange micro-layer edges: pick top K_ex by shortest distance from O*
        K_ex = int(np.ceil(0.5 * max(1, self.M)))
        ex_candidates: List[Tuple[int, int, int]] = [(p, q, abs(q - p)) for p, q in ostar_pairs]
        ex_candidates.sort(key=lambda x: (x[2], x[0], x[1]))
        ex_candidates = ex_candidates[:K_ex]
        self._ex_pairs: List[Tuple[int, int]] = [(p, q) for p, q, _ in ex_candidates]
        self._ex_bins_present: List[int] = sorted({d for _, _, d in ex_candidates})
        self._ex_bins_used: List[int] = self._ex_bins_present[: self.ex_bins]
        self._ex_bin_map: Dict[int, List[Tuple[int, int]]] = {}
        for p, q in self._ex_pairs:
            d = abs(q - p)
            if d in self._ex_bins_used:
                self._ex_bin_map.setdefault(d, []).append((p, q))

        # Clusters
        self._clusters: List[List[int]] = self._clusters_contiguous()
        # Per-cluster kappa counts (limit to 2 per cluster by default)
        self._kappa_sizes: List[int] = [min(2, max(0, (len(c) // 2))) for c in self._clusters]

        # Boundary circulant uses two angles always (gamma1, gamma2)
        self._use_boundary = True

        # Inter-cluster XY connector ring: up to 2 per cluster
        connectors: List[Tuple[int, int]] = []
        if len(self._clusters) > 1 and self.use_xc:
            C = len(self._clusters)
            for ci in range(C):
                c = self._clusters[ci]
                c_next = self._clusters[(ci + 1) % C]
                if len(c) == 0 or len(c_next) == 0:
                    continue
                # primary connector
                connectors.append((c[-1], c_next[0]))
                # secondary connector if available
                if len(c) > 1 and len(c_next) > 1:
                    connectors.append((c[-2], c_next[1]))
        # deduplicate
        conn_set = set()
        unique_connectors: List[Tuple[int, int]] = []
        for p, q in connectors:
            key = (min(p, q), max(p, q))
            if key not in conn_set:
                conn_set.add(key)
                unique_connectors.append((p, q))
        self._xc_connectors: List[Tuple[int, int]] = unique_connectors

        # Tail pair-density Jastrow bins (distance-binned, start from tail_start)
        pd_pairs = self._degree_capped_select(all_pairs, self.delta_pairJ)
        pd_bins_all = self._bin_pairs(pd_pairs)
        tail_bins = [d for d in sorted(pd_bins_all.keys()) if d >= self.tail_start]
        self._pd_tail_bins: List[int] = tail_bins[: self.max_tail_bins]
        self._pd_tail_map: Dict[int, List[Tuple[int, int]]] = {
            d: pd_bins_all[d] for d in self._pd_tail_bins if d in pd_bins_all
        }

        # ---------------- count parameters ----------------
        n = 0
        # 1) FLO
        self._offset_flo = n
        n += len(self._flo_pairs_spatial)
        # 2) XY^(1)
        self._offset_xy1 = n
        n += len(self._ostar_pairs)
        # 3) pair^(1): per-bin
        self._offset_ph1 = n
        n += len(self._ph1_bins)
        # 4) J^lr: per-orbital mu and nu (2M)
        self._offset_mu = n
        n += self.M
        self._offset_nu = n
        n += self.M
        # 5) EX^bin: 1-2 distance-binned angles
        self._offset_ex = n
        n += len(self._ex_bins_used)
        # 6) XY^(2)
        self._offset_xy2 = n
        n += len(self._ostar_pairs)
        # 7) kCluster: sum kappa sizes + boundary (2)
        self._offset_kappa = n
        n += sum(self._kappa_sizes)
        self._offset_gamma = n
        n += 2 if self._use_boundary else 0
        # 8) XY^xc: single parameter if connectors exist
        self._offset_xc = n
        n += 1 if len(self._xc_connectors) > 0 else 0
        # 9) XY^NN: single parameter if M>1 and enabled
        self._offset_nn = n
        n += 1 if (self.nn_booster and self.M > 1) else 0
        # 10) J^pair,tail: per-bin
        self._offset_pdtail = n
        n += len(self._pd_tail_bins)
        # 11) pair^(2): per-bin
        self._offset_ph2 = n
        n += len(self._ph2_bins)

        self.n_params = n

    # ---------------------- helpers: gate application ----------------------
    def _apply_xy_pair(self, p: int, q: int, phi: float) -> None:
        # same-spin XY on spatial pair (p,q)
        qml.IsingXY(phi, wires=[self._a(p), self._a(q)])
        qml.IsingXY(phi, wires=[self._b(p), self._b(q)])

    def _apply_xx_yy_pair(self, p: int, q: int, phi: float) -> None:
        # approximate SU(2) exchange on same spin by XX + YY
        qml.IsingXX(phi, wires=[self._a(p), self._a(q)])
        qml.IsingYY(phi, wires=[self._a(p), self._a(q)])
        qml.IsingXX(phi, wires=[self._b(p), self._b(q)])
        qml.IsingYY(phi, wires=[self._b(p), self._b(q)])

    def _apply_jastrow_lr_pair(self, p: int, q: int, mu_p: float, mu_q: float, nu_p: float, nu_q: float) -> None:
        # Apply ZZ with combined density/spin weights; scales absorbed in training
        w_dens = mu_p + mu_q
        w_spin = nu_p + nu_q
        # same-spin
        qml.IsingZZ((w_dens + w_spin), wires=[self._a(p), self._a(q)])
        qml.IsingZZ((w_dens + w_spin), wires=[self._b(p), self._b(q)])
        # cross-spin
        qml.IsingZZ((w_dens - w_spin), wires=[self._a(p), self._b(q)])
        qml.IsingZZ((w_dens - w_spin), wires=[self._b(p), self._a(q)])

    def _apply_pair_hop_bin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        for p, q in pairs:
            qml.FermionicDoubleExcitation(
                angle,
                [self._a(p), self._b(p)],
                [self._a(q), self._b(q)],
            )

    def _apply_pdtail_bin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        # Use 4-body ZZZZ rotation to emulate pair-density coupling
        for p, q in pairs:
            qml.PauliRot(
                angle,
                "ZZZZ",
                wires=[self._a(p), self._b(p), self._a(q), self._b(q)],
            )

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters with shape (n_params,).
        """
        # 0) Reference HF state
        hf = self._hf_bitstring()
        qml.BasisState(hf, wires=list(range(self.n_qubits)))

        ptr = 0
        # 1) U_FLO
        for (p, q) in self._flo_pairs_spatial:
            theta = params[self._offset_flo + ptr]
            self._apply_xy_pair(p, q, theta)
            ptr += 1
        # 2) U_XY^(1)
        for idx, (p, q) in enumerate(self._ostar_pairs):
            phi = params[self._offset_xy1 + idx]
            self._apply_xy_pair(p, q, phi)
        # 3) U_pair^(1) (early bins)
        for bi, d in enumerate(self._ph1_bins):
            if d in self._pstar_bins:
                eta = params[self._offset_ph1 + bi]
                self._apply_pair_hop_bin(self._pstar_bins[d], eta)
        # 4) U_J^lr (per-orbital mu,nu)
        mu = params[self._offset_mu : self._offset_mu + self.M]
        nu = params[self._offset_nu : self._offset_nu + self.M]
        for (p, q) in self._j_pairs:
            self._apply_jastrow_lr_pair(p, q, float(mu[p]), float(mu[q]), float(nu[p]), float(nu[q]))
        # 5) U_EX^bin
        for bi, d in enumerate(self._ex_bins_used):
            chi = params[self._offset_ex + bi]
            pairs = self._ex_bin_map.get(d, [])
            for (p, q) in pairs:
                self._apply_xx_yy_pair(p, q, chi)
        # 6) U_XY^(2)
        for idx, (p, q) in enumerate(self._ostar_pairs):
            phi2 = params[self._offset_xy2 + idx]
            self._apply_xy_pair(p, q, phi2)
        # 7) U_k^Cluster (delocalizer) + boundary circulant
        k_ptr = 0
        for ci, clus in enumerate(self._clusters):
            Lc = self._kappa_sizes[ci]
            for j in range(1, Lc + 1):
                kappa = params[self._offset_kappa + k_ptr]
                k_ptr += 1
                # distance-j couplings within cluster (no wrap)
                for local_idx in range(len(clus) - j):
                    p = clus[local_idx]
                    q = clus[local_idx + j]
                    self._apply_xy_pair(p, q, kappa)
        if self._use_boundary:
            gamma1 = params[self._offset_gamma + 0]
            gamma2 = params[self._offset_gamma + 1]
            C = len(self._clusters)
            if C >= 1:
                for ci in range(C):
                    c = self._clusters[ci]
                    c_next = self._clusters[(ci + 1) % C]
                    if len(c) > 0 and len(c_next) > 0:
                        # D=1 link
                        self._apply_xy_pair(c[-1], c_next[0], gamma1)
                        # D=2 links if available
                        if len(c) > 1 and len(c_next) > 1:
                            self._apply_xy_pair(c[-2], c_next[1], gamma2)
        # 8) U_XY^xc (connectors)
        if len(self._xc_connectors) > 0:
            lam_xc = params[self._offset_xc]
            for (p, q) in self._xc_connectors:
                self._apply_xy_pair(p, q, lam_xc)
        # 9) U_XY^NN booster
        if self.nn_booster and self.M > 1:
            lam_nn = params[self._offset_nn]
            for p in range(self.M - 1):
                self._apply_xy_pair(p, p + 1, lam_nn)
        # 10) U_J^pair,tail (distance-binned 4-body ZZZZ)
        for bi, d in enumerate(self._pd_tail_bins):
            xi = params[self._offset_pdtail + bi]
            pairs = self._pd_tail_map.get(d, [])
            self._apply_pdtail_bin(pairs, xi)
        # 11) U_pair^(2) (late bins)
        for bi, d in enumerate(self._ph2_bins):
            if d in self._pstar_bins:
                eta2 = params[self._offset_ph2 + bi]
                self._apply_pair_hop_bin(self._pstar_bins[d], eta2)
