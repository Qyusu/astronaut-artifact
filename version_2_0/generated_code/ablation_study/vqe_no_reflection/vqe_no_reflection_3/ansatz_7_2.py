from typing import cast, Dict, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CKD2XY_r2J_2PH_kCluster_XYxc2bin_NN_tailPDJ_T7B(BaseVQEAnsatz):
    """CKD-2XY-r2J-2PH + kCluster + XYxc(2-bin) + NN + tail Pair-Density Jastrow (T7-B)

    Number-conserving, Sz-preserving ansatz with screened FLO/XY, rank-2 Jastrow,
    exchange micro-layer, clustered delocalizer with boundary circulant,
    two-bin inter-cluster XY connectors, NN booster, tail-only pair-density Jastrow,
    and split pair-hopping.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "BK",  # mapping hint (BK default)
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_J: int = 3,
        delta_pair: int = 1,
        delta_pairJ: int = 2,
        s_flo: Optional[int] = None,
        ex_bins: int = 2,  # 1 or 2 bins for exchange
        nn_booster: bool = True,
        use_xc: bool = True,
        xc_length_threshold: int = 1,  # threshold to split connectors into short/long bins
        max_tail_bins: int = 3,
        k_clusters: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = self.hamiltonian.get_molecular_orbitals()
        self.spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        self.electrons: int = self.hamiltonian.get_electrons()

        # Infer device wire count (robustly)
        dev_wires = None
        for obj in [self.device, getattr(self.device, "device", None)]:
            if obj is None:
                continue
            if hasattr(obj, "num_wires") and getattr(obj, "num_wires") is not None:
                try:
                    dev_wires = int(getattr(obj, "num_wires"))
                    break
                except Exception:
                    pass
            if hasattr(obj, "wires") and getattr(obj, "wires") is not None:
                try:
                    dev_wires = int(len(getattr(obj, "wires")))
                    break
                except Exception:
                    pass
        self._dev_num_wires: int = dev_wires if dev_wires is not None else self.n_qubits

        # Active spatial orbitals limited by available wires to avoid out-of-range wire indices
        self._M_active: int = max(0, min(self.M, self.n_qubits // 2, self._dev_num_wires // 2))

        # Hyperparameters
        self.mapping = mapping
        self.delta_flo = max(1, int(delta_flo))
        self.delta_main = max(1, int(delta_main))
        self.delta_J = max(1, int(delta_J))
        self.delta_pair = max(1, int(delta_pair))
        self.delta_pairJ = max(1, int(delta_pairJ))
        self.ex_bins = int(max(1, min(2, ex_bins)))
        self.nn_booster = bool(nn_booster)
        self.use_xc = bool(use_xc)
        self.xc_length_threshold = max(1, int(xc_length_threshold))
        self.max_tail_bins = max(1, int(max_tail_bins))

        if s_flo is None:
            self.s_flo = int(min(3, max(1, int(np.ceil(np.log2(max(2, self.M)))))))
        else:
            self.s_flo = max(1, int(s_flo))

        if k_clusters is None:
            if self._M_active <= 4:
                self.k_clusters = 1
            elif self._M_active <= 8:
                self.k_clusters = 2
            else:
                self.k_clusters = 3
        else:
            self.k_clusters = int(max(1, min(3, k_clusters)))

        # Derived constructions and parameter count
        self.n_params: int = 0
        self._build_topology_and_param_count()

    # ---------------------- helpers: indexing and HF ----------------------
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _hf_bitstring(self) -> np.ndarray:
        n_a = int(np.ceil(self.electrons / 2))
        n_b = int(np.floor(self.electrons / 2))
        # Use device wire count to avoid wires not present on the device
        n_wires = self._dev_num_wires
        bits = np.zeros(n_wires, dtype=int)
        max_spatial = min(self._M_active, n_wires // 2)
        for p in range(min(max_spatial, n_a)):
            if self._a(p) < n_wires:
                bits[self._a(p)] = 1
        for p in range(min(max_spatial, n_b)):
            if self._b(p) < n_wires:
                bits[self._b(p)] = 1
        return bits

    # ---------------------- helpers: graph building ----------------------
    def _all_pairs_by_distance(self) -> List[Tuple[int, int, int]]:
        out: List[Tuple[int, int, int]] = []
        for p in range(self._M_active):
            for q in range(p + 1, self._M_active):
                out.append((p, q, q - p))
        out.sort(key=lambda x: (x[2], x[0], x[1]))
        return out

    def _degree_capped_select(
        self,
        pairs_sorted: List[Tuple[int, int, int]],
        max_degree: int,
        allow_pairs: Optional[set] = None,
    ) -> List[Tuple[int, int]]:
        deg = {p: 0 for p in range(self._M_active)}
        picked: List[Tuple[int, int]] = []
        for p, q, _ in pairs_sorted:
            if allow_pairs is not None and (p, q) not in allow_pairs:
                continue
            if deg.get(p, 0) < max_degree and deg.get(q, 0) < max_degree:
                picked.append((p, q))
                deg[p] = deg.get(p, 0) + 1
                deg[q] = deg.get(q, 0) + 1
        return picked

    def _bin_pairs(self, pairs: List[Tuple[int, int]]) -> Dict[int, List[Tuple[int, int]]]:
        bins: Dict[int, List[Tuple[int, int]]] = {}
        for p, q in pairs:
            d = abs(q - p)
            bins.setdefault(d, []).append((p, q))
        return bins

    def _clusters_contiguous(self) -> List[List[int]]:
        K = min(self.k_clusters, self._M_active) if self._M_active > 0 else 1
        sizes = []
        base = self._M_active // K if K > 0 else 0
        rem = self._M_active % K if K > 0 else 0
        for c in range(K):
            sizes.append(base + (1 if c < rem else 0))
        clusters: List[List[int]] = []
        s = 0
        for sz in sizes:
            clusters.append(list(range(s, s + sz)))
            s += sz
        return clusters

    def _flo_pairs(self, occ: List[int], vir: List[int]) -> List[Tuple[int, int]]:
        pairs = [(i, a, abs(a - i)) for i in occ for a in vir]
        pairs.sort(key=lambda x: (x[2], x[0], x[1]))
        count_per_occ = {i: 0 for i in occ}
        deg = {p: 0 for p in range(self._M_active)}
        selected: List[Tuple[int, int]] = []
        for i, a, _ in pairs:
            if count_per_occ[i] >= self.s_flo:
                continue
            if deg.get(i, 0) < self.delta_flo and deg.get(a, 0) < self.delta_flo:
                selected.append((i, a))
                count_per_occ[i] += 1
                deg[i] = deg.get(i, 0) + 1
                deg[a] = deg.get(a, 0) + 1
        return selected

    def _build_topology_and_param_count(self) -> None:
        # Occupied/virtual sets from electron count (closed/open shell robust)
        n_a = int(np.ceil(self.electrons / 2))
        n_b = int(np.floor(self.electrons / 2))
        n_occ = max(n_a, n_b)
        occ = list(range(min(self._M_active, n_occ)))
        vir = list(range(min(self._M_active, n_occ), self._M_active))

        all_pairs = self._all_pairs_by_distance()

        # Main O* graph (degree-capped)
        self._ostar_pairs: List[Tuple[int, int]] = self._degree_capped_select(
            all_pairs, self.delta_main
        )
        self._ostar_bins: Dict[int, List[Tuple[int, int]]] = self._bin_pairs(self._ostar_pairs)

        # FLO graph (occ-vir)
        self._flo_pairs_spatial: List[Tuple[int, int]] = self._flo_pairs(occ, vir)

        # Sparse J* graph (degree-capped)
        self._j_pairs: List[Tuple[int, int]] = self._degree_capped_select(all_pairs, self.delta_J)
        self._j_bins: Dict[int, List[Tuple[int, int]]] = self._bin_pairs(self._j_pairs)

        # Pair-hopping screened P* (degree cap)
        self._pstar_pairs: List[Tuple[int, int]] = self._degree_capped_select(
            all_pairs, self.delta_pair
        )
        self._pstar_bins: Dict[int, List[Tuple[int, int]]] = self._bin_pairs(self._pstar_pairs)
        # Early PH uses only the shortest distance bin present
        if len(self._pstar_bins) > 0:
            d_min = min(self._pstar_bins.keys())
            self._ph1_bins: List[int] = [d_min]
        else:
            self._ph1_bins = []
        self._ph2_bins: List[int] = sorted(self._pstar_bins.keys())

        # Exchange micro-layer: pick top K_ex closest O* edges, bin by distance, use up to ex_bins
        K_ex = int(np.ceil(0.5 * max(1, self._M_active)))
        ex_cand: List[Tuple[int, int, int]] = [(p, q, abs(q - p)) for p, q in self._ostar_pairs]
        ex_cand.sort(key=lambda x: (x[2], x[0], x[1]))
        ex_cand = ex_cand[:K_ex]
        self._ex_pairs: List[Tuple[int, int]] = [(p, q) for p, q, _ in ex_cand]
        ex_bins_present = sorted({d for _, _, d in ex_cand})
        self._ex_bins_used: List[int] = ex_bins_present[: self.ex_bins]
        self._ex_bin_map: Dict[int, List[Tuple[int, int]]] = {}
        for p, q in self._ex_pairs:
            d = abs(q - p)
            if d in self._ex_bins_used:
                self._ex_bin_map.setdefault(d, []).append((p, q))

        # Clusters (contiguous partition) and kappa sizes
        self._clusters: List[List[int]] = self._clusters_contiguous()
        self._kappa_sizes: List[int] = [min(2, max(0, (len(c) // 2))) for c in self._clusters]
        self._use_boundary = True  # two gamma angles

        # Inter-cluster XY connectors (<=2 per cluster), binned into short/long by length threshold
        connectors: List[Tuple[int, int]] = []
        if len(self._clusters) > 1 and self.use_xc:
            C = len(self._clusters)
            for ci in range(C):
                c = self._clusters[ci]
                c_next = self._clusters[(ci + 1) % C]
                if len(c) == 0 or len(c_next) == 0:
                    continue
                connectors.append((c[-1], c_next[0]))
                if len(c) > 1 and len(c_next) > 1:
                    connectors.append((c[-2], c_next[1]))
        # deduplicate
        seen = set()
        unique_conn: List[Tuple[int, int]] = []
        for p, q in connectors:
            key = (min(p, q), max(p, q))
            if key not in seen:
                seen.add(key)
                unique_conn.append((p, q))
        self._xc_short: List[Tuple[int, int]] = []
        self._xc_long: List[Tuple[int, int]] = []
        for p, q in unique_conn:
            d = abs(q - p)
            if d <= self.xc_length_threshold:
                self._xc_short.append((p, q))
            else:
                self._xc_long.append((p, q))

        # Tail pair-density Jastrow: distance-binned, tail-only
        pd_pairs = self._degree_capped_select(self._all_pairs_by_distance(), self.delta_pairJ)
        pd_bins = self._bin_pairs(pd_pairs)
        tail_bins = [d for d in sorted(pd_bins.keys()) if d >= max(1, self.xc_length_threshold + 1)]
        self._pd_tail_bins: List[int] = tail_bins[: self.max_tail_bins]
        self._pd_tail_map: Dict[int, List[Tuple[int, int]]] = {
            d: pd_bins[d] for d in self._pd_tail_bins if d in pd_bins
        }

        # -------------------- parameter offsets and count --------------------
        n = 0
        # 1) FLO (per occ-vir pair)
        self._offset_flo = n
        n += len(self._flo_pairs_spatial)
        # 2) XY^(1) per O* pair
        self._offset_xy1 = n
        n += len(self._ostar_pairs)
        # 3) pair^(1): per early bin (0 or 1 bin)
        self._offset_ph1 = n
        n += len(self._ph1_bins)
        # 4) J^r2: mu[M], nu[M], u[M], v[M], alpha, beta
        self._offset_mu = n
        n += self._M_active
        self._offset_nu = n
        n += self._M_active
        self._offset_u = n
        n += self._M_active
        self._offset_v = n
        n += self._M_active
        self._offset_alpha = n
        n += 1
        self._offset_beta = n
        n += 1
        # 5) EX^bin: per used distance bin
        self._offset_ex = n
        n += len(self._ex_bins_used)
        # 6) XY^(2)
        self._offset_xy2 = n
        n += len(self._ostar_pairs)
        # 7) kCluster: sum kappa + gamma1,gamma2
        self._offset_kappa = n
        n += sum(self._kappa_sizes)
        self._offset_gamma = n
        n += 2 if self._use_boundary else 0
        # 8) XY^xc two-bin: short if present + long if present
        self._offset_xc_short = n
        n += 1 if len(self._xc_short) > 0 else 0
        self._offset_xc_long = n
        n += 1 if len(self._xc_long) > 0 else 0
        # 9) XY^NN
        self._offset_nn = n
        n += 1 if (self.nn_booster and self._M_active > 1) else 0
        # 10) J^pair,tail per bin
        self._offset_pdtail = n
        n += len(self._pd_tail_bins)
        # 11) pair^(2) per late bin
        self._offset_ph2 = n
        n += len(self._ph2_bins)

        self.n_params = n

    # ---------------------- helpers: gate application ----------------------
    def _apply_xy_pair(self, p: int, q: int, phi: float) -> None:
        qml.IsingXY(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingXY(phi=phi, wires=[self._b(p), self._b(q)])

    def _apply_xx_yy_pair(self, p: int, q: int, phi: float) -> None:
        qml.IsingXX(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingYY(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingXX(phi=phi, wires=[self._b(p), self._b(q)])
        qml.IsingYY(phi=phi, wires=[self._b(p), self._b(q)])

    def _apply_jastrow_r2_pair(
        self,
        p: int,
        q: int,
        mu_p: float,
        mu_q: float,
        nu_p: float,
        nu_q: float,
        u_p: float,
        u_q: float,
        v_p: float,
        v_q: float,
        alpha: float,
        beta: float,
    ) -> None:
        zeta = (mu_p + mu_q) + alpha * (u_p * u_q)
        xi = (nu_p + nu_q) + beta * (v_p * v_q)
        # same-spin ZZ with (zeta + xi)
        qml.IsingZZ(phi=(zeta + xi), wires=[self._a(p), self._a(q)])
        qml.IsingZZ(phi=(zeta + xi), wires=[self._b(p), self._b(q)])
        # cross-spin ZZ with (zeta - xi)
        qml.IsingZZ(phi=(zeta - xi), wires=[self._a(p), self._b(q)])
        qml.IsingZZ(phi=(zeta - xi), wires=[self._b(p), self._a(q)])

    def _apply_pair_hop_bin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        for p, q in pairs:
            # In PennyLane 0.39.0, the parameter is positional-only
            qml.FermionicDoubleExcitation(
                angle,
                wires=[self._a(p), self._b(p), self._a(q), self._b(q)],
            )

    def _apply_pdtail_bin(self, pairs: List[Tuple[int, int]], angle: float) -> None:
        for p, q in pairs:
            qml.PauliRot(theta=angle, pauli_word="ZZZZ", wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Prepare |HF>
        hf = self._hf_bitstring()
        qml.BasisState(state=hf, wires=list(range(len(hf))))

        # 1) U_FLO
        for idx, (p, q) in enumerate(self._flo_pairs_spatial):
            theta = params[self._offset_flo + idx]
            self._apply_xy_pair(p, q, float(theta))

        # 2) U_XY^(1)
        for idx, (p, q) in enumerate(self._ostar_pairs):
            phi = params[self._offset_xy1 + idx]
            self._apply_xy_pair(p, q, float(phi))

        # 3) U_pair^(1) early bins (shortest only)
        for bi, d in enumerate(self._ph1_bins):
            if d in self._pstar_bins:
                eta = params[self._offset_ph1 + bi]
                self._apply_pair_hop_bin(self._pstar_bins[d], float(eta))

        # 4) U_J^{r2}
        mu = params[self._offset_mu : self._offset_mu + self._M_active]
        nu = params[self._offset_nu : self._offset_nu + self._M_active]
        u = params[self._offset_u : self._offset_u + self._M_active]
        v = params[self._offset_v : self._offset_v + self._M_active]
        alpha = float(params[self._offset_alpha])
        beta = float(params[self._offset_beta])
        for (p, q) in self._j_pairs:
            self._apply_jastrow_r2_pair(
                p,
                q,
                float(mu[p]),
                float(mu[q]),
                float(nu[p]),
                float(nu[q]),
                float(u[p]),
                float(u[q]),
                float(v[p]),
                float(v[q]),
                alpha,
                beta,
            )

        # 5) U_EX^bin
        for bi, d in enumerate(self._ex_bins_used):
            chi = params[self._offset_ex + bi]
            for (p, q) in self._ex_bin_map.get(d, []):
                self._apply_xx_yy_pair(p, q, float(chi))

        # 6) U_XY^(2)
        for idx, (p, q) in enumerate(self._ostar_pairs):
            phi2 = params[self._offset_xy2 + idx]
            self._apply_xy_pair(p, q, float(phi2))

        # 7) U_k^Cluster: intra-cluster delocalizer + boundary circulant (gamma1,gamma2)
        k_ptr = 0
        for ci, clus in enumerate(self._clusters):
            Lc = self._kappa_sizes[ci]
            for j in range(1, Lc + 1):
                kappa = float(params[self._offset_kappa + k_ptr])
                k_ptr += 1
                for li in range(len(clus) - j):
                    p = clus[li]
                    q = clus[li + j]
                    self._apply_xy_pair(p, q, kappa)
        if self._use_boundary:
            gamma1 = float(params[self._offset_gamma + 0])
            gamma2 = float(params[self._offset_gamma + 1])
            C = len(self._clusters)
            if C >= 1:
                for ci in range(C):
                    c = self._clusters[ci]
                    c_next = self._clusters[(ci + 1) % C]
                    if len(c) > 0 and len(c_next) > 0:
                        self._apply_xy_pair(c[-1], c_next[0], gamma1)
                        if len(c) > 1 and len(c_next) > 1:
                            self._apply_xy_pair(c[-2], c_next[1], gamma2)

        # 8) U_XY^xc (two-bin)
        if len(self._xc_short) > 0:
            lam_short = float(params[self._offset_xc_short])
            for (p, q) in self._xc_short:
                self._apply_xy_pair(p, q, lam_short)
        if len(self._xc_long) > 0:
            lam_long = float(params[self._offset_xc_long])
            for (p, q) in self._xc_long:
                self._apply_xy_pair(p, q, lam_long)

        # 9) U_XY^NN
        if self.nn_booster and self._M_active > 1:
            lam_nn = float(params[self._offset_nn])
            for p in range(self._M_active - 1):
                self._apply_xy_pair(p, p + 1, lam_nn)

        # 10) U_J^pair,tail (ZZZZ per bin)
        for bi, d in enumerate(self._pd_tail_bins):
            xi = float(params[self._offset_pdtail + bi])
            self._apply_pdtail_bin(self._pd_tail_map.get(d, []), xi)

        # 11) U_pair^(2) (late bins)
        for bi, d in enumerate(self._ph2_bins):
            if d in self._pstar_bins:
                eta2 = float(params[self._offset_ph2 + bi])
                self._apply_pair_hop_bin(self._pstar_bins[d], eta2)
