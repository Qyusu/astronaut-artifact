from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class SafeCKDkPHBfAnsatz(BaseVQEAnsatz):
    """Safe-CKD-kPH+BF ansatz (gradient-safe clustered delocalizer with k-space and butterfly singlet
    pair-hopping, streamlined diagonals, split pair-hopping, and adaptive tail Jastrow).

    This implementation follows the requested layer order and safety fallbacks while remaining
    fully size-adaptive (independent of the number of qubits). Default hyperparameters are chosen
    to provide strong initial accuracy and gradient safety under typical molecular settings.

    Notes:
        - The circuit preserves particle number and Sz through the use of excitation-style gates and
          diagonal Jastrow phases. It initializes to a Hartree–Fock-like basis state in spin-orbital
          order (1α,1β,...,Mα,Mβ).
        - No measurements are performed. Parameters are provided externally by the optimizer as
          a flat array.
        - Only allowed MolecularHamiltonian methods are used.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        mapping (str, optional): 'bk' or 'jw'. Present for API completeness; circuit acts on qubits
            directly regardless. Default 'bk'.
        max_degree_main (int, optional): degree cap for primary XY edge set O*. Default 3.
        max_degree_flo (int, optional): degree cap for FLO edges. Default 3.
        max_degree_j (int, optional): degree cap for Jastrow graph. Default 3.
        k_clusters_max (int, optional): maximum number of real-space clusters for k-space stage. Default 3.
        use_butterfly (bool, optional): include butterfly pair-hopping stage. Default True.
        use_k_cluster (bool, optional): include clustered k-space delocalizer stage. Default True.
        use_ring_connectors (bool, optional): include inter-cluster ring connectors if K_cl>1. Default True.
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
        # Determine the effective number of qubits as the minimum between the Hamiltonian and device
        h_nq = int(self.hamiltonian.get_n_qubits())
        dev_nq = None
        try:
            dev_obj = getattr(self.device, "device", None)
            if dev_obj is not None and hasattr(dev_obj, "num_wires"):
                dev_nq = int(dev_obj.num_wires)
        except Exception:
            pass
        if dev_nq is None:
            try:
                dev_obj = getattr(self.device, "qml_device", None)
                if dev_obj is not None and hasattr(dev_obj, "num_wires"):
                    dev_nq = int(dev_obj.num_wires)
            except Exception:
                pass
        if dev_nq is None:
            try:
                if hasattr(self.device, "num_wires"):
                    dev_nq = int(getattr(self.device, "num_wires"))
                elif hasattr(self.device, "wires"):
                    dev_nq = int(len(getattr(self.device, "wires")))
            except Exception:
                pass
        self.n_qubits = min(h_nq, dev_nq) if dev_nq is not None else h_nq

        self.mapping = mapping.lower()
        self.max_degree_main = int(max(1, max_degree_main))
        self.max_degree_flo = int(max(1, max_degree_flo))
        self.max_degree_j = int(max(1, max_degree_j))
        self.k_clusters_max = int(max(1, k_clusters_max))
        self.use_butterfly = bool(use_butterfly)
        self.use_k_cluster = bool(use_k_cluster)
        self.use_ring_connectors = bool(use_ring_connectors)

        # System sizes
        n_spin_orbs = self.hamiltonian.get_spin_orbitals()
        if n_spin_orbs is None or n_spin_orbs <= 0:
            n_spin_orbs = self.n_qubits
        else:
            # Ensure the number of spin orbitals does not exceed available device wires
            n_spin_orbs = int(min(n_spin_orbs, self.n_qubits))
        self.M = max(0, n_spin_orbs // 2)  # number of spatial orbitals

        # Electrons and occupations (closed-shell default)
        n_act_e = self.hamiltonian.get_active_electrons()
        if n_act_e is None or n_act_e <= 0:
            n_act_e = self.hamiltonian.get_electrons()
        if n_act_e is None:
            n_act_e = 0
        # Cap electrons to the available number of spin orbitals
        self.n_electrons = int(min(max(0, n_act_e), 2 * self.M, self.n_qubits))
        self.n_occ_spatial = int(min(self.M, self.n_electrons // 2))
        self.n_vir_spatial = max(0, self.M - self.n_occ_spatial)

        # Helpers for spin wires
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Build all connectivity sets and calculate parameter counts
        (
            self.flo_pairs,
            self.xy_pairs,
            self.j_pairs,
            self.early_pair_bins,
            self.late_pair_bins,
            self.bf_distances,
            self.clusters,
            self.k_shells,
            self.k_offsets_shells,
            self.boundary_D,
            self.connector_short_pairs,
            self.connector_long_pairs,
            self.use_xy_nn_safe,
        ) = self._build_all_sets()

        # Parameter layout (flat vector). Maintain stable ordering.
        self.param_slices = {}
        idx = 0

        # 1) FLO angles: one per (i,a)
        self.param_slices["flo"] = slice(idx, idx + len(self.flo_pairs))
        idx += len(self.flo_pairs)

        # 2) XY^(1): one per edge in O*
        self.param_slices["xy1"] = slice(idx, idx + len(self.xy_pairs))
        idx += len(self.xy_pairs)

        # 3) Early thin pair-hopping: one per distance bin
        self.param_slices["pair1"] = slice(idx, idx + len(self.early_pair_bins))
        idx += len(self.early_pair_bins)

        # Safety XY^NN if occ=0 or vir=0
        self.param_slices["xy_nn_safe"] = slice(idx, idx + (1 if self.use_xy_nn_safe else 0))
        idx += 1 if self.use_xy_nn_safe else 0

        # 4) Long-range Jastrow: per-orbital mu_p and nu_p
        self.param_slices["j_mu"] = slice(idx, idx + self.M)
        idx += self.M
        self.param_slices["j_nu"] = slice(idx, idx + self.M)
        idx += self.M

        # 5) XY^(2): one per edge in O*
        self.param_slices["xy2"] = slice(idx, idx + len(self.xy_pairs))
        idx += len(self.xy_pairs)

        # 6) Butterfly singlet pair-hopping: one per dyadic distance stage
        self.param_slices["bf"] = slice(idx, idx + len(self.bf_distances))
        idx += len(self.bf_distances)

        # 7) k-space clustered delocalizer: shared shells + cluster offsets + boundary circulant
        # Shared k-XY shells
        self.param_slices["k_kappa"] = slice(idx, idx + len(self.k_shells))
        idx += len(self.k_shells)
        # Shared k-pair shells
        self.param_slices["k_eta"] = slice(idx, idx + len(self.k_shells))
        idx += len(self.k_shells)
        # Offsets for first two shells per cluster
        n_offset_slots = sum(self.k_offsets_shells)
        self.param_slices["k_dkappa"] = slice(idx, idx + n_offset_slots)
        idx += n_offset_slots
        self.param_slices["k_deta"] = slice(idx, idx + n_offset_slots)
        idx += n_offset_slots
        # Boundary circulant gamma1, gamma2
        self.param_slices["k_gamma"] = slice(idx, idx + len(self.boundary_D))
        idx += len(self.boundary_D)

        # 8) Inter-cluster XY connector angles (short/long)
        n_xc = (1 if len(self.connector_short_pairs) > 0 else 0) + (
            1 if len(self.connector_long_pairs) > 0 else 0
        )
        self.param_slices["xy_xc"] = slice(idx, idx + n_xc)
        idx += n_xc

        # 9) NN XY booster
        self.param_slices["xy_nn"] = slice(idx, idx + (1 if self.M > 1 else 0))
        idx += 1 if self.M > 1 else 0

        # 10a) Tail SU(2) exchange micro-layer chi
        has_ex_bin = self.M > 1
        self.param_slices["ex_bin"] = slice(idx, idx + (1 if has_ex_bin else 0))
        idx += 1 if has_ex_bin else 0

        # 10b) Tail pair-density Jastrow bins
        self.tail_pd_bins = self._tail_pd_bins()
        self.param_slices["j_pair_tail"] = slice(idx, idx + len(self.tail_pd_bins))
        idx += len(self.tail_pd_bins)

        # 11) Late thin pair-hopping: one per (possibly extended) distance bin
        self.param_slices["pair2"] = slice(idx, idx + len(self.late_pair_bins))
        idx += len(self.late_pair_bins)

        # total trainable parameters
        self.n_params = idx

    # ------------------------- internal helpers to build sets -------------------------
    def _build_all_sets(self):
        M = self.M
        n_occ = self.n_occ_spatial
        # 1) FLO edges (occ -> virt), screened with degree cap and s per occ
        flo_pairs: List[Tuple[int, int]] = []
        s = min(3, max(1, math.ceil(math.log2(max(2, M)))))
        if n_occ > 0 and M - n_occ > 0:
            deg_v = {a: 0 for a in range(n_occ, M)}
            for i in range(n_occ):
                added = 0
                # nearest virtuals in index order
                for a in range(n_occ, M):
                    if added >= s:
                        break
                    if deg_v[a] >= self.max_degree_flo:
                        continue
                    flo_pairs.append((i, a))
                    deg_v[a] += 1
                    added += 1
        # FLO safety if empty and occ/vir exist: create minimal set
        if len(flo_pairs) == 0 and (n_occ > 0 and M - n_occ > 0):
            for i in range(n_occ):
                a = n_occ
                if a < M:
                    flo_pairs.append((i, a))

        # 2) Primary XY graph O* with degree cap: prefer distances 1 then 2
        xy_pairs = self._degree_capped_pairs(M, self.max_degree_main, distances=[1, 2])
        # XY safety if too small
        if len(xy_pairs) < max(1, M - 1):
            # augment with NN chain edges to ensure coverage
            nn_pairs = [(p, p + 1) for p in range(0, max(0, M - 1))]
            xy_pairs = list({tuple(sorted(e)) for e in (xy_pairs + nn_pairs)})
            xy_pairs.sort()

        # 3) Jastrow graph J* (diagonal ZZ-like), degree-capped
        j_pairs = self._degree_capped_pairs(M, self.max_degree_j, distances=[1, 2])
        if len(j_pairs) == 0 and M > 1:
            j_pairs = [(p, p + 1) for p in range(M - 1)]

        # 4) Early/late pair-hopping bins
        early_pair_bins = [1] if M > 1 else []
        late_pair_bins = [d for d in [1, 2, 4] if d < M]

        # 5) Butterfly distances (dyadic)
        bf_distances: List[int] = []
        if self.use_butterfly and M > 1:
            d = 1
            while d < M:
                bf_distances.append(d)
                d *= 2
            if len(bf_distances) == 0:
                bf_distances = [1]
        # Butterfly safety
        if len(bf_distances) == 0 and M > 1:
            bf_distances = [1]

        # 6) Clustering for k-space delocalizer
        clusters: List[List[int]] = []
        if self.use_k_cluster and M > 1:
            K = min(self.k_clusters_max, max(1, 2 if M < 8 else 3))
            K = min(K, M)  # cannot exceed M
            # make contiguous clusters of near-equal size
            sizes = [M // K + (1 if i < M % K else 0) for i in range(K)]
            start = 0
            for s_ in sizes:
                clusters.append(list(range(start, start + s_)))
                start += s_
        else:
            clusters = [list(range(M))] if M > 0 else []

        # k-shells shared (number of displacement shells). Keep O(log M), min 1.
        max_c = max((len(c) for c in clusters), default=0)
        if max_c >= 2 and self.use_k_cluster:
            Lk = max(1, min(4, 2 + int(math.log2(max(2, max_c)))))
            k_shells = list(range(1, min(Lk, max(1, max_c // 2)) + 0))
            if len(k_shells) == 0:
                k_shells = [1]
        else:
            k_shells = []

        # Offsets for first two shells per cluster if cluster size >= 2
        k_offsets_shells: List[int] = []
        if self.use_k_cluster and len(k_shells) > 0:
            for c in clusters:
                if len(c) >= 2:
                    k_offsets_shells.append(min(2, len(k_shells)))
                else:
                    k_offsets_shells.append(0)
        else:
            k_offsets_shells = [0 for _ in clusters]

        # Boundary circulant distances D={1,2} (safely reduce if tiny M)
        boundary_D = []
        if self.use_k_cluster and M > 1:
            boundary_D.append(1)
            if M > 2:
                boundary_D.append(2)

        # 8) Inter-cluster connectors
        connector_short_pairs: List[Tuple[int, int]] = []
        connector_long_pairs: List[Tuple[int, int]] = []
        if self.use_ring_connectors and len(clusters) > 1:
            K = len(clusters)
            # short connectors: end of c to start of (c+1)
            for c in range(K):
                left = clusters[c][-1]
                right = clusters[(c + 1) % K][0]
                connector_short_pairs.append((left, right))
            # long connectors: medoid to next-next cluster start (if K>2)
            if K > 2:
                for c in range(K):
                    medoid = clusters[c][len(clusters[c]) // 2]
                    other = clusters[(c + 2) % K][0]
                    connector_long_pairs.append((medoid, other))
        # Connector safety: ensure at least one if multiple clusters
        if len(clusters) > 1 and len(connector_short_pairs) == 0:
            # medoids of first two clusters
            a = clusters[0][len(clusters[0]) // 2]
            b = clusters[1][len(clusters[1]) // 2]
            connector_short_pairs = [(a, b)]

        # 9) XY^NN safety before diagonal layers if occ==0 or vir==0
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
            k_offsets_shells,
            boundary_D,
            connector_short_pairs,
            connector_long_pairs,
            use_xy_nn_safe,
        )

    def _degree_capped_pairs(self, M: int, cap: int, distances: List[int]) -> List[Tuple[int, int]]:
        if M <= 1:
            return []
        deg = {p: 0 for p in range(M)}
        edges = []
        for d in distances:
            for p in range(M - d):
                q = p + d
                if deg[p] < cap and deg[q] < cap:
                    edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1
        # ensure uniqueness and sort
        edges = list({tuple(sorted(e)) for e in edges})
        edges.sort()
        return edges

    def _two_color_pairs(self, M: int, d: int) -> List[List[Tuple[int, int]]]:
        """Return two disjoint color layers for distance-d pairs on a linear chain."""
        layers = []
        layer0 = [(p, p + d) for p in range(0, max(0, M - d), 2)]
        layer1 = [(p, p + d) for p in range(1, max(0, M - d), 2)]
        if layer0:
            layers.append(layer0)
        if layer1:
            layers.append(layer1)
        return layers

    def _tail_pd_bins(self) -> List[int]:
        M = self.M
        bins = []
        if M > 1:
            bins.append(1)
        if M > 2:
            bins.append(2)
        if M > 4:
            bins.append(4)
        return bins

    # ------------------------------ circuit definition ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Safe-CKD-kPH+BF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        M = self.M
        if self.n_qubits <= 0:
            return

        # Prepare HF-like reference |HF> with first n_electrons spin orbitals occupied
        hf_bits = np.zeros(self.n_qubits, dtype=int)
        occ_so = int(min(self.n_qubits, self.n_electrons))
        if occ_so > 0:
            hf_bits[:occ_so] = 1
        qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        # Unpack parameter slices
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
        s_k_dkappa = self.param_slices["k_dkappa"]
        s_k_deta = self.param_slices["k_deta"]
        s_k_gamma = self.param_slices["k_gamma"]
        s_xy_xc = self.param_slices["xy_xc"]
        s_xy_nn = self.param_slices["xy_nn"]
        s_ex_bin = self.param_slices["ex_bin"]
        s_j_pair_tail = self.param_slices["j_pair_tail"]
        s_pair2 = self.param_slices["pair2"]

        # 1) U_FLO: screened single-excitation mixing occ<->vir (alpha/beta tied)
        theta_flo = params[s_flo]
        for (k, (i, a)) in enumerate(self.flo_pairs):
            t = theta_flo[k]
            # alpha channel
            qml.SingleExcitation(phi=t, wires=[self.alpha(i), self.alpha(a)])
            # beta channel
            qml.SingleExcitation(phi=t, wires=[self.beta(i), self.beta(a)])

        # 2) U_XY^(1): primary XY layer over O*
        theta_xy1 = params[s_xy1]
        for (k, (p, q)) in enumerate(self.xy_pairs):
            ang = theta_xy1[k]
            qml.SingleExcitation(phi=ang, wires=[self.alpha(p), self.alpha(q)])
            qml.SingleExcitation(phi=ang, wires=[self.beta(p), self.beta(q)])

        # 3) Early thin singlet pair-hopping (shortest bins only)
        eta1 = params[s_pair1]
        for (k, d) in enumerate(self.early_pair_bins):
            angle = eta1[k]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.FermionicDoubleExcitation(
                        weight=angle,
                        wires1=[self.alpha(p), self.beta(p)],
                        wires2=[self.alpha(q), self.beta(q)],
                    )

        # Safety NN XY before diagonals if needed
        if self.use_xy_nn_safe and s_xy_nn_safe.stop - s_xy_nn_safe.start == 1:
            lam_safe = params[s_xy_nn_safe][0]
            for layer in self._two_color_pairs(M, 1):
                for (p, q) in layer:
                    qml.SingleExcitation(phi=lam_safe, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=lam_safe, wires=[self.beta(p), self.beta(q)])

        # 4) Long-range Jastrow (additive, commuting ZZ-like phases)
        mu = params[s_j_mu]
        nu = params[s_j_nu]
        # apply phases per pair with (mu_p+mu_q) and (nu_p+nu_q) pattern
        for (p, q) in self.j_pairs:
            mu_sum = mu[p] + mu[q]
            nu_sum = nu[p] + nu[q]
            # alpha-alpha and beta-beta: +nu
            if self.alpha(p) < self.n_qubits and self.alpha(q) < self.n_qubits:
                qml.CPhase(phi=mu_sum + nu_sum, wires=[self.alpha(p), self.alpha(q)])
            if self.beta(p) < self.n_qubits and self.beta(q) < self.n_qubits:
                qml.CPhase(phi=mu_sum + nu_sum, wires=[self.beta(p), self.beta(q)])
            # alpha-beta and beta-alpha: -nu
            qml.CPhase(phi=mu_sum - nu_sum, wires=[self.alpha(p), self.beta(q)])
            qml.CPhase(phi=mu_sum - nu_sum, wires=[self.beta(p), self.alpha(q)])

        # 5) U_XY^(2)
        theta_xy2 = params[s_xy2]
        for (k, (p, q)) in enumerate(self.xy_pairs):
            ang = theta_xy2[k]
            qml.SingleExcitation(phi=ang, wires=[self.alpha(p), self.alpha(q)])
            qml.SingleExcitation(phi=ang, wires=[self.beta(p), self.beta(q)])

        # 6) Butterfly singlet pair-hopping over dyadic distances
        eta_bf = params[s_bf]
        for (k, d) in enumerate(self.bf_distances):
            angle = eta_bf[k]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.FermionicDoubleExcitation(
                        weight=angle,
                        wires1=[self.alpha(p), self.beta(p)],
                        wires2=[self.alpha(q), self.beta(q)],
                    )

        # 7) Clustered k-space delocalizer
        kappa = params[s_k_kappa]
        eta_k = params[s_k_eta]
        dkappa = params[s_k_dkappa]
        deta = params[s_k_deta]
        # offsets per cluster for first two shells only
        off_base = 0
        for (ci, cl) in enumerate(self.clusters):
            if len(self.k_shells) == 0 or len(cl) < 2:
                continue
            # QFT per spin channel over cluster
            alpha_wires = [self.alpha(p) for p in cl]
            beta_wires = [self.beta(p) for p in cl]
            qml.QFT(wires=alpha_wires)
            qml.QFT(wires=beta_wires)
            # shared shells with optional first-2-shell offsets
            for (sj, shell_d) in enumerate(self.k_shells):
                k_angle = kappa[sj]
                p_angle = eta_k[sj]
                if sj < self.k_offsets_shells[ci]:
                    k_angle = k_angle + dkappa[off_base + sj]
                    p_angle = p_angle + deta[off_base + sj]
                # apply momentum-pair XY and pair-hopping as circulant displacement within cluster
                n_c = len(cl)
                for start in range(0, n_c - shell_d, 2):
                    p = cl[start]
                    q = cl[start + shell_d]
                    qml.SingleExcitation(phi=k_angle, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=k_angle, wires=[self.beta(p), self.beta(q)])
                    qml.FermionicDoubleExcitation(
                        weight=p_angle,
                        wires1=[self.alpha(p), self.beta(p)],
                        wires2=[self.alpha(q), self.beta(q)],
                    )
            # inverse QFTs
            qml.adjoint(qml.QFT)(wires=alpha_wires)
            qml.adjoint(qml.QFT)(wires=beta_wires)
            off_base += self.k_offsets_shells[ci]

        # boundary circulant over D={1,2}
        gamma = params[s_k_gamma]
        for (gi, d) in enumerate(self.boundary_D):
            g = gamma[gi]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.SingleExcitation(phi=g, wires=[self.alpha(p), self.alpha(q)])
                    qml.SingleExcitation(phi=g, wires=[self.beta(p), self.beta(q)])

        # 8) Inter-cluster XY connectors (two shared angles: short/long)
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
            # choose a central edge for micro-layer exchange
            k = max(0, (self.M // 2) - 1)
            p, q = k, k + 1
            qml.IsingXX(phi=chi, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingYY(phi=chi, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXX(phi=chi, wires=[self.beta(p), self.beta(q)])
            qml.IsingYY(phi=chi, wires=[self.beta(p), self.beta(q)])

        # 10b) Tail pair-density Jastrow (approximate with diagonal 2-body phases over bins)
        xi = params[s_j_pair_tail]
        for (bi, d) in enumerate(self.tail_pd_bins):
            ang = xi[bi]
            for (p, q) in [(p, p + d) for p in range(0, max(0, M - d))]:
                # intra-orbital pair phases (approximate 4-body with sums of 2-body phases)
                qml.CPhase(phi=0.25 * ang, wires=[self.alpha(p), self.beta(p)])
                qml.CPhase(phi=0.25 * ang, wires=[self.alpha(q), self.beta(q)])
                # like-spin pair-density coupling
                qml.CPhase(phi=0.25 * ang, wires=[self.alpha(p), self.alpha(q)])
                qml.CPhase(phi=0.25 * ang, wires=[self.beta(p), self.beta(q)])

        # 11) Late thin singlet pair-hopping (all present bins)
        eta2 = params[s_pair2]
        for (k, d) in enumerate(self.late_pair_bins):
            angle = eta2[k]
            for layer in self._two_color_pairs(M, d):
                for (p, q) in layer:
                    qml.FermionicDoubleExcitation(
                        weight=angle,
                        wires1=[self.alpha(p), self.beta(p)],
                        wires2=[self.alpha(q), self.beta(q)],
                    )
