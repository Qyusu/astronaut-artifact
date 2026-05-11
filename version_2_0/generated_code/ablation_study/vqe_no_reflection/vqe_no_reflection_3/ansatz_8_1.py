from typing import cast, Dict, List, Optional, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as qnp
import warnings

# Suppress NumPy 2.0 deprecation warnings originating from external libraries
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class SafeCKDkPH(BaseVQEAnsatz):
    """Safe‑CKD‑kPH: Gradient‑Safe Clustered Delocalizer with k‑Space Singlet Pair‑Hopping.

    A number-conserving, Sz-preserving ansatz with built-in gradient-safety fallbacks.

    Hyperparameters provide conservative defaults and are adapted to system size at build time.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        mapping (str, optional): logical mapping label ("BK" or "JW"). Informational only. Defaults to "BK".
        flo_top_s (Optional[int], optional): FLO: top s virtuals per occupied (per spin). If None, set to min(3, ceil(log2 M)). Defaults to None.
        delta_flo (int, optional): Degree cap for FLO graph. Defaults to 3.
        delta_main (int, optional): Degree cap for main XY graphs. Defaults to 3.
        delta_j (int, optional): Degree cap for Jastrow pair graph. Defaults to 3.
        delta_pair (int, optional): Degree cap for pair-hopping per orbital. Defaults to 1.
        delta_pairj (int, optional): Degree cap for tail pair-density Jastrow. Defaults to 2.
        tau_pair (float, optional): Screening threshold proxy for pair-hopping (heuristic, not directly used). Defaults to 0.2.
        max_clusters (int, optional): Upper bound on number of contiguous clusters (<=3). Defaults to 3.
        angle_init_scale (float, optional): Suggested small-angle scale for initial parameters. Not used internally to set params.
            Provided for external initialization heuristics. Defaults to 0.08.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "BK",
        flo_top_s: Optional[int] = None,
        delta_flo: int = 3,
        delta_main: int = 3,
        delta_j: int = 3,
        delta_pair: int = 1,
        delta_pairj: int = 2,
        tau_pair: float = 0.2,
        max_clusters: int = 3,
        angle_init_scale: float = 0.08,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # number of spatial orbitals

        # Electrons (prefer active if provided)
        active_e = int(self.hamiltonian.get_active_electrons())
        total_e = int(self.hamiltonian.get_electrons())
        self.nelec: int = active_e if active_e > 0 else max(0, total_e)
        self.nelec = min(self.nelec, self.n_qubits)
        # spin partition (closed shell default; safe odd handling)
        self.n_alpha: int = int(math.ceil(self.nelec / 2))
        self.n_beta: int = int(self.nelec - self.n_alpha)

        # Hyperparameters and bounds
        self.mapping: str = mapping
        self.delta_flo: int = max(1, int(delta_flo))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_j: int = max(1, int(delta_j))
        self.delta_pair: int = max(1, int(delta_pair))
        self.delta_pairj: int = max(1, int(delta_pairj))
        self.tau_pair: float = float(tau_pair)
        self.angle_init_scale: float = float(angle_init_scale)

        # Set FLO s parameter
        if flo_top_s is None:
            self.flo_top_s: int = max(1, min(3, int(math.ceil(math.log2(max(2, self.M))))))
        else:
            self.flo_top_s = max(1, int(flo_top_s))

        # Cluster count heuristic (K <= 3)
        if self.M >= 12:
            K = 3
        elif self.M >= 6:
            K = 2
        else:
            K = 1
        self.K_cl: int = min(max(1, K), max(1, int(max_clusters)))

        # Wires helpers (ordering: 0->1α, 1->1β, 2->2α, 3->2β, ...)
        self._wa = lambda p: 2 * p
        self._wb = lambda p: 2 * p + 1

        # Build operator graphs and topologies
        self._build_graphs_and_topologies()

        # Parameter indexing (flat vector)
        self.slices: Dict[str, slice] = {}
        start = 0

        def add_slice(name: str, length: int) -> None:
            nonlocal start
            self.slices[name] = slice(start, start + length)
            start += length

        # FLO angles per occ-vir pair (spin-tied)
        add_slice("flo", len(self.flo_edges))
        # XY(1) per edge
        add_slice("xy1", len(self.xy_edges))
        # Early pair-hopping per short-distance bin
        add_slice("pair1", len(self.pair_bins_short))
        # Low-rank Jastrow per-orbital mu and nu
        add_slice("j_mu", self.M)
        add_slice("j_nu", self.M)
        # XY(2) per edge
        add_slice("xy2", len(self.xy_edges))
        # Clustered delocalizer: kappa (XY in k-space) and eta_k (k-space pair-hopping), per |k| class per cluster
        add_slice("kappa_k", sum(self.k_classes_per_cluster))
        add_slice("eta_k", sum(self.k_classes_per_cluster))
        # Boundary circulant gammas (D={1,2} if available)
        add_slice("gamma", len(self.boundary_bins))
        # Inter-cluster connector ring: single shared lambda if connectors exist
        add_slice("xc", 1 if len(self.connectors) > 0 and self.K_cl > 1 else 0)
        # NN booster: single shared lambda if M>1
        add_slice("nn", 1 if self.M > 1 else 0)
        # Tail exchange single chi
        add_slice("ex", 1 if len(self.ex_pairs) > 0 else 0)
        # Tail pair-density Jastrow per bin in {1,2} present
        add_slice("pairJ_tail", len(self.pair_density_bins))
        # Late pair-hopping per bin across all present distances
        add_slice("pair2", len(self.pair_bins_all))

        self.n_params = start

    # ---------- graph construction ----------
    def _build_graphs_and_topologies(self) -> None:
        M = self.M
        n_alpha_occ = min(self.n_alpha, M)
        # 1D seriation order
        orbitals = list(range(M))

        # FLO: per occupied i choose up to s virtuals (nearest in index), degree-capped
        self.flo_edges: List[Tuple[int, int]] = []  # pairs (i, a) in spatial orbital indices, spin-tied
        if n_alpha_occ > 0 and M - n_alpha_occ > 0:
            for i in range(n_alpha_occ):
                virtuals = list(range(n_alpha_occ, M))
                # nearest-by-index heuristic
                virtuals_sorted = sorted(virtuals, key=lambda a: abs(a - i))[: self.flo_top_s]
                deg = 0
                for a in virtuals_sorted:
                    if deg >= self.delta_flo:
                        break
                    self.flo_edges.append((i, a))
                    deg += 1
        # Safety: ensure at least one FLO edge if possible
        # (else XY/NN safety will kick in later)

        # O*: main XY screened edges (limited degree)
        self.xy_edges: List[Tuple[int, int]] = []
        degree_xy = {p: 0 for p in orbitals}
        # include nearest neighbors
        for p in range(M - 1):
            if degree_xy[p] < self.delta_main and degree_xy[p + 1] < self.delta_main:
                self.xy_edges.append((p, p + 1))
                degree_xy[p] += 1
                degree_xy[p + 1] += 1
        # include next-nearest if degree allows
        for p in range(M - 2):
            if degree_xy[p] < self.delta_main and degree_xy[p + 2] < self.delta_main:
                self.xy_edges.append((p, p + 2))
                degree_xy[p] += 1
                degree_xy[p + 2] += 1
        # XY safety: if empty, add a minimal ring
        if len(self.xy_edges) == 0 and M > 1:
            self.xy_edges = [(p, p + 1) for p in range(M - 1)]

        # Pair-hopping edges by distance bins
        # D_PH^short only includes d=1 if available
        self.pair_edges_by_bin: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, min(3, max(1, M - 1)) + 1):  # cover d=1,2 (and possibly 3 if M>3)
            pairs_d: List[Tuple[int, int]] = []
            degp = {p: 0 for p in orbitals}
            for p in range(M - d):
                q = p + d
                if degp[p] < self.delta_pair and degp[q] < self.delta_pair:
                    pairs_d.append((p, q))
                    degp[p] += 1
                    degp[q] += 1
            if len(pairs_d) > 0:
                self.pair_edges_by_bin[d] = pairs_d
        self.pair_bins_short: List[int] = [d for d in sorted(self.pair_edges_by_bin) if d == 1]
        self.pair_bins_all: List[int] = sorted(self.pair_edges_by_bin)

        # Low-rank Jastrow pair set J*: sparse ZZ-like pairs (degree-capped)
        self.jastrow_pairs: List[Tuple[int, int]] = []
        degj = {p: 0 for p in orbitals}
        # prefer short distances first
        for d in [1, 2, 3]:
            for p in range(M - d):
                q = p + d
                if degj[p] < self.delta_j and degj[q] < self.delta_j:
                    self.jastrow_pairs.append((p, q))
                    degj[p] += 1
                    degj[q] += 1
        # Safety: if empty, add at least nearest-neighbor chain
        if len(self.jastrow_pairs) == 0:
            for p in range(M - 1):
                self.jastrow_pairs.append((p, p + 1))

        # Clusters: contiguous partition (<=3 clusters)
        self.clusters: List[List[int]] = []
        if self.K_cl <= 1:
            self.clusters = [orbitals]
        else:
            base = M // self.K_cl
            rem = M - base * self.K_cl
            start = 0
            for k in range(self.K_cl):
                size = base + (1 if k < rem else 0)
                if size <= 0:
                    continue
                self.clusters.append(list(range(start, start + size)))
                start += size
        # k-classes per cluster (pairs from ends inward)
        self.k_classes_per_cluster: List[int] = [len(c) // 2 for c in self.clusters]

        # Boundary circulant pairs across cluster boundaries for D={1,2}
        self.boundary_pairs: Dict[int, List[Tuple[int, int]]] = {1: [], 2: []}
        if len(self.clusters) > 1:
            K = len(self.clusters)
            for k in range(K):
                c = self.clusters[k]
                c_next = self.clusters[(k + 1) % K]
                if len(c) == 0 or len(c_next) == 0:
                    continue
                p_last = c[-1]
                q_first = c_next[0]
                # d=1 boundary
                if abs(q_first - p_last) == 1:
                    self.boundary_pairs[1].append((p_last, q_first))
                # d=2 boundary (two possible neighbors if exist)
                if len(c) >= 2:
                    p_last2 = c[-2]
                    if abs(q_first - p_last2) == 2:
                        self.boundary_pairs[2].append((p_last2, q_first))
                if len(c_next) >= 2:
                    q_first2 = c_next[1]
                    if abs(q_first2 - p_last) == 2:
                        self.boundary_pairs[2].append((p_last, q_first2))
        # Ensure at least D={1} global circulant if clusters too small
        if len(self.boundary_pairs[1]) == 0 and M > 1:
            # add a simple global nearest neighbor at the single boundary between halves
            mid = M // 2
            self.boundary_pairs[1].append((mid - 1, mid)) if mid > 0 else None

        # Which boundary bins exist
        self.boundary_bins: List[int] = [d for d in [1, 2] if len(self.boundary_pairs[d]) > 0]

        # Inter-cluster connectors B_x (<=2 per cluster). Use boundary connectors by default.
        self.connectors: List[Tuple[int, int]] = []
        if len(self.clusters) > 1:
            for k in range(len(self.clusters)):
                c = self.clusters[k]
                c_next = self.clusters[(k + 1) % len(self.clusters)]
                if len(c) == 0 or len(c_next) == 0:
                    continue
                self.connectors.append((c[-1], c_next[0]))
        # Safety: if empty and K_cl>1, connect medoids
        if len(self.connectors) == 0 and len(self.clusters) > 1:
            meds = [c[len(c) // 2] for c in self.clusters if len(c) > 0]
            if len(meds) >= 2:
                self.connectors.append((meds[0], meds[1]))

        # NN booster edges (open chain)
        self.nn_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(M - 1)]

        # Tail exchange pairs: tiny screened set; use nearest neighbors
        self.ex_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(M - 1)]

        # Tail pair-density Jastrow bins in {1,2}
        self.pair_density_bins: List[int] = []
        if M > 1:
            self.pair_density_bins.append(1)
        if M > 2:
            self.pair_density_bins.append(2)

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Safe‑CKD‑kPH ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,)
        """
        # Helpers for wire indices
        wa = self._wa
        wb = self._wb

        M = self.M
        n_alpha = self.n_alpha
        n_beta = self.n_beta

        # Prepare Hartree–Fock reference |HF>
        # Fill alpha first orbitals then beta
        for p in range(min(n_alpha, M)):
            qml.X(wires=wa(p))
        for p in range(min(n_beta, M)):
            qml.X(wires=wb(p))

        # Extract parameter segments (no reassignment of params)
        sl = self.slices

        # 1) U_FLO: screened occ-vir fermionic Givens rotations (XY, spin-tied)
        flo_the = params[sl["flo"]] if sl["flo"].stop - sl["flo"].start > 0 else qnp.array([])
        for idx, (i, a) in enumerate(self.flo_edges):
            if idx >= flo_the.shape[0]:
                break
            phi = flo_the[idx]
            # alpha
            qml.IsingXY(phi, wires=[wa(i), wa(a)])
            # beta
            qml.IsingXY(phi, wires=[wb(i), wb(a)])

        # 2) U_XY^(1): screened spin-paired XY on O*
        xy1_the = params[sl["xy1"]] if sl["xy1"].stop - sl["xy1"].start > 0 else qnp.array([])
        for idx, (p, q) in enumerate(self.xy_edges):
            if idx >= xy1_the.shape[0]:
                break
            phi = xy1_the[idx]
            qml.IsingXY(phi, wires=[wa(p), wa(q)])
            qml.IsingXY(phi, wires=[wb(p), wb(q)])

        # 3) U_pair^(1): early thin singlet pair-hopping on shortest bins (d=1)
        pair1_the = params[sl["pair1"]] if sl["pair1"].stop - sl["pair1"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.pair_bins_short):
            if bidx >= pair1_the.shape[0]:
                break
            eta = pair1_the[bidx]
            for (p, q) in self.pair_edges_by_bin.get(d, []):
                qml.DoubleExcitation(eta, wires=[wa(p), wb(p), wa(q), wb(q)])

        # 4) U_J^lr: additive low-rank Jastrow, per-orbital mu and nu on sparse set J*
        j_mu = params[sl["j_mu"]] if sl["j_mu"].stop - sl["j_mu"].start > 0 else qnp.zeros(0)
        j_nu = params[sl["j_nu"]] if sl["j_nu"].stop - sl["j_nu"].start > 0 else qnp.zeros(0)
        # Implement via ZZ rotations; coefficients approximate diagonal mapping
        for (p, q) in self.jastrow_pairs:
            mu_p = j_mu[p] if p < j_mu.shape[0] else qnp.array(0.0)
            mu_q = j_mu[q] if q < j_mu.shape[0] else qnp.array(0.0)
            nu_p = j_nu[p] if p < j_nu.shape[0] else qnp.array(0.0)
            nu_q = j_nu[q] if q < j_nu.shape[0] else qnp.array(0.0)
            mu_sum = mu_p + mu_q
            nu_sum = nu_p + nu_q
            # charge-density term ~ (mu_sum) * n_p n_q -> ZZ contributions (1/4 each spin pair)
            c_mu = mu_sum / 4.0
            # spin term ~ (nu_sum)*(n_{pα}-n_{pβ})(n_{qα}-n_{qβ}) => same-spin +, opposite -
            c_nu = nu_sum / 4.0
            # Apply ZZ with angle = 2*c (since PauliRot exp(-i angle/2 ZZ))
            # charge ZZ on all spin combos
            qml.PauliRot(2 * c_mu, wires=[wa(p), wa(q)], pauli_word="ZZ")
            qml.PauliRot(2 * c_mu, wires=[wa(p), wb(q)], pauli_word="ZZ")
            qml.PauliRot(2 * c_mu, wires=[wb(p), wa(q)], pauli_word="ZZ")
            qml.PauliRot(2 * c_mu, wires=[wb(p), wb(q)], pauli_word="ZZ")
            # spin-difference ZZ: same-spin +c_nu, opposite -c_nu
            qml.PauliRot(2 * c_nu, wires=[wa(p), wa(q)], pauli_word="ZZ")
            qml.PauliRot(2 * c_nu, wires=[wb(p), wb(q)], pauli_word="ZZ")
            qml.PauliRot(-2 * c_nu, wires=[wa(p), wb(q)], pauli_word="ZZ")
            qml.PauliRot(-2 * c_nu, wires=[wb(p), wa(q)], pauli_word="ZZ")

        # 5) U_XY^(2): second XY layer
        xy2_the = params[sl["xy2"]] if sl["xy2"].stop - sl["xy2"].start > 0 else qnp.array([])
        for idx, (p, q) in enumerate(self.xy_edges):
            if idx >= xy2_the.shape[0]:
                break
            phi = xy2_the[idx]
            qml.IsingXY(phi, wires=[wa(p), wa(q)])
            qml.IsingXY(phi, wires=[wb(p), wb(q)])

        # 6) Clustered delocalizer with k-space micro-layer and boundary circulant
        kappa_all = params[sl["kappa_k"]] if sl["kappa_k"].stop - sl["kappa_k"].start > 0 else qnp.array([])
        eta_k_all = params[sl["eta_k"]] if sl["eta_k"].stop - sl["eta_k"].start > 0 else qnp.array([])
        k_off = 0
        e_off = 0
        for ci, c in enumerate(self.clusters):
            num_k = self.k_classes_per_cluster[ci] if ci < len(self.k_classes_per_cluster) else 0
            for r in range(num_k):
                p = c[r]
                q = c[-(r + 1)]
                kappa = kappa_all[k_off + r] if (k_off + r) < kappa_all.shape[0] else qnp.array(0.0)
                eta_k = eta_k_all[e_off + r] if (e_off + r) < eta_k_all.shape[0] else qnp.array(0.0)
                # |k|-tied XY mixing
                qml.IsingXY(kappa, wires=[wa(p), wa(q)])
                qml.IsingXY(kappa, wires=[wb(p), wb(q)])
                # k-space singlet pair-hopping micro-layer
                qml.DoubleExcitation(eta_k, wires=[wa(p), wb(p), wa(q), wb(q)])
            k_off += num_k
            e_off += num_k

        # Boundary circulant U_circ^boundary with shared gammas for D in {1,2}
        gamma = params[sl["gamma"]] if sl["gamma"].stop - sl["gamma"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.boundary_bins):
            g = gamma[bidx] if bidx < gamma.shape[0] else qnp.array(0.0)
            for (p, q) in self.boundary_pairs.get(d, []):
                qml.IsingXY(g, wires=[wa(p), wa(q)])
                qml.IsingXY(g, wires=[wb(p), wb(q)])

        # 7) Inter-cluster XY connector ring, shared lambda_xc
        if (sl["xc"].stop - sl["xc"].start) > 0 and len(self.connectors) > 0 and self.K_cl > 1:
            lam_xc = params[sl["xc"]][0]
            for (p, q) in self.connectors:
                qml.IsingXY(lam_xc, wires=[wa(p), wa(q)])
                qml.IsingXY(lam_xc, wires=[wb(p), wb(q)])

        # 8) NN XY booster, shared lambda
        if (sl["nn"].stop - sl["nn"].start) > 0 and self.M > 1:
            lam_nn = params[sl["nn"]][0]
            for (p, q) in self.nn_edges:
                qml.IsingXY(lam_nn, wires=[wa(p), wa(q)])
                qml.IsingXY(lam_nn, wires=[wb(p), wb(q)])

        # 9) Tail diagonals: SU(2) exchange micro-layer (approximated via XY same-spin) and pair-density Jastrow
        if (sl["ex"].stop - sl["ex"].start) > 0 and len(self.ex_pairs) > 0:
            chi = params[sl["ex"]][0]
            for (p, q) in self.ex_pairs:
                qml.IsingXY(chi, wires=[wa(p), wa(q)])
                qml.IsingXY(chi, wires=[wb(p), wb(q)])
        # Pair-density Jastrow on bins d in {1,2}, PauliRot with ZZZZ
        pairJ = params[sl["pairJ_tail"]] if sl["pairJ_tail"].stop - sl["pairJ_tail"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.pair_density_bins):
            if bidx >= pairJ.shape[0]:
                break
            xi = pairJ[bidx]
            # ZZZZ coefficient ~ xi/16 -> angle=2*c = xi/8
            theta_zzzz = xi / 8.0
            for p in range(M - d):
                q = p + d
                qml.PauliRot(2 * theta_zzzz, wires=[wa(p), wb(p), wa(q), wb(q)], pauli_word="ZZZZ")

        # 10) U_pair^(2): late thin singlet pair-hopping across all present bins
        pair2 = params[sl["pair2"]] if sl["pair2"].stop - sl["pair2"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.pair_bins_all):
            if bidx >= pair2.shape[0]:
                break
            eta2 = pair2[bidx]
            for (p, q) in self.pair_edges_by_bin.get(d, []):
                qml.DoubleExcitation(eta2, wires=[wa(p), wb(p), wa(q), wb(q)])
