from typing import cast, Dict, List, Optional, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as qnp


class SafeCKDkPHShared(BaseVQEAnsatz):
    """Safe‑CKD‑kPH‑Shared: Gradient‑Safe k‑Space Singlet Pair‑Hopping with Global |k|-Tied Sharing.

    Number- and Sz-conserving ansatz with safety fallbacks and global |k|-shared delocalization.

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)
        mapping: informational string for fermion-to-qubit mapping ("BK" or "JW"). Defaults to "BK".
        flo_top_s: FLO: top virtuals per occupied (per spin). If None, set to min(3, ceil(log2 M)). Defaults to None.
        delta_flo: FLO degree cap. Defaults to 3.
        delta_main: main XY graph degree cap. Defaults to 3.
        delta_j: Jastrow pair graph degree cap. Defaults to 3.
        delta_pair: pair-hopping per-orbital degree cap. Defaults to 1.
        delta_pairj: tail pair-density Jastrow degree cap. Defaults to 2.
        tau_pair: heuristic threshold for pair-hopping screening (not directly used). Defaults to 0.2.
        max_clusters: maximum number of contiguous clusters (<=3). Defaults to 3.
        angle_init_scale: reference small-angle scale for external initialization. Defaults to 0.08.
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

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.M: int = max(1, self.n_qubits // 2)

        # Electron counts (prefer active if available)
        active_e = int(self.hamiltonian.get_active_electrons())
        total_e = int(self.hamiltonian.get_electrons())
        self.nelec: int = active_e if active_e > 0 else max(0, total_e)
        self.nelec = min(self.nelec, self.n_qubits)
        self.n_alpha: int = int(math.ceil(self.nelec / 2))
        self.n_beta: int = int(self.nelec - self.n_alpha)

        # Hyperparameters
        self.mapping: str = mapping
        self.delta_flo: int = max(1, int(delta_flo))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_j: int = max(1, int(delta_j))
        self.delta_pair: int = max(1, int(delta_pair))
        self.delta_pairj: int = max(1, int(delta_pairj))
        self.tau_pair: float = float(tau_pair)
        self.angle_init_scale: float = float(angle_init_scale)

        if flo_top_s is None:
            self.flo_top_s: int = max(1, min(3, int(math.ceil(math.log2(max(2, self.M))))))
        else:
            self.flo_top_s = max(1, int(flo_top_s))

        # Heuristic cluster count (<=3)
        if self.M >= 12:
            K = 3
        elif self.M >= 6:
            K = 2
        else:
            K = 1
        self.K_cl: int = min(max(1, K), max(1, int(max_clusters)))

        # Wire helpers for spin ordering (pα, pβ)
        self._wa = lambda p: 2 * p
        self._wb = lambda p: 2 * p + 1

        # Build screened graphs and topologies
        self._build_graphs_and_topologies()

        # Parameter layout (flat vector)
        self.slices: Dict[str, slice] = {}
        start = 0

        def add_slice(name: str, length: int) -> None:
            nonlocal start
            self.slices[name] = slice(start, start + length)
            start += length

        # FLO angles per edge
        add_slice("flo", len(self.flo_edges))
        # XY(1)
        add_slice("xy1", len(self.xy_edges))
        # Early pair-hopping: per short bin (d=1 if present)
        add_slice("pair1", len(self.pair_bins_short))
        # Low-rank Jastrow per-orbital mu and nu
        add_slice("j_mu", self.M)
        add_slice("j_nu", self.M)
        # XY(2)
        add_slice("xy2", len(self.xy_edges))
        # Global |k|-shared delocalizer parameters
        add_slice("kappa_k", self.num_k_global)
        add_slice("eta_k", self.num_k_global)
        # Boundary circulant gammas for D in {1,2} present
        add_slice("gamma", len(self.boundary_bins))
        # Inter-cluster connectors: up to two bins (short/long)
        add_slice("xc", len(self.connector_bins))
        # NN booster
        add_slice("nn", 1 if self.M > 1 else 0)
        # Tail exchange single angle if any pairs
        add_slice("ex", 1 if len(self.ex_pairs) > 0 else 0)
        # Tail pair-density Jastrow (bins in {1,2} present)
        add_slice("pairJ_tail", len(self.pair_density_bins))
        # Late pair-hopping (all bins present)
        add_slice("pair2", len(self.pair_bins_all))

        self.n_params = start

    # ---------------- graph construction ----------------
    def _build_graphs_and_topologies(self) -> None:
        M = self.M
        orbitals = list(range(M))
        n_occ_a = min(self.n_alpha, M)

        # FLO edges: for each occupied i, choose nearest-by-index virtuals up to flo_top_s and degree cap
        self.flo_edges: List[Tuple[int, int]] = []
        if n_occ_a > 0 and M - n_occ_a > 0:
            for i in range(n_occ_a):
                virtuals = list(range(n_occ_a, M))
                cand = sorted(virtuals, key=lambda a: abs(a - i))[: self.flo_top_s]
                deg = 0
                for a in cand:
                    if deg >= self.delta_flo:
                        break
                    self.flo_edges.append((i, a))
                    deg += 1

        # Screened XY edges O*: start with NN and add NNN respecting degree cap
        self.xy_edges: List[Tuple[int, int]] = []
        degree_xy = {p: 0 for p in orbitals}
        for p in range(M - 1):
            if degree_xy[p] < self.delta_main and degree_xy[p + 1] < self.delta_main:
                self.xy_edges.append((p, p + 1))
                degree_xy[p] += 1
                degree_xy[p + 1] += 1
        for p in range(M - 2):
            if degree_xy[p] < self.delta_main and degree_xy[p + 2] < self.delta_main:
                self.xy_edges.append((p, p + 2))
                degree_xy[p] += 1
                degree_xy[p + 2] += 1
        if len(self.xy_edges) == 0 and M > 1:
            self.xy_edges = [(p, p + 1) for p in range(M - 1)]

        # Pair-hopping edges by distance bins d
        self.pair_edges_by_bin: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, min(3, max(1, M - 1)) + 1):  # d=1,2,(3 if possible)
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

        # Low-rank Jastrow sparse pair set (degree-capped, prefer short distances)
        self.jastrow_pairs: List[Tuple[int, int]] = []
        degj = {p: 0 for p in orbitals}
        for d in [1, 2, 3]:
            for p in range(M - d):
                q = p + d
                if degj[p] < self.delta_j and degj[q] < self.delta_j:
                    self.jastrow_pairs.append((p, q))
                    degj[p] += 1
                    degj[q] += 1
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

        # Global |k| classes across clusters: class id = floor(log2(r+1)), r is pair index from ends
        max_pairs = max([len(c) // 2 for c in self.clusters]) if len(self.clusters) > 0 else 0
        self.num_k_global: int = 0 if max_pairs == 0 else int(math.floor(math.log2(max_pairs))) + 1

        # Boundary circulant pairs for D={1,2}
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
                if abs(q_first - p_last) == 1:
                    self.boundary_pairs[1].append((p_last, q_first))
                # attempt to add some d=2 if geometry allows
                if len(c) >= 2 and abs(q_first - c[-2]) == 2:
                    self.boundary_pairs[2].append((c[-2], q_first))
                if len(c_next) >= 2 and abs(c_next[1] - p_last) == 2:
                    self.boundary_pairs[2].append((p_last, c_next[1]))
        if len(self.boundary_pairs[1]) == 0 and M > 1:
            mid = M // 2
            if mid > 0:
                self.boundary_pairs[1].append((mid - 1, mid))
        self.boundary_bins: List[int] = [d for d in [1, 2] if len(self.boundary_pairs[d]) > 0]

        # Inter-cluster connectors: at most one boundary connector per cluster (<=2 per cluster overall)
        # Build base connectors along boundaries then bin by length into short (d<=2) and long (d>2)
        connectors_all: List[Tuple[int, int]] = []
        if len(self.clusters) > 1:
            for k in range(len(self.clusters)):
                c = self.clusters[k]
                c_next = self.clusters[(k + 1) % len(self.clusters)]
                if len(c) == 0 or len(c_next) == 0:
                    continue
                connectors_all.append((c[-1], c_next[0]))
        # Safety: if empty and multiple clusters, connect medoids
        if len(connectors_all) == 0 and len(self.clusters) > 1:
            meds = [c[len(c) // 2] for c in self.clusters if len(c) > 0]
            if len(meds) >= 2:
                connectors_all.append((meds[0], meds[1]))

        self.connectors_short: List[Tuple[int, int]] = []
        self.connectors_long: List[Tuple[int, int]] = []
        for (p, q) in connectors_all:
            d = abs(q - p)
            if d <= 2:
                self.connectors_short.append((p, q))
            else:
                self.connectors_long.append((p, q))
        # Determine which bins exist (order fixed: short, long)
        self.connector_bins: List[str] = []
        if len(self.connectors_short) > 0:
            self.connector_bins.append("short")
        if len(self.connectors_long) > 0:
            self.connector_bins.append("long")

        # NN booster edges (open chain)
        self.nn_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(M - 1)]

        # Tail exchange: small set, choose NN
        self.ex_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(M - 1)]

        # Tail pair-density bins in {1,2}
        self.pair_density_bins: List[int] = []
        if M > 1:
            self.pair_density_bins.append(1)
        if M > 2:
            self.pair_density_bins.append(2)

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the Safe‑CKD‑kPH‑Shared ansatz layers.

        Args:
            params: flat array of trainable parameters, shape (n_params,)
        """
        wa = self._wa
        wb = self._wb
        M = self.M

        # Prepare HF reference |HF>
        for p in range(min(self.n_alpha, M)):
            qml.PauliX(wires=wa(p))
        for p in range(min(self.n_beta, M)):
            qml.PauliX(wires=wb(p))

        sl = self.slices

        # 1) U_FLO: spin-tied single-particle Givens on occ-vir edges
        flo = params[sl["flo"]] if sl["flo"].stop - sl["flo"].start > 0 else qnp.array([])
        for idx, (i, a) in enumerate(self.flo_edges):
            if idx >= flo.shape[0]:
                break
            phi = flo[idx]
            qml.IsingXY(phi=phi, wires=[wa(i), wa(a)])
            qml.IsingXY(phi=phi, wires=[wb(i), wb(a)])

        # 2) U_XY^(1): screened, spin-paired XY
        xy1 = params[sl["xy1"]] if sl["xy1"].stop - sl["xy1"].start > 0 else qnp.array([])
        for idx, (p, q) in enumerate(self.xy_edges):
            if idx >= xy1.shape[0]:
                break
            phi = xy1[idx]
            qml.IsingXY(phi=phi, wires=[wa(p), wa(q)])
            qml.IsingXY(phi=phi, wires=[wb(p), wb(q)])

        # 3) U_pair^(1): early thin singlet pair-hopping on shortest bin(s)
        pair1 = params[sl["pair1"]] if sl["pair1"].stop - sl["pair1"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.pair_bins_short):
            if bidx >= pair1.shape[0]:
                break
            eta = pair1[bidx]
            for (p, q) in self.pair_edges_by_bin.get(d, []):
                qml.DoubleExcitation(phi=eta, wires=[wa(p), wb(p), wa(q), wb(q)])

        # 4) U_J^lr: additive low-rank Jastrow (per-orbital mu, nu) on sparse J*
        j_mu = params[sl["j_mu"]] if sl["j_mu"].stop - sl["j_mu"].start > 0 else qnp.zeros(0)
        j_nu = params[sl["j_nu"]] if sl["j_nu"].stop - sl["j_nu"].start > 0 else qnp.zeros(0)
        for (p, q) in self.jastrow_pairs:
            mu_sum = (j_mu[p] if p < j_mu.shape[0] else 0.0) + (
                j_mu[q] if q < j_mu.shape[0] else 0.0
            )
            nu_sum = (j_nu[p] if p < j_nu.shape[0] else 0.0) + (
                j_nu[q] if q < j_nu.shape[0] else 0.0
            )
            c_mu = mu_sum / 4.0
            c_nu = nu_sum / 4.0
            # charge ZZ on all spin combinations
            for wires in ([wa(p), wa(q)], [wa(p), wb(q)], [wb(p), wa(q)], [wb(p), wb(q)]):
                qml.PauliRot(theta=2 * c_mu, pauli_word="ZZ", wires=wires)
            # spin-difference: same-spin +, opposite -
            qml.PauliRot(theta=2 * c_nu, pauli_word="ZZ", wires=[wa(p), wa(q)])
            qml.PauliRot(theta=2 * c_nu, pauli_word="ZZ", wires=[wb(p), wb(q)])
            qml.PauliRot(theta=2 * (-c_nu), pauli_word="ZZ", wires=[wa(p), wb(q)])
            qml.PauliRot(theta=2 * (-c_nu), pauli_word="ZZ", wires=[wb(p), wa(q)])

        # 5) U_XY^(2): second screened XY layer
        xy2 = params[sl["xy2"]] if sl["xy2"].stop - sl["xy2"].start > 0 else qnp.array([])
        for idx, (p, q) in enumerate(self.xy_edges):
            if idx >= xy2.shape[0]:
                break
            phi = xy2[idx]
            qml.IsingXY(phi=phi, wires=[wa(p), wa(q)])
            qml.IsingXY(phi=phi, wires=[wb(p), wb(q)])

        # 6) Clustered delocalizer with global |k|-shared XY and k-space pair-hopping, then boundary circulant
        kappa_k = params[sl["kappa_k"]] if sl["kappa_k"].stop - sl["kappa_k"].start > 0 else qnp.array([])
        eta_k = params[sl["eta_k"]] if sl["eta_k"].stop - sl["eta_k"].start > 0 else qnp.array([])
        for ci, c in enumerate(self.clusters):
            num_pairs = len(c) // 2
            for r in range(num_pairs):
                # class id = floor(log2(r+1)), guarded by available params
                cls = int(math.floor(math.log2(r + 1))) if (r + 1) > 0 else 0
                kappa = kappa_k[cls] if cls < kappa_k.shape[0] else 0.0
                eta = eta_k[cls] if cls < eta_k.shape[0] else 0.0
                p = c[r]
                q = c[-(r + 1)]
                qml.IsingXY(phi=kappa, wires=[wa(p), wa(q)])
                qml.IsingXY(phi=kappa, wires=[wb(p), wb(q)])
                qml.DoubleExcitation(phi=eta, wires=[wa(p), wb(p), wa(q), wb(q)])
        # Boundary circulant U_circ^{boundary} with shared gammas per D
        gamma = params[sl["gamma"]] if sl["gamma"].stop - sl["gamma"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.boundary_bins):
            g = gamma[bidx] if bidx < gamma.shape[0] else 0.0
            for (p, q) in self.boundary_pairs.get(d, []):
                qml.IsingXY(phi=g, wires=[wa(p), wa(q)])
                qml.IsingXY(phi=g, wires=[wb(p), wb(q)])

        # 7) Inter-cluster XY connector ring with two bins (short, long)
        if (sl["xc"].stop - sl["xc"].start) > 0 and len(self.connector_bins) > 0:
            # bins in fixed order: short then long if present
            idx_param = 0
            if "short" in self.connector_bins:
                lam_s = params[sl["xc"]][idx_param]
                for (p, q) in self.connectors_short:
                    qml.IsingXY(phi=lam_s, wires=[wa(p), wa(q)])
                    qml.IsingXY(phi=lam_s, wires=[wb(p), wb(q)])
                idx_param += 1
            if "long" in self.connector_bins and (sl["xc"].start + idx_param) < sl["xc"].stop:
                lam_l = params[sl["xc"]][idx_param]
                for (p, q) in self.connectors_long:
                    qml.IsingXY(phi=lam_l, wires=[wa(p), wa(q)])
                    qml.IsingXY(phi=lam_l, wires=[wb(p), wb(q)])

        # 8) NN XY booster (shared)
        if (sl["nn"].stop - sl["nn"].start) > 0 and self.M > 1:
            lam_nn = params[sl["nn"]][0]
            for (p, q) in self.nn_edges:
                qml.IsingXY(phi=lam_nn, wires=[wa(p), wa(q)])
                qml.IsingXY(phi=lam_nn, wires=[wb(p), wb(q)])

        # 9) Tail diagonals: SU(2) exchange (approx via XY same-spin) and pair-density Jastrow
        if (sl["ex"].stop - sl["ex"].start) > 0 and len(self.ex_pairs) > 0:
            chi = params[sl["ex"]][0]
            for (p, q) in self.ex_pairs:
                qml.IsingXY(phi=chi, wires=[wa(p), wa(q)])
                qml.IsingXY(phi=chi, wires=[wb(p), wb(q)])
        pairJ = params[sl["pairJ_tail"]] if sl["pairJ_tail"].stop - sl["pairJ_tail"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.pair_density_bins):
            if bidx >= pairJ.shape[0]:
                break
            xi = pairJ[bidx]
            theta_zzzz = xi / 8.0  # PauliRot theta=2*c, c=xi/16
            for p in range(M - d):
                q = p + d
                qml.PauliRot(theta=2 * theta_zzzz, pauli_word="ZZZZ", wires=[wa(p), wb(p), wa(q), wb(q)])

        # 10) U_pair^(2): late singlet pair-hopping across all bins
        pair2 = params[sl["pair2"]] if sl["pair2"].stop - sl["pair2"].start > 0 else qnp.array([])
        for bidx, d in enumerate(self.pair_bins_all):
            if bidx >= pair2.shape[0]:
                break
            eta2 = pair2[bidx]
            for (p, q) in self.pair_edges_by_bin.get(d, []):
                qml.DoubleExcitation(phi=eta2, wires=[wa(p), wb(p), wa(q), wb(q)])
