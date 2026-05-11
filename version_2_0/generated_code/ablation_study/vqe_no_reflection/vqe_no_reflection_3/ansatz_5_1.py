from typing import List, Tuple, Dict, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DB_lrJ_EXbin_2PH_kHybrid_NN(BaseVQEAnsatz):
    """DB-lrJ+EXbin-2PH-kHybrid-NN: FLO–2XY with Low-Rank Jastrow, Binned Exchange, Split Pair-Hopping,
    k/circ Hybrid Delocalizer, and NN XY booster.

    Layer order:
      1) U_FLO
      2) U_XY^(1)
      3) U_pair^(1)
      4) U_J^lr
      5) U_EX^bin
      6) U_XY^(2)
      7) U_kHybrid (k-space and/or short-circulant)
      8) U_XY^NN
      9) U_pair^(2)

    Notes:
      - Spin-orbital ordering assumed interleaved (pα, pβ) for p=0..M-1.
      - This implementation is independent of qubit number and builds sparse, geometry-agnostic graphs
        using distance heuristics when integral-driven screening is unavailable.
      - The ansatz preserves particle number and Sz in the JW/interleaved representation.

    Args:
        device: QXMT BaseDevice
        hamiltonian: MolecularHamiltonian
        s (int|None): virtuals per occupied for FLO screening. Default min(3, ceil(log2 M)).
        delta_FLO (int): degree cap for FLO edges per occupied. Default 3.
        delta_main (int): degree cap for XY edges per spatial orbital. Default 3.
        delta_J (int): maximum ring distance included in Jastrow edges. Default 3.
        delta_pair (int): degree cap for pair-hopping matching (implemented as disjoint matchings). Default 1.
        tau_pair (float): threshold placeholder for pair selection (unused in heuristic). Default 0.2.
        tau_chain (float): chain-likeness threshold for k-hybrid. Default 0.6.
        tau_low (float): low chain-likeness threshold. Default 0.3.
        D_ex (Optional[List[int]]): exchange distance bins; choose from {1} or {1,2}. Default {1}.
        chain_score (Optional[float]): override chain-likeness score S_chain in [0,1]; if None, set to 0.7.

    Example:
        ansatz = DB_lrJ_EXbin_2PH_kHybrid_NN(device, hamiltonian)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        s: Optional[int] = None,
        delta_FLO: int = 3,
        delta_main: int = 3,
        delta_J: int = 3,
        delta_pair: int = 1,
        tau_pair: float = 0.2,
        tau_chain: float = 0.6,
        tau_low: float = 0.3,
        D_ex: Optional[List[int]] = None,
        chain_score: Optional[float] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes
        self.n_spin_orb = self.hamiltonian.get_active_spin_orbitals() if hasattr(self.hamiltonian, "get_active_spin_orbitals") else self.hamiltonian.get_spin_orbitals()  # type: ignore[attr-defined]
        if self.n_spin_orb is None:
            self.n_spin_orb = self.hamiltonian.get_spin_orbitals()
        self.M = self.n_spin_orb // 2  # spatial orbitals
        self.n_elec = self.hamiltonian.get_active_electrons() if hasattr(self.hamiltonian, "get_active_electrons") else self.hamiltonian.get_electrons()  # type: ignore[attr-defined]
        if self.n_elec is None:
            self.n_elec = self.hamiltonian.get_electrons()
        self.n_occ = max(0, min(self.M, self.n_elec // 2))  # closed-shell estimate

        # Hyperparameters with safe defaults
        self.delta_FLO = max(1, int(delta_FLO))
        self.delta_main = max(1, int(delta_main))
        self.delta_J = max(0, int(delta_J))
        self.delta_pair = max(1, int(delta_pair))
        self.tau_pair = float(tau_pair)
        self.tau_chain = float(tau_chain)
        self.tau_low = float(tau_low)
        self.D_ex = list(D_ex) if D_ex is not None else [1]
        self.D_ex = [d for d in self.D_ex if d in (1, 2)]
        if len(self.D_ex) == 0:
            self.D_ex = [1]
        # FLO selection: default s = min(3, ceil(log2 M))
        self.s = s if (s is not None and s > 0) else max(1, min(3, math.ceil(math.log2(self.M)) if self.M > 1 else 1))

        # Heuristic chain-likeness
        self.chain_score = float(chain_score) if chain_score is not None else 0.7

        # Build sparse operator graphs
        self._build_graphs()

        # Parameter bookkeeping (compute total and offsets)
        self._build_param_layout()

    # ---------------------------- Internal helpers ----------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _ring_dist(self, p: int, q: int) -> int:
        d = abs(p - q)
        return min(d, self.M - d)

    def _unique_edge(self, p: int, q: int) -> Tuple[int, int]:
        return (p, q) if p < q else (q, p)

    def _build_graphs(self) -> None:
        M = self.M
        # FLO edges: from occupied i to s virtual a, degree-capped per occupied
        flo_edges: List[Tuple[int, int]] = []
        for i in range(self.n_occ):
            deg = 0
            # choose s virtuals by nearest index (as a surrogate for screening)
            for da in range(M - self.n_occ):
                if deg >= min(self.s, self.delta_FLO):
                    break
                a = self.n_occ + ((i + da) % max(1, (M - self.n_occ)))
                if a >= M:
                    continue
                e = self._unique_edge(i, a)
                if e not in flo_edges:
                    flo_edges.append(e)
                    deg += 1
        self.flo_edges = flo_edges

        # XY main edges O*: nearest neighbors (d=1) and some next neighbors (d=2) with degree cap
        degrees: Dict[int, int] = {p: 0 for p in range(M)}
        xy_edges: List[Tuple[int, int]] = []
        for d in (1, 2):
            for p in range(M - d):  # open chain to avoid wrap pathologies
                q = p + d
                if degrees[p] < self.delta_main and degrees[q] < self.delta_main:
                    e = self._unique_edge(p, q)
                    if e not in xy_edges:
                        xy_edges.append(e)
                        degrees[p] += 1
                        degrees[q] += 1
        self.xy_edges = xy_edges

        # Jastrow edges J*: density/spin-diagonal pairs up to distance delta_J (open chain)
        j_edges: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_J, max(0, M - 1)) + 1):
            for p in range(M - d):
                q = p + d
                j_edges.append(self._unique_edge(p, q))
        self.j_edges = j_edges

        # Exchange micro-layer bins B_d: select up to K_ex ~ ceil(0.5M) edges per provided distance
        K_ex = max(1, math.ceil(0.5 * M))
        ex_bins: Dict[int, List[Tuple[int, int]]] = {}
        if len(self.D_ex) > 0:
            quota = max(1, K_ex // len(self.D_ex))
            for d in self.D_ex:
                edges_d: List[Tuple[int, int]] = []
                for p in range(M - d):
                    q = p + d
                    edges_d.append(self._unique_edge(p, q))
                ex_bins[d] = edges_d[: quota]
        self.ex_bins = ex_bins

        # Pair-hopping bins P*_d: disjoint matchings with distances 1 and optionally 2
        # Early layer uses short bin(s): distance 1 when possible
        ph_bins_all: Dict[int, List[Tuple[int, int]]] = {}
        # Build a disjoint matching for each d by stepping 2d
        for d in (1, 2):
            if M - d <= 0:
                continue
            pairs: List[Tuple[int, int]] = []
            p = 0
            while p + d < M:
                pairs.append((p, p + d))
                p += 2 * d
            if len(pairs) > 0:
                ph_bins_all[d] = pairs
        self.ph_bins_all = ph_bins_all
        self.ph_bins_early = {d: ph_bins_all[d] for d in ph_bins_all.keys() if d == 1}

        # k-hybrid: k-space pairs (mirror) and short-circulant pairs (d=1,2)
        # Number of kappa parameters ~ floor(log2 M), at least 1
        self.K_kappa = max(1, int(math.floor(math.log2(M))) if M > 1 else 1)
        self.k_pairs: List[Tuple[int, int]] = []
        for j in range(min(self.K_kappa, M // 2)):
            self.k_pairs.append((j, M - 1 - j))
        # Short circulant edges (open chain distances 1,2)
        circ_edges: Dict[int, List[Tuple[int, int]]] = {1: [], 2: []}
        for d in (1, 2):
            for p in range(M - d):
                circ_edges[d].append((p, p + d))
        self.circ_edges = circ_edges

        # Decide which blocks are active based on chain_score
        S = self.chain_score
        self.use_kspace_only = S >= self.tau_chain
        self.use_kspace_and_circ = (self.tau_low <= S < self.tau_chain)
        self.use_circ_only = (S < self.tau_low)

    def _build_param_layout(self) -> None:
        # Offsets for parameter vector
        self.param_offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        # FLO angles per (i,a)
        self.param_offsets["flo"] = (off, len(self.flo_edges))
        off += len(self.flo_edges)
        # XY layer 1 per (p,q)
        self.param_offsets["xy1"] = (off, len(self.xy_edges))
        off += len(self.xy_edges)
        # Pair-hopping layer 1: one angle per active bin (early)
        self.ph_bins_early_list = sorted(list(self.ph_bins_early.keys()))
        self.param_offsets["ph1"] = (off, len(self.ph_bins_early_list))
        off += len(self.ph_bins_early_list)
        # Jastrow per-orbital mu and nu (2M)
        self.param_offsets["mu"] = (off, self.M)
        off += self.M
        self.param_offsets["nu"] = (off, self.M)
        off += self.M
        # Exchange micro-layer: one angle per bin in D_ex
        self.ex_bins_list = sorted(list(self.ex_bins.keys()))
        self.param_offsets["exbin"] = (off, len(self.ex_bins_list))
        off += len(self.ex_bins_list)
        # XY layer 2
        self.param_offsets["xy2"] = (off, len(self.xy_edges))
        off += len(self.xy_edges)
        # k-hybrid: kappa (size K_kappa), gamma (size 2)
        self.param_offsets["kappa"] = (off, self.K_kappa)
        off += self.K_kappa
        self.param_offsets["gamma"] = (off, 2)
        off += 2
        # NN booster lambda
        self.param_offsets["nn"] = (off, 1)
        off += 1
        # Pair-hopping layer 2: one angle per available bin
        self.ph_bins_all_list = sorted(list(self.ph_bins_all.keys()))
        self.param_offsets["ph2"] = (off, len(self.ph_bins_all_list))
        off += len(self.ph_bins_all_list)

        self.n_params = off

    # ---------------------------- Gate application helpers ----------------------------
    def _apply_single_exc_pair(self, phi: float, p: int, q: int) -> None:
        # Spin-tied Givens (XY) between spatial orbitals p and q
        qa, qb = self._alpha(p), self._alpha(q)
        qma, qmb = self._beta(p), self._beta(q)
        qml.SingleExcitation(phi=phi, wires=[qa, qb])
        qml.SingleExcitation(phi=phi, wires=[qma, qmb])

    def _apply_double_exc_pair(self, phi: float, p: int, q: int) -> None:
        # Pair hopping between spatial orbitals p and q
        wires = [self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)]
        qml.DoubleExcitation(phi=phi, wires=wires)

    def _apply_jastrow_pair(self, mu_eff: float, nu_eff: float, p: int, q: int) -> None:
        # Low-rank, diagonal, Sz-preserving Jastrow compiled to ZZ terms.
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        # Density-like couplings across all spin combinations
        # Using IsingZZ(phi) = exp(-i phi/2 Z_i Z_j), numerical scale absorbed by trainable params.
        for (i, j) in ((pa, qa), (pb, qb), (pa, qb), (pb, qa)):
            qml.IsingZZ(phi=mu_eff, wires=[i, j])
        # Spin-resolved (n_{pα}-n_{pβ})(n_{qα}-n_{qβ}) ~ ZZ with signs
        qml.IsingZZ(phi=nu_eff, wires=[pa, qa])
        qml.IsingZZ(phi=nu_eff, wires=[pb, qb])
        qml.IsingZZ(phi=-nu_eff, wires=[pa, qb])
        qml.IsingZZ(phi=-nu_eff, wires=[pb, qa])

    def _apply_exchange_pair(self, chi: float, p: int, q: int) -> None:
        # SU(2)-inspired micro-layer using same-spin Heisenberg-like couplings
        # Approximate S·S over {pα,pβ,qα,qβ} by (XX+YY+ZZ) on same-spin pairs
        for (i, j) in ((self._alpha(p), self._alpha(q)), (self._beta(p), self._beta(q))):
            qml.IsingXX(phi=chi, wires=[i, j])
            qml.IsingYY(phi=chi, wires=[i, j])
            qml.IsingZZ(phi=chi, wires=[i, j])

    def _prepare_hf(self) -> None:
        # Prepare closed-shell HF in interleaved spin ordering
        bitstring = [0] * self.n_spin_orb
        # Fill first n_occ spatial orbitals with both spins (2 electrons per orbital)
        for p in range(self.n_occ):
            bitstring[self._alpha(p)] = 1
            bitstring[self._beta(p)] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_spin_orb)))

    # ---------------------------- Circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DB-lrJ+EXbin-2PH-kHybrid-NN ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Reference state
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
        off_nn, n_nn = self.param_offsets["nn"]
        off_ph2, n_ph2 = self.param_offsets["ph2"]

        # 1) U_FLO: screened occ-vir Givens (spin-tied)
        for idx, (i, a) in enumerate(self.flo_edges):
            phi = params[off_flo + idx]
            self._apply_single_exc_pair(phi=phi, p=i, q=a)

        # 2) U_XY^(1): screened XY (spin-tied)
        for idx, (p, q) in enumerate(self.xy_edges):
            phi = params[off_xy1 + idx]
            self._apply_single_exc_pair(phi=phi, p=p, q=q)

        # 3) U_pair^(1): early short-bin pair hopping (disjoint matching)
        for b_idx, d in enumerate(self.ph_bins_early_list):
            eta = params[off_ph1 + b_idx]
            for (p, q) in self.ph_bins_early[d]:
                self._apply_double_exc_pair(phi=eta, p=p, q=q)

        # 4) U_J^lr: low-rank, diagonal Jastrow (per-orbital mu, nu)
        # Angles are small; per-pair effective angle is (mu_p + mu_q) / absorbed scale
        mu = [params[off_mu + i] for i in range(n_mu)]
        nu = [params[off_nu + i] for i in range(n_nu)]
        for (p, q) in self.j_edges:
            mu_eff = mu[p] + mu[q]
            nu_eff = nu[p] + nu[q]
            self._apply_jastrow_pair(mu_eff=mu_eff, nu_eff=nu_eff, p=p, q=q)

        # 5) U_EX^bin: exchange micro-layer (distance-binned)
        for b_idx, d in enumerate(self.ex_bins_list):
            chi = params[off_ex + b_idx]
            for (p, q) in self.ex_bins[d]:
                self._apply_exchange_pair(chi=chi, p=p, q=q)

        # 6) U_XY^(2)
        for idx, (p, q) in enumerate(self.xy_edges):
            phi = params[off_xy2 + idx]
            self._apply_single_exc_pair(phi=phi, p=p, q=q)

        # 7) U_kHybrid: geometry-adaptive delocalizer
        # k-space block
        if not self.use_circ_only:
            for k in range(min(n_kap, len(self.k_pairs))):
                kap = params[off_kap + k]
                p, q = self.k_pairs[k]
                self._apply_single_exc_pair(phi=kap, p=p, q=q)
        # short circulant block
        if self.use_kspace_and_circ or self.use_circ_only:
            if n_gam >= 2:
                gamma1 = params[off_gam + 0]
                gamma2 = params[off_gam + 1]
            else:
                gamma1 = 0.0
                gamma2 = 0.0
            for (p, q) in self.circ_edges[1]:
                self._apply_single_exc_pair(phi=gamma1, p=p, q=q)
            for (p, q) in self.circ_edges[2]:
                self._apply_single_exc_pair(phi=gamma2, p=p, q=q)

        # 8) U_XY^NN: nearest-neighbor booster (two-color scheduling implicit by order)
        lam = params[off_nn]
        for p in range(self.M - 1):
            self._apply_single_exc_pair(phi=lam, p=p, q=p + 1)

        # 9) U_pair^(2): late pair hopping over all available bins
        for b_idx, d in enumerate(self.ph_bins_all_list):
            eta2 = params[off_ph2 + b_idx]
            for (p, q) in self.ph_bins_all[d]:
                self._apply_double_exc_pair(phi=eta2, p=p, q=q)
