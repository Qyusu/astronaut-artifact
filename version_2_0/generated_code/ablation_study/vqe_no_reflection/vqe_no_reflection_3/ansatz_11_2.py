from typing import cast, List, Tuple, Dict, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FermiGuardCKDSmallModeAnsatz(BaseVQEAnsatz):
    """FermiGuard-CKD-SmallMode: Strict fermionic compilation with dual seeds and small-system handling.

    - Spin-orbital order assumed: (1α,1β,2α,2β,...,Mα,Mβ)
    - Reference: Hartree–Fock |HF⟩ prepared by filling lowest N_e spin orbitals.
    - All off-diagonal mixings compiled via number-preserving fermionic templates.
    - Small-system mode (default when M<=4 or N_e<=4): single cluster, no inter-cluster connectors,
      boundary circulant reduced to global D={1}.

    Hyperparameters (safe defaults):
    - mapping: informational string ("bk"|"jw"|"parity"), compilation uses fermionic templates.
    - s_virtual: number of virtuals per occupied in FLO screening; default s = min(3, ceil(log2 M)).
    - delta_FLO: FLO screening window in virtuals (default 3).
    - delta_main: XY screening distance in real space (default 3).
    - delta_J: Jastrow interaction range (default 3).
    - tail_exchange_default: enable exchange micro-layer by default for non-small systems.
    - tail_pair_jastrow_default: enable pair-density Jastrow by default for non-small systems.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        mapping: str = "bk",
        s_virtual: Optional[int] = None,
        delta_FLO: int = 3,
        delta_main: int = 3,
        delta_J: int = 3,
        tail_exchange_default: bool = True,
        tail_pair_jastrow_default: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Counts from Hamiltonian (only via allowed methods)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        try:
            n_act_so = self.hamiltonian.get_active_spin_orbitals()
            if isinstance(n_act_so, int) and 0 < n_act_so <= n_spin_orb:
                n_spin_orb = n_act_so
        except Exception:
            pass
        self.n_spin_orbitals: int = n_spin_orb
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # Spatial orbitals M and spin-wire helpers
        self.M: int = max(1, self.n_spin_orbitals // 2)
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Occupied/virtual sets (restricted HF heuristic)
        n_occ_spatial = min(self.M, self.n_electrons // 2)
        self.occ_spatial: List[int] = list(range(n_occ_spatial))
        self.vir_spatial: List[int] = list(range(n_occ_spatial, self.M))

        # Mapping tag (not used directly; strict fermionic templates handle parity internally)
        self.mapping: str = mapping.lower().strip()

        # Screening defaults
        if s_virtual is None:
            self.s_virtual = max(1, min(3, int(math.ceil(math.log2(max(2, self.M))))))
        else:
            self.s_virtual = max(1, int(s_virtual))
        self.delta_FLO: int = max(1, int(delta_FLO))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_J: int = max(1, int(delta_J))

        # Small-system mode
        self.small_mode: bool = (self.M <= 4) or (self.n_electrons <= 4)

        # Build operator graphs (geometry-agnostic heuristics respecting safety rules)
        self.E_FLO: List[Tuple[int, int]] = self._build_flo_pairs()
        self.O_star: List[Tuple[int, int]] = self._build_xy_pairs()

        # Conditional seed2 trigger
        self.include_seed2: bool = (len(self.E_FLO) < self.M) and (len(self.O_star) < self.M)

        # Early pair-hopping bins (always include distance 1 if possible)
        self.pair_short_bins: List[int] = [1] if self.M >= 2 else []

        # k-Cluster shared |k| classes approximated by real-space chord distances
        if self.small_mode:
            self.K_dists: List[int] = [1] if self.M >= 2 else []
            self.boundary_chords: List[int] = [1] if self.M >= 2 else []  # global D={1}
        else:
            dists = []
            if self.M >= 2:
                dists.append(1)
            if self.M >= 3:
                dists.append(2)
            self.K_dists = dists
            self.boundary_chords = [d for d in (1, 2) if d < self.M]

        # Inter-cluster connectors (omitted in small mode)
        if self.small_mode:
            self.connectors_bin1: List[Tuple[int, int]] = []
            self.connectors_bin2: List[Tuple[int, int]] = []
        else:
            self.connectors_bin1 = self._build_connectors(bin_id=1)
            self.connectors_bin2 = self._build_connectors(bin_id=2)

        # Tail gating defaults (gradient-gated in principle; here size-based defaults)
        if self.small_mode:
            self.include_tail_exchange: bool = False
            self.D_pd: List[int] = []
            self.include_tail_pair_jastrow: bool = False
        else:
            self.include_tail_exchange = bool(tail_exchange_default)
            self.D_pd = [1, 2] if self.M >= 3 else ([1] if self.M >= 2 else [])
            self.include_tail_pair_jastrow = bool(tail_pair_jastrow_default) and (len(self.D_pd) > 0)

        # Cache pairs by distance
        self.pairs_by_distance: Dict[int, List[Tuple[int, int]]] = {
            d: [(p, p + d) for p in range(self.M - d)] for d in range(1, self.M)
        }

        # Parameter accounting (flat vector)
        n_FLO = len(self.E_FLO)
        n_seed1 = 1 if self.M >= 2 else 0
        n_XY1 = len(self.O_star)
        n_seed2 = 1 if (self.include_seed2 and self.M >= 2) else 0
        n_pair1 = len(self.pair_short_bins)
        n_mu = self.M
        n_nu = self.M
        n_XY2 = len(self.O_star)
        n_kappa = len(self.K_dists)
        n_eta_k = len(self.K_dists)
        n_gamma = len(self.boundary_chords)
        n_xc = (0 if self.small_mode else ((1 if len(self.connectors_bin1) > 0 else 0) + (1 if len(self.connectors_bin2) > 0 else 0)))
        n_xy_nn = 1 if self.M >= 2 else 0
        n_chi = 1 if self.include_tail_exchange else 0
        n_xi = len(self.D_pd) if self.include_tail_pair_jastrow else 0
        n_pair2 = len(self.D_pd)

        # Slices
        idx = 0
        self.slices: Dict[str, slice] = {}
        self.slices["FLO"] = slice(idx, idx + n_FLO); idx += n_FLO
        self.slices["seed1"] = slice(idx, idx + n_seed1); idx += n_seed1
        self.slices["XY1"] = slice(idx, idx + n_XY1); idx += n_XY1
        self.slices["seed2"] = slice(idx, idx + n_seed2); idx += n_seed2
        self.slices["pair1"] = slice(idx, idx + n_pair1); idx += n_pair1
        self.slices["mu"] = slice(idx, idx + n_mu); idx += n_mu
        self.slices["nu"] = slice(idx, idx + n_nu); idx += n_nu
        self.slices["XY2"] = slice(idx, idx + n_XY2); idx += n_XY2
        self.slices["kappa"] = slice(idx, idx + n_kappa); idx += n_kappa
        self.slices["eta_k"] = slice(idx, idx + n_eta_k); idx += n_eta_k
        self.slices["gamma"] = slice(idx, idx + n_gamma); idx += n_gamma
        self.slices["xc"] = slice(idx, idx + n_xc); idx += n_xc
        self.slices["xy_nn"] = slice(idx, idx + n_xy_nn); idx += n_xy_nn
        self.slices["chi"] = slice(idx, idx + n_chi); idx += n_chi
        self.slices["xi"] = slice(idx, idx + n_xi); idx += n_xi
        self.slices["pair2"] = slice(idx, idx + n_pair2); idx += n_pair2

        self.n_params: int = idx

    # ------------------------
    # Builders
    # ------------------------
    def _build_flo_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if len(self.occ_spatial) == 0 or len(self.vir_spatial) == 0:
            return pairs
        cand_virtuals = self.vir_spatial[: self.delta_FLO]
        if not cand_virtuals:
            return pairs
        for i_idx, i in enumerate(self.occ_spatial):
            for k in range(self.s_virtual):
                a = cand_virtuals[(i_idx + k) % len(cand_virtuals)]
                if a > i:
                    pairs.append((i, a))
        if len(pairs) == 0 and len(self.vir_spatial) > 0:
            a0 = self.vir_spatial[0]
            for i in self.occ_spatial:
                if a0 > i:
                    pairs.append((i, a0))
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for p in pairs:
            if p not in seen:
                uniq.append(p)
                seen.add(p)
        return uniq

    def _build_xy_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        max_d = min(self.delta_main, max(1, self.M - 1))
        for d in range(1, max_d + 1):
            for p in range(self.M - d):
                pairs.append((p, p + d))
        if len(pairs) < 2 and self.M >= 2:
            ring = [(p, p + 1) for p in range(self.M - 1)]
            exist = set(pairs)
            for e in ring:
                if e not in exist:
                    pairs.append(e)
        return pairs

    def _build_connectors(self, bin_id: int) -> List[Tuple[int, int]]:
        if self.M < 4:
            return []
        pairs: List[Tuple[int, int]] = []
        if bin_id == 1:
            L = max(2, self.M // 3)
        else:
            L = max(3, self.M // 2)
        for start in range(0, min(2, self.M - L)):
            p, q = start, start + L
            if q < self.M:
                pairs.append((p, q))
        return pairs

    # ------------------------
    # Gate helpers
    # ------------------------
    def _wires_interval(self, w1: int, w2: int) -> List[int]:
        a, b = (w1, w2) if w1 <= w2 else (w2, w1)
        return list(range(a, b + 1))

    def _apply_single_excitation_pair(self, theta: float, p: int, q: int) -> None:
        # alpha
        wa = self._wires_interval(self.alpha(p), self.alpha(q))
        qml.FermionicSingleExcitation(weight=theta, wires=wa)
        # beta
        wb = self._wires_interval(self.beta(p), self.beta(q))
        qml.FermionicSingleExcitation(weight=theta, wires=wb)

    def _apply_nn_seed(self, theta: float) -> None:
        if self.M < 2:
            return
        for offset in (0, 1):
            for p in range(offset, self.M - 1, 2):
                self._apply_single_excitation_pair(theta=theta, p=p, q=p + 1)

    def _apply_pair_hopping_bin(self, theta: float, d: int) -> None:
        if d <= 0 or self.M <= d:
            return
        for p in range(self.M - d):
            q = p + d
            wires1 = [self.alpha(q), self.beta(q)]
            wires2 = [self.alpha(p), self.beta(p)]
            qml.FermionicDoubleExcitation(weight=theta, wires1=wires1, wires2=wires2)

    def _apply_number_jastrow(self, mu_params: List[float], nu_params: List[float]) -> None:
        if self.M < 2:
            return
        max_d = min(self.delta_J, max(1, self.M - 1))
        for d in range(1, max_d + 1):
            for p in range(self.M - d):
                q = p + d
                mu_pq = -(mu_params[p] + mu_params[q])
                nu_pq = -(nu_params[p] + nu_params[q])
                # Number Jastrow: ZZ on all spin combinations (diagonal)
                for a_w in (self.alpha(p), self.beta(p)):
                    for b_w in (self.alpha(q), self.beta(q)):
                        qml.IsingZZ(phi=mu_pq, wires=(a_w, b_w))
                # Spin Jastrow: (n_{pα}-n_{pβ})(n_{qα}-n_{qβ}) via ZZ with signs
                qml.IsingZZ(phi=nu_pq, wires=(self.alpha(p), self.alpha(q)))
                qml.IsingZZ(phi=nu_pq, wires=(self.beta(p), self.beta(q)))
                qml.IsingZZ(phi=-nu_pq, wires=(self.alpha(p), self.beta(q)))
                qml.IsingZZ(phi=-nu_pq, wires=(self.beta(p), self.alpha(q)))

    def _apply_boundary_circulant(self, gammas: List[float]) -> None:
        # boundary_chords ordered; in small mode typically [1]
        for d, gamma in zip(self.boundary_chords, gammas):
            if gamma is None:
                continue
            for p in range(self.M - d):
                self._apply_single_excitation_pair(theta=gamma, p=p, q=p + d)

    def _apply_connectors(self, lambdas: List[float]) -> None:
        idx = 0
        if len(self.connectors_bin1) > 0:
            lam = lambdas[idx]; idx += 1
            for (p, q) in self.connectors_bin1:
                self._apply_single_excitation_pair(theta=lam, p=p, q=q)
        if len(self.connectors_bin2) > 0:
            lam = lambdas[idx]; idx += 1
            for (p, q) in self.connectors_bin2:
                self._apply_single_excitation_pair(theta=lam, p=p, q=q)

    # ------------------------
    # Circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the FermiGuard-CKD-SmallMode ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length n_params.
        """
        # Prepare Hartree–Fock state: occupy lowest n_electrons spin orbitals
        n_fill = min(self.n_electrons, self.n_spin_orbitals)
        for w in range(n_fill):
            qml.PauliX(wires=w)

        # Unpack slices
        s_FLO = self.slices["FLO"]
        s_seed1 = self.slices["seed1"]
        s_XY1 = self.slices["XY1"]
        s_seed2 = self.slices["seed2"]
        s_pair1 = self.slices["pair1"]
        s_mu = self.slices["mu"]
        s_nu = self.slices["nu"]
        s_XY2 = self.slices["XY2"]
        s_kappa = self.slices["kappa"]
        s_eta_k = self.slices["eta_k"]
        s_gamma = self.slices["gamma"]
        s_xc = self.slices["xc"]
        s_xy_nn = self.slices["xy_nn"]
        s_chi = self.slices["chi"]
        s_xi = self.slices["xi"]
        s_pair2 = self.slices["pair2"]

        # 1) U_FLO
        for k, (i, a) in enumerate(self.E_FLO):
            theta = params[s_FLO][k]
            self._apply_single_excitation_pair(theta=theta, p=i, q=a)

        # 2) U_XY^seed1
        if s_seed1.stop - s_seed1.start == 1:
            lam_seed = params[s_seed1][0]
            self._apply_nn_seed(theta=lam_seed)

        # 3) U_XY^(1)
        for k, (p, q) in enumerate(self.O_star):
            theta = params[s_XY1][k]
            self._apply_single_excitation_pair(theta=theta, p=p, q=q)

        # 4) U_XY^seed2 (conditional)
        if s_seed2.stop - s_seed2.start == 1:
            lam_seed2 = params[s_seed2][0]
            self._apply_nn_seed(theta=lam_seed2)

        # 5) U_pair^(1)
        for j, d in enumerate(self.pair_short_bins):
            eta_d = params[s_pair1][j]
            self._apply_pair_hopping_bin(theta=eta_d, d=d)

        # 6) U_J^lr(μ,ν)
        mu_params = [params[s_mu][p] for p in range(self.M)]
        nu_params = [params[s_nu][p] for p in range(self.M)]
        self._apply_number_jastrow(mu_params=mu_params, nu_params=nu_params)

        # 7) U_XY^(2)
        for k, (p, q) in enumerate(self.O_star):
            theta2 = params[s_XY2][k]
            self._apply_single_excitation_pair(theta=theta2, p=p, q=q)

        # 8) U_k^Cluster (shared-k delocalizer) + boundary/global circulant
        for j, d in enumerate(self.K_dists):
            kappa_d = params[s_kappa][j]
            for p in range(self.M - d):
                self._apply_single_excitation_pair(theta=kappa_d, p=p, q=p + d)
        for j, d in enumerate(self.K_dists):
            eta_kd = params[s_eta_k][j]
            self._apply_pair_hopping_bin(theta=eta_kd, d=d)
        if len(self.boundary_chords) > 0:
            gammas = [params[s_gamma][j] for j in range(len(self.boundary_chords))]
            self._apply_boundary_circulant(gammas=gammas)

        # 9) U_XY^xc (omitted in small mode by construction)
        if s_xc.stop - s_xc.start > 0:
            lambdas = [params[s_xc][j] for j in range(s_xc.stop - s_xc.start)]
            self._apply_connectors(lambdas=lambdas)

        # 10) U_XY^NN
        if s_xy_nn.stop - s_xy_nn.start == 1:
            lam_nn = params[s_xy_nn][0]
            self._apply_nn_seed(theta=lam_nn)

        # 11) Tail diagonals (gated by defaults/size)
        # 11a) Exchange micro-layer: opposite-spin within the same spatial orbital
        if s_chi.stop - s_chi.start == 1:
            chi = params[s_chi][0]
            for p in range(self.M):
                w = self._wires_interval(self.alpha(p), self.beta(p))
                qml.FermionicSingleExcitation(weight=chi, wires=w)
        # 11b) Pair-density Jastrow tail via MultiRZ on ZZZZ proxy
        if s_xi.stop - s_xi.start > 0 and len(self.D_pd) > 0:
            for j, d in enumerate(self.D_pd):
                xi_d = params[s_xi][j]
                if d <= 0 or self.M <= d:
                    continue
                for p in range(self.M - d):
                    q = p + d
                    wires = [self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)]
                    qml.MultiRZ(theta=xi_d, wires=wires)

        # 12) U_pair^(2)
        if s_pair2.stop - s_pair2.start > 0 and len(self.D_pd) > 0:
            for j, d in enumerate(self.D_pd):
                eta2_d = params[s_pair2][j]
                self._apply_pair_hopping_bin(theta=eta2_d, d=d)
