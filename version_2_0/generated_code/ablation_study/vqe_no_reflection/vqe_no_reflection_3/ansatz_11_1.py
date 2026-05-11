from typing import cast, List, Tuple, Dict, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FermiGuardCKDAnsatz(BaseVQEAnsatz):
    """FermiGuard-CKD: Number-Preserving Shared-k Cluster Delocalizer with Dual NN-XY Seeds

    This implementation follows the design principles in the provided idea while ensuring
    number-preserving fermionic compilation for all off-diagonal mixings using PennyLane's
    fermionic templates. The ansatz is geometry-agnostic and independent of the number of
    qubits, with O(M) parameters plus a small number of shared parameters, where M is the
    number of spatial orbitals (M = n_qubits/2).

    Notes
    - Spin-orbital order: (1α, 1β, 2α, 2β, ..., Mα, Mβ)
    - Reference state: Hartree–Fock |HF⟩ constructed by setting the lowest N_e spin orbitals
      occupied in the computational basis.
    - Off-diagonal operations (FLO/XY/seed/k/xc/NN) are compiled as fermionic single/double
      excitations to preserve particle number and parity strings implicitly.
    - Diagonal Jastrow layers are implemented via ZZ/ZZ...Z exponentials using IsingZZ and
      MultiRZ, which are diagonal and number-conserving.

    Hyperparameters (with safe, accuracy-oriented defaults):
    - mapping: str = "bk" (currently informational; compilation is mapping-agnostic via templates)
    - s_virtual: Optional[int] = None  -> s = min(3, ceil(log2 M))
    - delta_FLO: int = 3
    - delta_main: int = 3
    - delta_J: int = 3
    - include_tail_exchange_default: bool = True (enabled for M >= 4 else skipped)
    - include_tail_pair_jastrow_default: bool = True (enabled for M >= 4 else use {1} only)

    Parameter layout (total n_params computed in __init__):
    1) FLO ϑ_{ia}: per screened (i -> a) pair (spin-tied)
    2) λ_seed: mandatory NN-XY seed (shared)
    3) θ_{pq}^{(1)}: screened XY layer 1 (spin-tied per pair)
    4) λ_seed2: conditional seed2 (shared; included if |E_FLO| < M and |O*| < M)
    5) η_d^{(1)}: early thin pair-hopping by short bins (default d={1}, shared per d)
    6) μ_p (p in spatial orbitals): site Jastrow parameters (number Jastrow)
    7) ν_p (p in spatial orbitals): site spin-Jastrow parameters (spin-density Jastrow)
    8) θ_{pq}^{(2)}: screened XY layer 2
    9) κ_d: shared-k XY angles for distances d in Klist (default d in {1,2} present)
    10) η_k[d]: shared-k pair-hopping for same Klist
    11) γ1, γ2: boundary circulant angles for chords d=1,2 that exist
    12) λ_xc^{(1)}, λ_xc^{(2)}: inter-"cluster" (long connectors) shared angles per length bin
    13) λ: late NN-XY booster (shared)
    14) χ: exchange micro-layer (gated-in; default on for M>=4)
    15) ξ_d: pair-density Jastrow tail for d in D_pd (default {1,2} if M>=4 else {1})
    16) η_d^{(2)}: late pair-hopping shared per d in D_pd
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
        include_tail_exchange_default: bool = True,
        include_tail_pair_jastrow_default: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core counts
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        # Prefer active spin orbitals if available and consistent
        try:
            n_act_so = self.hamiltonian.get_active_spin_orbitals()
            if isinstance(n_act_so, int) and 0 < n_act_so <= self.n_qubits:
                self.n_spin_orbitals = n_act_so
        except Exception:
            pass

        self.n_electrons: int = self.hamiltonian.get_electrons()

        # Spatial orbitals
        self.M: int = max(1, self.n_spin_orbitals // 2)
        self.mapping: str = mapping.lower().strip()

        # Spin index helpers
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Occupied/virtual heuristic from electron count
        n_alpha_occ = self.n_electrons // 2 + (self.n_electrons % 2)
        n_beta_occ = self.n_electrons // 2
        # Use paired occupied spatial orbitals (restricted HF heuristic)
        self.n_occ_spatial = min(self.M, self.n_electrons // 2)
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.vir_spatial: List[int] = list(range(self.n_occ_spatial, self.M))

        # Screening defaults
        if s_virtual is None:
            self.s_virtual = max(1, min(3, int(math.ceil(math.log2(max(2, self.M))))))
        else:
            self.s_virtual = max(1, s_virtual)
        self.delta_FLO: int = max(1, int(delta_FLO))
        self.delta_main: int = max(1, int(delta_main))
        self.delta_J: int = max(1, int(delta_J))

        # Safety-tail defaults
        self.include_tail_exchange_default = bool(include_tail_exchange_default)
        self.include_tail_pair_jastrow_default = bool(
            include_tail_pair_jastrow_default
        )

        # Build operator graphs (geometry-agnostic heuristics)
        self.E_FLO: List[Tuple[int, int]] = self._build_flo_pairs()
        self.O_star: List[Tuple[int, int]] = self._build_xy_pairs()
        # Conditional seed2 trigger
        self.include_seed2: bool = (
            (len(self.E_FLO) < self.M) and (len(self.O_star) < self.M)
        )

        # Early pair-hopping short bins (default {1})
        self.pair_short_bins: List[int] = [1] if self.M >= 2 else []

        # k-Cluster shared distances (use small set; O(log M) suggested; here {1,2} if exist)
        self.K_dists: List[int] = []
        if self.M >= 2:
            self.K_dists.append(1)
        if self.M >= 3:
            self.K_dists.append(2)

        # Boundary circulant chords available
        self.boundary_chords: List[int] = [d for d in (1, 2) if d < self.M]

        # Inter-"cluster" connectors (two bins by length; max 2 per bin)
        self.connectors_bin1: List[Tuple[int, int]] = self._build_connectors(bin_id=1)
        self.connectors_bin2: List[Tuple[int, int]] = self._build_connectors(bin_id=2)

        # Tail gating defaults based on size
        self.include_tail_exchange: bool = self.include_tail_exchange_default and (self.M >= 4)
        self.D_pd: List[int] = [1, 2] if self.M >= 4 else ([1] if self.M >= 2 else [])
        self.include_tail_pair_jastrow: bool = self.include_tail_pair_jastrow_default and (
            len(self.D_pd) > 0
        )

        # Precompute pair lists by distance for re-use
        self.pairs_by_distance: Dict[int, List[Tuple[int, int]]] = {
            d: [(p, p + d) for p in range(self.M - d)] for d in range(1, self.M)
        }

        # Parameter accounting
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
        n_xc = (1 if len(self.connectors_bin1) > 0 else 0) + (1 if len(self.connectors_bin2) > 0 else 0)
        n_xy_nn = 1 if self.M >= 2 else 0
        n_chi = 1 if self.include_tail_exchange else 0
        n_xi = len(self.D_pd) if self.include_tail_pair_jastrow else 0
        n_pair2 = len(self.D_pd)

        # Save layout slices for clarity/debug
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
    # Helper builders
    # ------------------------
    def _build_flo_pairs(self) -> List[Tuple[int, int]]:
        """Heuristic E_FLO: for each occupied spatial i, choose up to s_virtual virtuals
        among the first delta_FLO orbitals above the HOMO, cycling by i to diversify.
        """
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial <= 0 or len(self.vir_spatial) == 0:
            return pairs
        cand_virtuals = self.vir_spatial[: self.delta_FLO]
        if not cand_virtuals:
            return pairs
        for i_idx, i in enumerate(self.occ_spatial):
            for k in range(self.s_virtual):
                a = cand_virtuals[(i_idx + k) % len(cand_virtuals)]
                if a > i:  # keep excitation direction sensible
                    pairs.append((i, a))
        # Safety fallback: at least one per occupied if possible
        if len(pairs) == 0 and len(self.vir_spatial) > 0:
            a0 = self.vir_spatial[0]
            for i in self.occ_spatial:
                if a0 > i:
                    pairs.append((i, a0))
        # Deduplicate while preserving order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        return uniq

    def _build_xy_pairs(self) -> List[Tuple[int, int]]:
        """Heuristic O*: screened spin-paired XY pairs up to distance delta_main."""
        pairs: List[Tuple[int, int]] = []
        for d in range(1, min(self.delta_main, max(1, self.M - 1)) + 1):
            for p in range(self.M - d):
                pairs.append((p, p + d))
        # Safety: ensure ring coverage if sparse
        if len(pairs) < 2 and self.M >= 2:
            ring = [(p, p + 1) for p in range(self.M - 1)]
            # merge
            existing = set(pairs)
            for e in ring:
                if e not in existing:
                    pairs.append(e)
        return pairs

    def _build_connectors(self, bin_id: int) -> List[Tuple[int, int]]:
        """Build up to two long-range connectors per bin (bin by approximate length)."""
        if self.M < 4:
            return []
        pairs: List[Tuple[int, int]] = []
        if bin_id == 1:
            L = max(2, self.M // 3)
        else:
            L = max(3, self.M // 2)
        for start in range(0, min(2, self.M - L)):
            p, q = start, start + L
            if p < q < self.M:
                pairs.append((p, q))
        return pairs

    # ------------------------
    # Gate application helpers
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
        # Sparse long-range selection up to delta_J
        max_d = min(self.delta_J, max(1, self.M - 1))
        for d in range(1, max_d + 1):
            for p in range(self.M - d):
                q = p + d
                mu_pq = -(mu_params[p] + mu_params[q])
                nu_pq = -(nu_params[p] + nu_params[q])
                # Number Jastrow: add ZZ on all spin combinations (diagonal entangler)
                for a_w in (self.alpha(p), self.beta(p)):
                    for b_w in (self.alpha(q), self.beta(q)):
                        qml.IsingZZ(phi=mu_pq, wires=(a_w, b_w))
                # Spin Jastrow: (n_{pα}-n_{pβ})(n_{qα}-n_{qβ})
                # Implement with ZZ terms, opposite signs for cross terms
                qml.IsingZZ(phi=nu_pq, wires=(self.alpha(p), self.alpha(q)))
                qml.IsingZZ(phi=nu_pq, wires=(self.beta(p), self.beta(q)))
                qml.IsingZZ(phi=-nu_pq, wires=(self.alpha(p), self.beta(q)))
                qml.IsingZZ(phi=-nu_pq, wires=(self.beta(p), self.alpha(q)))

    def _apply_boundary_circulant(self, gammas: List[float]) -> None:
        # chords are in self.boundary_chords (subset of {1,2}); gammas ordered accordingly
        for d, gamma in zip(self.boundary_chords, gammas):
            if gamma is None:
                continue
            for p in range(self.M - d):
                q = p + d
                self._apply_single_excitation_pair(theta=gamma, p=p, q=q)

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
    # Main circuit
    # ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the FermiGuard-CKD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length n_params.
                Do not reassign or modify 'params'. Access elements by index only.
        """
        # Prepare Hartree–Fock |HF> by occupying the lowest n_electrons spin orbitals
        occ_spin_orbs = list(range(min(self.n_electrons, self.n_spin_orbitals)))
        for w in occ_spin_orbs:
            qml.PauliX(wires=w)

        # Parameter unpacking via precomputed slices
        # FLO
        s_FLO = self.slices["FLO"]
        # seed1
        s_seed1 = self.slices["seed1"]
        # XY1
        s_XY1 = self.slices["XY1"]
        # seed2
        s_seed2 = self.slices["seed2"]
        # pair1 bins
        s_pair1 = self.slices["pair1"]
        # Jastrow site params
        s_mu = self.slices["mu"]
        s_nu = self.slices["nu"]
        # XY2
        s_XY2 = self.slices["XY2"]
        # kappa, eta_k, gamma
        s_kappa = self.slices["kappa"]
        s_eta_k = self.slices["eta_k"]
        s_gamma = self.slices["gamma"]
        # xc connectors
        s_xc = self.slices["xc"]
        # late NN
        s_xy_nn = self.slices["xy_nn"]
        # tail exch, pair jastrow, pair2
        s_chi = self.slices["chi"]
        s_xi = self.slices["xi"]
        s_pair2 = self.slices["pair2"]

        # 1) U_FLO: screened occ->vir fermionic Givens (spin tied)
        for k, (i, a) in enumerate(self.E_FLO):
            theta = params[s_FLO][k]
            self._apply_single_excitation_pair(theta=theta, p=i, q=a)

        # 2) U_XY^seed1: mandatory NN-XY seed (two-color)
        if s_seed1.stop - s_seed1.start == 1:
            lam_seed = params[s_seed1][0]
            self._apply_nn_seed(theta=lam_seed)

        # 3) U_XY^(1): screened spin-paired XY on O*
        for k, (p, q) in enumerate(self.O_star):
            theta = params[s_XY1][k]
            self._apply_single_excitation_pair(theta=theta, p=p, q=q)

        # 4) U_XY^seed2: conditional NN-XY seed
        if s_seed2.stop - s_seed2.start == 1:
            lam_seed2 = params[s_seed2][0]
            self._apply_nn_seed(theta=lam_seed2)

        # 5) U_pair^(1): early thin singlet pair-hopping on short bins (shared per d)
        for j, d in enumerate(self.pair_short_bins):
            eta_d = params[s_pair1][j]
            self._apply_pair_hopping_bin(theta=eta_d, d=d)

        # 6) U_J^lr(μ,ν): sparse low-rank spin-resolved Jastrow
        mu_params = [params[s_mu][p] for p in range(self.M)]
        nu_params = [params[s_nu][p] for p in range(self.M)]
        if self.M >= 2:
            self._apply_number_jastrow(mu_params=mu_params, nu_params=nu_params)

        # 7) U_XY^(2): second screened XY layer
        for k, (p, q) in enumerate(self.O_star):
            theta2 = params[s_XY2][k]
            self._apply_single_excitation_pair(theta=theta2, p=p, q=q)

        # 8) U_k^Cluster(κ, η_k, γ): shared distances and boundary circulant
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

        # 9) U_XY^xc: inter-connector XY (two bins, shared per bin)
        if s_xc.stop - s_xc.start > 0:
            lambdas = [params[s_xc][j] for j in range(s_xc.stop - s_xc.start)]
            self._apply_connectors(lambdas=lambdas)

        # 10) U_XY^NN: late NN-XY booster
        if s_xy_nn.stop - s_xy_nn.start == 1:
            lam_nn = params[s_xy_nn][0]
            self._apply_nn_seed(theta=lam_nn)

        # 11) Tail diagonals (screening-gated)
        # 11a) U_EX^bin(χ): opposite-spin exchange micro-layer within each spatial orbital
        if s_chi.stop - s_chi.start == 1:
            chi = params[s_chi][0]
            for p in range(self.M):
                # exchange between (pα, pβ) as a fermionic single excitation across spins
                w = self._wires_interval(self.alpha(p), self.beta(p))
                qml.FermionicSingleExcitation(weight=chi, wires=w)

        # 11b) U_J^pair,tail(ξ_d): pair-density Jastrow via 4-body MultiRZ (one shared per d)
        if s_xi.stop - s_xi.start > 0 and len(self.D_pd) > 0:
            for j, d in enumerate(self.D_pd):
                xi_d = params[s_xi][j]
                if d <= 0 or self.M <= d:
                    continue
                for p in range(self.M - d):
                    q = p + d
                    wires = [self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)]
                    # approximate pair-density phase via ZZZZ term
                    qml.MultiRZ(theta=xi_d, wires=wires)

        # 12) U_pair^(2)(η_d^{(2)}): late pair-hopping consolidated
        if s_pair2.stop - s_pair2.start > 0 and len(self.D_pd) > 0:
            for j, d in enumerate(self.D_pd):
                eta2_d = params[s_pair2][j]
                self._apply_pair_hopping_bin(theta=eta2_d, d=d)
