from typing import cast, Iterable, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from pennylane import numpy as qnp


class PDUO_SymSU2_2L_Shared_HeisJ_Adapt_SenEscape_LowRank(BaseVQEAnsatz):
    """P-DUO-SymSU2-2L-Shared+HeisJ-AdaptScreen+SenEscape+LowRankUntie ansatz.

    Components (spin-paired ordering: pα=2p, pβ=2p+1):
      - Dyadic pair-exchange prelayer: shared by distance d (individual κ_d or exp-decay κ0,γ)
      - OV-first symmetric SU(2) layer with untied (α_{pq}^{(1)}, β_{pq}^{(1)})
      - Layer-shared SU(2) layer with distance bases A_d,B_d and low-rank corrections
      - SU(2)-preserving (Heisenberg-like) Jastrow over spatial pairs by distance
      - Optional seniority-escape singles (spin-adapted), off by default
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        # Dyadic distance control
        dyadic_cap: int = 4,
        # Prelayer controls
        include_prelayer: bool = True,
        prelayer_use_exp_decay: bool = True,
        pre_kappa0_init: float = 0.12,
        pre_gamma_init: float = 0.7,
        pre_eps_gate: float = 1e-3,
        # OV-first layer
        include_ov_su2: bool = True,
        # Second SU(2) layer (distance-binned + low-rank)
        include_distance_su2: bool = True,
        lr_rank_alpha: int = 1,
        lr_rank_beta: int = 1,
        lr_scale_pair: float = 1.0,
        lr_scale_imbalance: float = 1.0,
        param_cap_factor: int = 6,  # P_max = param_cap_factor * M
        # Jastrow (Heisenberg-like) controls
        include_jastrow: bool = True,
        jastrow_dyadic_cap: int = 2,
        # Seniority-escape singles (off by default)
        enable_seniority_escape: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes (only via allowed methods)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        so_total = int(self.hamiltonian.get_spin_orbitals())
        try:
            so_active = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            so_active = 0
        so_used = so_active if so_active and so_active <= self.n_qubits else so_total
        self.M = max(1, min(self.n_qubits // 2, so_used // 2))

        nelec_total = int(self.hamiltonian.get_electrons())
        try:
            nelec_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec_active = 0
        self.nelec = nelec_active if nelec_active > 0 else nelec_total
        self.n_occ_pairs = max(0, min(self.M, self.nelec // 2))

        # Hyperparameters
        self.dyadic_cap = max(1, int(dyadic_cap))
        self.include_prelayer = bool(include_prelayer)
        self.prelayer_use_exp_decay = bool(prelayer_use_exp_decay)
        self.pre_kappa0_init = float(pre_kappa0_init)
        self.pre_gamma_init = float(pre_gamma_init)
        self.pre_eps_gate = float(pre_eps_gate)

        self.include_ov_su2 = bool(include_ov_su2)
        self.include_distance_su2 = bool(include_distance_su2)

        self.lr_rank_alpha_req = max(0, int(lr_rank_alpha))
        self.lr_rank_beta_req = max(0, int(lr_rank_beta))
        self.lr_scale_pair = float(lr_scale_pair)
        self.lr_scale_imbalance = float(lr_scale_imbalance)
        self.param_cap_factor = max(1, int(param_cap_factor))

        self.include_jastrow = bool(include_jastrow)
        self.jastrow_dyadic_cap = max(1, int(jastrow_dyadic_cap))

        self.enable_seniority_escape = bool(enable_seniority_escape)

        # Distance sets (dyadic)
        self.D_pre: List[int] = []
        d = 1
        while d <= min(self.dyadic_cap, max(1, self.M - 1)):
            self.D_pre.append(d)
            d *= 2
        self.D_su2: List[int] = list(self.D_pre)

        self.D_j: List[int] = []
        dj = 1
        while dj <= min(self.jastrow_dyadic_cap, max(1, self.M - 1)):
            self.D_j.append(dj)
            dj *= 2

        # OV pairs: map each occupied to nearest virtual deterministically
        self.OV_pairs: List[Tuple[int, int]] = []
        virt_start = self.n_occ_pairs
        for p in range(self.n_occ_pairs):
            q = virt_start + p
            if q >= self.M:
                q = max(virt_start, p + 1)
            if q < self.M and p < q:
                self.OV_pairs.append((p, q))
        self.OV_pairs = list(dict.fromkeys(self.OV_pairs))

        # Distance-binned pair sets for second SU(2)
        self.O2_pairs: dict[int, List[Tuple[int, int]]] = {}
        for dist in self.D_su2:
            pairs_d: List[Tuple[int, int]] = []
            for p in range(max(0, self.M - dist)):
                q = p + dist
                if q < self.M:
                    pairs_d.append((p, q))
            self.O2_pairs[dist] = pairs_d

        # Seniority-escape singles selection (spatial i->a), limited and deterministic
        self.S_singles: List[Tuple[int, int]] = []
        if self.enable_seniority_escape:
            k_target = min(10, max(1, math.ceil(0.03 * self.M)))
            candidates: List[Tuple[int, int, int]] = []  # (distance, i, a)
            for i in range(self.n_occ_pairs):
                for a in range(self.n_occ_pairs, self.M):
                    dist = abs(a - i)
                    if dist > 0:
                        candidates.append((dist, i, a))
            candidates.sort(key=lambda t: (t[0], t[1], t[2]))
            for _, i, a in candidates[:k_target]:
                self.S_singles.append((i, a))

        # Enforce parameter-cap to choose effective low-rank orders
        P_max = self.param_cap_factor * self.M
        base_params_est = 0
        if self.include_prelayer and len(self.D_pre) > 0:
            base_params_est += 2 if (self.prelayer_use_exp_decay and len(self.D_pre) > 3) else len(self.D_pre)
        if self.include_ov_su2:
            base_params_est += 2 * len(self.OV_pairs)
        if self.include_distance_su2:
            base_params_est += 2 * len(self.D_su2)
        if self.include_jastrow:
            base_params_est += len(self.D_j)
        base_params_est += len(self.S_singles)

        # Available budget for low-rank params
        budget_for_lr = max(0, P_max - base_params_est)
        # Each rank adds 2*M (u,v) for alpha and 2*M for beta => 4*M per rank if both used
        r_alpha_eff = min(self.lr_rank_alpha_req, budget_for_lr // (2 * self.M)) if self.include_distance_su2 else 0
        budget_for_lr -= r_alpha_eff * 2 * self.M
        r_beta_eff = min(self.lr_rank_beta_req, budget_for_lr // (2 * self.M)) if self.include_distance_su2 else 0
        self.lr_rank_alpha = r_alpha_eff
        self.lr_rank_beta = r_beta_eff

        # Count parameters and store layout sizes
        n_params = 0
        # Prelayer
        self._pre_exp_mode = False
        if self.include_prelayer and len(self.D_pre) > 0:
            if self.prelayer_use_exp_decay and len(self.D_pre) > 3:
                self._pre_exp_mode = True
                self._idx_pre = (n_params, 2)
                n_params += 2
            else:
                self._idx_pre = (n_params, len(self.D_pre))
                n_params += len(self.D_pre)
        else:
            self._idx_pre = (n_params, 0)

        # OV SU(2): alphas then betas
        self._n_ov = len(self.OV_pairs) if self.include_ov_su2 else 0
        self._idx_ov_alpha = (n_params, self._n_ov)
        n_params += self._n_ov
        self._idx_ov_beta = (n_params, self._n_ov)
        n_params += self._n_ov

        # Distance SU(2) bases A_d, B_d
        self._n_dist = len(self.D_su2) if self.include_distance_su2 else 0
        self._idx_A_d = (n_params, self._n_dist)
        n_params += self._n_dist
        self._idx_B_d = (n_params, self._n_dist)
        n_params += self._n_dist

        # Low-rank factors
        self._idx_u_alpha = (n_params, self.lr_rank_alpha * self.M)
        n_params += self.lr_rank_alpha * self.M
        self._idx_v_alpha = (n_params, self.lr_rank_alpha * self.M)
        n_params += self.lr_rank_alpha * self.M

        self._idx_u_beta = (n_params, self.lr_rank_beta * self.M)
        n_params += self.lr_rank_beta * self.M
        self._idx_v_beta = (n_params, self.lr_rank_beta * self.M)
        n_params += self.lr_rank_beta * self.M

        # Jastrow distances
        self._n_j = len(self.D_j) if self.include_jastrow else 0
        self._idx_jast = (n_params, self._n_j)
        n_params += self._n_j

        # Singles
        self._n_singles = len(self.S_singles)
        self._idx_singles = (n_params, self._n_singles)
        n_params += self._n_singles

        self.n_params = max(1, int(n_params))

    # mapping helpers (spin-paired ordering)
    def _wire_alpha(self, p: int) -> int:
        return 2 * p

    def _wire_beta(self, p: int) -> int:
        return 2 * p + 1

    def _path_wires(self, w_from: int, w_to: int) -> List[int]:
        if w_from == w_to:
            return [w_from]
        a, b = (w_from, w_to) if w_from < w_to else (w_to, w_from)
        path = list(range(a, b + 1))
        return path if w_from < w_to else list(reversed(path))

    def _fermionic_single_exc(self, theta, w_from: int, w_to: int) -> None:
        if w_from == w_to:
            return
        wires_path = self._path_wires(w_from, w_to)
        qml.FermionicSingleExcitation(theta, wires=wires_path)

    def _pair_exchange(self, theta, p: int, q: int) -> None:
        # spin-symmetric transport on alpha and beta
        self._fermionic_single_exc(theta, self._wire_alpha(p), self._wire_alpha(q))
        self._fermionic_single_exc(theta, self._wire_beta(p), self._wire_beta(q))

    def _number_diff_phase(self, beta, p: int, q: int) -> None:
        for w in (self._wire_alpha(p), self._wire_beta(p)):
            qml.RZ(phi=-beta / 2.0, wires=w)
        for w in (self._wire_alpha(q), self._wire_beta(q)):
            qml.RZ(phi=beta / 2.0, wires=w)

    def _su2_sym_block(self, alpha, beta, p: int, q: int) -> None:
        if p == q:
            return
        self._pair_exchange(theta=alpha / 2.0, p=p, q=q)
        self._number_diff_phase(beta=beta, p=p, q=q)
        self._pair_exchange(theta=alpha / 2.0, p=p, q=q)

    def _heisenberg_pair(self, tau, w0: int, w1: int) -> None:
        qml.IsingXX(phi=tau, wires=[w0, w1])
        qml.IsingYY(phi=tau, wires=[w0, w1])
        qml.IsingZZ(phi=tau, wires=[w0, w1])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # RHF reference state in spin-paired ordering
        for p in range(self.n_occ_pairs):
            qml.PauliX(wires=self._wire_alpha(p))
            qml.PauliX(wires=self._wire_beta(p))

        idx = 0

        # 1) Prelayer: dyadic pair exchange
        if self.include_prelayer and len(self.D_pre) > 0:
            if self._pre_exp_mode:
                kappa0 = params[idx + 0]
                gamma = params[idx + 1]
                idx += 2
                for d in self.D_pre:
                    kappa_d = kappa0 * qnp.exp(-gamma * d)
                    kappa_use = qnp.where(qnp.abs(kappa_d) < self.pre_eps_gate, 0.0, kappa_d)
                    for p in range(self.M - d):
                        self._pair_exchange(theta=kappa_use, p=p, q=p + d)
            else:
                for j, d in enumerate(self.D_pre):
                    kappa_d = params[idx + j]
                    kappa_use = qnp.where(qnp.abs(kappa_d) < self.pre_eps_gate, 0.0, kappa_d)
                    for p in range(self.M - d):
                        self._pair_exchange(theta=kappa_use, p=p, q=p + d)
                idx += len(self.D_pre)

        # 2) OV-first SU(2) layer (untied)
        n_ov = self._n_ov
        alphas_ov = params[idx : idx + n_ov]; idx += n_ov
        betas_ov = params[idx : idx + n_ov]; idx += n_ov
        if self.include_ov_su2 and n_ov > 0:
            for k, (p, q) in enumerate(self.OV_pairs):
                self._su2_sym_block(alpha=alphas_ov[k], beta=betas_ov[k], p=p, q=q)

        # 3) Distance-shared SU(2) with low-rank corrections
        n_dist = self._n_dist
        A_d = params[idx : idx + n_dist]; idx += n_dist
        B_d = params[idx : idx + n_dist]; idx += n_dist

        # Low-rank factors (flattened by r-major then p): [r0 p0..pM-1, r1 p0..]
        def get_lr_vec(slice_params, r_eff):
            return [float(slice_params[r * self.M + p]) for r in range(r_eff) for p in range(self.M)]

        u_alpha = params[idx : idx + self.lr_rank_alpha * self.M]; idx += self.lr_rank_alpha * self.M
        v_alpha = params[idx : idx + self.lr_rank_alpha * self.M]; idx += self.lr_rank_alpha * self.M
        u_beta = params[idx : idx + self.lr_rank_beta * self.M]; idx += self.lr_rank_beta * self.M
        v_beta = params[idx : idx + self.lr_rank_beta * self.M]; idx += self.lr_rank_beta * self.M

        if self.include_distance_su2 and n_dist > 0:
            for j, d in enumerate(self.D_su2):
                base_a = self.lr_scale_pair * A_d[j]
                base_b = self.lr_scale_imbalance * B_d[j]
                for (p, q) in self.O2_pairs.get(d, []):
                    a_corr = 0.0
                    for r in range(self.lr_rank_alpha):
                        a_corr = a_corr + u_alpha[r * self.M + p] * v_alpha[r * self.M + q]
                    b_corr = 0.0
                    for r in range(self.lr_rank_beta):
                        b_corr = b_corr + u_beta[r * self.M + p] * v_beta[r * self.M + q]
                    self._su2_sym_block(alpha=base_a + a_corr, beta=base_b + b_corr, p=p, q=q)

        # 4) SU(2)-preserving Jastrow (Heisenberg-like) by distance on alpha and beta chains
        n_j = self._n_j
        taus = params[idx : idx + n_j]; idx += n_j
        if self.include_jastrow and n_j > 0:
            for j, d in enumerate(self.D_j):
                tau = taus[j]
                for p in range(self.M - d):
                    qa = self._wire_alpha(p)
                    ra = self._wire_alpha(p + d)
                    qb = self._wire_beta(p)
                    rb = self._wire_beta(p + d)
                    self._heisenberg_pair(tau=tau, w0=qa, w1=ra)
                    self._heisenberg_pair(tau=tau, w0=qb, w1=rb)

        # 5) Optional seniority-escape singles (spin-adapted: same theta for α and β)
        n_s = self._n_singles
        thetas = params[idx : idx + n_s]; idx += n_s
        if self.enable_seniority_escape and n_s > 0:
            for k, (i, a) in enumerate(self.S_singles):
                theta = thetas[k]
                # alpha
                self._fermionic_single_exc(theta, self._wire_alpha(i), self._wire_alpha(a))
                # beta
                self._fermionic_single_exc(theta, self._wire_beta(i), self._wire_beta(a))

        # no measurements here
