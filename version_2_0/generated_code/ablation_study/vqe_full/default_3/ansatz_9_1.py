from typing import cast, Iterable, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress external deprecation warnings unrelated to logic
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class PDUOSymSU2_2L_ZZZ(BaseVQEAnsatz):
    """P-DUO-SymSU2-2L+ZZZ ansatz.

    This ansatz implements:
      - Dyadic prelayer of spin-paired exchange P_{p,q} with shared parameters by distance d
      - Symmetric SU(2) blocks on selected OV pairs with untied parameters
      - Symmetric SU(2) blocks tied by dyadic distance d across the chain
      - Spin-resolved 3-body ZZZ Jastrow with bin-tying along the chain
      - Two layers of local Z rotations
      - RHF reference state preparation in spin-paired ordering (pα, pβ)

    All hyperparameters have conservative defaults consistent with the provided idea.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        dyadic_cap: int = 4,
        include_prelayer: bool = True,
        use_exp_decay_kappa: bool = True,
        kappa0_init: float = 0.15,
        gamma_init: float = 0.8,
        eps_gate: float = 1e-3,
        include_distance_su2: bool = True,
        include_ov_su2: bool = True,
        include_zzz: bool = True,
        n_zzz_bins: int = 3,
        two_local_z_layers: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        # Prefer active spin orbitals if provided, else fall back
        so_active = 0
        try:
            so_active = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            so_active = 0
        so_total = int(self.hamiltonian.get_spin_orbitals())
        so_used = so_active if so_active and so_active <= self.n_qubits else so_total
        self.M = max(1, min(self.n_qubits // 2, so_used // 2))  # number of spatial orbitals used

        # electrons (prefer active if available)
        nelec_active = 0
        try:
            nelec_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec_active = 0
        nelec_total = int(self.hamiltonian.get_electrons())
        self.nelec = nelec_active if nelec_active > 0 else nelec_total
        self.n_occ_pairs = max(0, min(self.M, self.nelec // 2))

        # hyperparameters
        self.dyadic_cap = max(1, int(dyadic_cap))
        self.include_prelayer = bool(include_prelayer)
        self.use_exp_decay_kappa = bool(use_exp_decay_kappa)
        self.kappa0_init = float(kappa0_init)
        self.gamma_init = float(gamma_init)
        self.eps_gate = float(eps_gate)
        self.include_distance_su2 = bool(include_distance_su2)
        self.include_ov_su2 = bool(include_ov_su2)
        self.include_zzz = bool(include_zzz)
        self.n_zzz_bins = max(1, int(n_zzz_bins))
        self.two_local_z_layers = max(0, int(two_local_z_layers))

        # build dyadic distance set D' = {1,2,4,...} capped
        self.D_pre: List[int] = []
        d = 1
        while d <= min(self.dyadic_cap, max(1, self.M - 1)):
            self.D_pre.append(d)
            d *= 2
        # use same dyadic set for distance-tied SU(2)
        self.D_su2: List[int] = list(self.D_pre)

        # OV pair set: couple each occupied p to nearest available virtual q deterministically
        self.OV_pairs: List[Tuple[int, int]] = []
        virt_start = self.n_occ_pairs
        for p in range(self.n_occ_pairs):
            if virt_start >= self.M:
                break
            q = max(virt_start, p + 1)
            if q < self.M and p < q:
                self.OV_pairs.append((p, q))
        # Ensure uniqueness (deterministic order already holds)
        self.OV_pairs = list(dict.fromkeys(self.OV_pairs))

        # distance-tied pair sets O^{(2)}_d
        self.O2_pairs: dict[int, List[Tuple[int, int]]] = {}
        for dist in self.D_su2:
            pairs_d: List[Tuple[int, int]] = []
            for p in range(max(0, self.M - dist)):
                q = p + dist
                if q < self.M:
                    pairs_d.append((p, q))
            self.O2_pairs[dist] = pairs_d

        # parameter counts per block
        n_params = 0
        # Z local phase layers
        self._z_layers_sizes: List[int] = []
        for _ in range(self.two_local_z_layers):
            self._z_layers_sizes.append(self.n_qubits)
            n_params += self.n_qubits

        # ZZZ Jastrow (bin-tied along p)
        self._zzz_bins = self.n_zzz_bins if self.include_zzz and self.M >= 3 else 0
        if self._zzz_bins:
            n_params += self._zzz_bins

        # distance-tied SU(2) (alpha_d, beta_d per d)
        self._n_dist = len(self.D_su2) if self.include_distance_su2 else 0
        if self._n_dist:
            n_params += 2 * self._n_dist

        # OV SU(2) (alpha_{pq}, beta_{pq} per pair)
        self._n_ov = len(self.OV_pairs) if self.include_ov_su2 else 0
        if self._n_ov:
            n_params += 2 * self._n_ov

        # prelayer P_{p,p+d} shared kappa_d or exp-decay kappa0,gamma
        self._pre_exp_mode = False
        if self.include_prelayer and len(self.D_pre) > 0:
            if self.use_exp_decay_kappa and len(self.D_pre) > 3:
                self._pre_exp_mode = True
                n_params += 2  # kappa0, gamma
            else:
                n_params += len(self.D_pre)  # individual kappas per d
        self.n_params = max(1, int(n_params)) if n_params > 0 else 1

        # Precompute mapping helpers
        self._alpha_index = 0  # alpha spin index offset per spatial p -> 2p
        self._beta_index = 1   # beta  spin index offset per spatial p -> 2p+1

    def _wire_alpha(self, p: int) -> int:
        return 2 * p + self._alpha_index

    def _wire_beta(self, p: int) -> int:
        return 2 * p + self._beta_index

    def _single_excitation(self, weight, w_from: int, w_to: int) -> None:
        # FermionicSingleExcitation wires must cover the interval [from,to]
        if w_from == w_to:
            return
        a, b = (w_from, w_to) if w_from < w_to else (w_to, w_from)
        wires_path = list(range(a, b + 1))
        # ensure first wire corresponds to the "from" orbital
        if w_from > w_to:
            wires_path = list(reversed(wires_path))
        qml.FermionicSingleExcitation(weight=weight, wires=wires_path)

    def _pair_exchange(self, theta, p: int, q: int) -> None:
        # Spin-symmetric pair transport via two identical single-excitation primitives (alpha and beta)
        wa_p, wb_p = self._wire_alpha(p), self._wire_beta(p)
        wa_q, wb_q = self._wire_alpha(q), self._wire_beta(q)
        self._single_excitation(weight=theta, w_from=wa_p, w_to=wa_q)
        self._single_excitation(weight=theta, w_from=wb_p, w_to=wb_q)

    def _number_diff_phase(self, beta, p: int, q: int) -> None:
        # e^{-i beta (N_p - N_q)/2} with N_p = n_{pα}+n_{pβ}, n = (1 - Z)/2
        # => phases RZ(-beta/2) on pα,pβ; RZ(beta/2) on qα,qβ
        wa_p, wb_p = self._wire_alpha(p), self._wire_beta(p)
        wa_q, wb_q = self._wire_alpha(q), self._wire_beta(q)
        # Avoid differentiable branching; only skip when beta is a plain number equal to 0.0
        do_apply = True
        try:
            do_apply = float(beta) != 0.0
        except Exception:
            do_apply = True
        if do_apply:
            qml.RZ(phi=-beta / 2.0, wires=wa_p)
            qml.RZ(phi=-beta / 2.0, wires=wb_p)
            qml.RZ(phi=beta / 2.0, wires=wa_q)
            qml.RZ(phi=beta / 2.0, wires=wb_q)

    def _su2_sym_block(self, alpha, beta, p: int, q: int) -> None:
        # e^{-i (alpha/2) P} e^{-i beta (N_p-N_q)/2} e^{-i (alpha/2) P}
        if p == q:
            return
        self._pair_exchange(theta=alpha / 2.0, p=p, q=q)
        self._number_diff_phase(beta=beta, p=p, q=q)
        self._pair_exchange(theta=alpha / 2.0, p=p, q=q)

    def _zzz_three_body(self, tau, w0: int, w1: int, w2: int) -> None:
        # Implement exp(-i tau Z0 Z1 Z2) via parity mapping to w2
        do_apply = True
        try:
            do_apply = float(tau) != 0.0
        except Exception:
            do_apply = True
        if not do_apply:
            return
        qml.CNOT(wires=[w0, w2])
        qml.CNOT(wires=[w1, w2])
        qml.RZ(phi=2.0 * tau, wires=w2)
        qml.CNOT(wires=[w1, w2])
        qml.CNOT(wires=[w0, w2])

    def _bin_index(self, p: int, n_bins: int, max_p: int) -> int:
        # deterministic partition of p in [0, max_p] into n_bins bins
        if max_p <= 0:
            return 0
        idx = int(math.floor(p * n_bins / (max_p + 1)))
        return min(n_bins - 1, max(0, idx))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the P-DUO-SymSU2-2L+ZZZ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # 0) Prepare RHF reference |phi_HF> in spin-paired order
        for p in range(self.n_occ_pairs):
            wa, wb = self._wire_alpha(p), self._wire_beta(p)
            if wa < self.n_qubits:
                qml.PauliX(wires=wa)
            if wb < self.n_qubits:
                qml.PauliX(wires=wb)

        # Parameter cursor
        idx = 0

        # 1) Two layers of local Z phases (each layer: one RZ per qubit)
        for layer in range(self.two_local_z_layers):
            if idx + self.n_qubits <= len(params):
                phis = params[idx : idx + self.n_qubits]
            else:
                phis = params[idx:idx]
            idx += self.n_qubits
            for w in range(self.n_qubits):
                if layer < self.two_local_z_layers:
                    phi = phis[w] if len(phis) == self.n_qubits else 0.0
                    do_apply = True
                    try:
                        do_apply = float(phi) != 0.0
                    except Exception:
                        do_apply = True
                    if do_apply:
                        qml.RZ(phi=phi, wires=w)

        # 2) Spin-resolved ZZZ Jastrow with bin-tying along spatial chain
        if self.include_zzz and self.M >= 3:
            max_p = self.M - 3  # last starting index for triples
            if idx + self._zzz_bins <= len(params):
                taus = params[idx : idx + self._zzz_bins]
            else:
                taus = params[idx:idx]
            idx += self._zzz_bins
            for p in range(self.M - 2):
                b = self._bin_index(p=p, n_bins=self._zzz_bins, max_p=max_p)
                tau_b = taus[b] if len(taus) == self._zzz_bins else 0.0
                # alpha chain triple (p, p+1, p+2)
                wa0, wa1, wa2 = self._wire_alpha(p), self._wire_alpha(p + 1), self._wire_alpha(p + 2)
                self._zzz_three_body(tau=tau_b, w0=wa0, w1=wa1, w2=wa2)
                # beta chain triple (p, p+1, p+2)
                wb0, wb1, wb2 = self._wire_beta(p), self._wire_beta(p + 1), self._wire_beta(p + 2)
                self._zzz_three_body(tau=tau_b, w0=wb0, w1=wb1, w2=wb2)

        # 3) Distance-tied symmetric SU(2) layers across dyadic distances
        if self._n_dist:
            # α_d for all d, then β_d for all d
            if idx + self._n_dist <= len(params):
                alphas_d = params[idx : idx + self._n_dist]
            else:
                alphas_d = params[idx:idx]
            idx += self._n_dist
            if idx + self._n_dist <= len(params):
                betas_d = params[idx : idx + self._n_dist]
            else:
                betas_d = params[idx:idx]
            idx += self._n_dist
            for j, d in enumerate(self.D_su2):
                alpha_d = alphas_d[j] if len(alphas_d) == self._n_dist else 0.0
                beta_d = betas_d[j] if len(betas_d) == self._n_dist else 0.0
                for (p, q) in self.O2_pairs.get(d, []):
                    self._su2_sym_block(alpha=alpha_d, beta=beta_d, p=p, q=q)

        # 4) OV-first symmetric SU(2) blocks (untied per pair)
        if self._n_ov:
            if idx + self._n_ov <= len(params):
                alphas_ov = params[idx : idx + self._n_ov]
            else:
                alphas_ov = params[idx:idx]
            idx += self._n_ov
            if idx + self._n_ov <= len(params):
                betas_ov = params[idx : idx + self._n_ov]
            else:
                betas_ov = params[idx:idx]
            idx += self._n_ov
            for k, (p, q) in enumerate(self.OV_pairs):
                alpha_k = alphas_ov[k] if len(alphas_ov) == self._n_ov else 0.0
                beta_k = betas_ov[k] if len(betas_ov) == self._n_ov else 0.0
                self._su2_sym_block(alpha=alpha_k, beta=beta_k, p=p, q=q)

        # 5) Dyadic prelayer of spin-paired exchange with shared parameters by distance
        if self.include_prelayer and len(self.D_pre) > 0:
            if self._pre_exp_mode:
                # exponential low-rank: kappa_d = kappa0 * exp(-gamma * d), prune small |kappa_d|
                kappa0 = params[idx] if idx < len(params) else self.kappa0_init
                gamma = params[idx + 1] if (idx + 1) < len(params) else self.gamma_init
                idx += 2
                for d in self.D_pre:
                    # use qml.numpy.exp to support autodiff types
                    kappa_d = kappa0 * qml.numpy.exp(-gamma * float(d))
                    # prune only if convertible to float (avoid differentiable branching)
                    do_skip = False
                    try:
                        do_skip = abs(float(kappa_d)) < self.eps_gate
                    except Exception:
                        do_skip = False
                    if do_skip:
                        continue
                    for p in range(max(0, self.M - d)):
                        q = p + d
                        self._pair_exchange(theta=kappa_d, p=p, q=q)
            else:
                # individual kappas per dyadic distance
                if idx + len(self.D_pre) <= len(params):
                    kappas = params[idx : idx + len(self.D_pre)]
                else:
                    kappas = params[idx:idx]
                idx += len(self.D_pre)
                for j, d in enumerate(self.D_pre):
                    kappa_d = kappas[j] if len(kappas) == len(self.D_pre) else 0.0
                    do_skip = False
                    try:
                        do_skip = abs(float(kappa_d)) < self.eps_gate
                    except Exception:
                        do_skip = False
                    if do_skip:
                        continue
                    for p in range(max(0, self.M - d)):
                        q = p + d
                        self._pair_exchange(theta=kappa_d, p=p, q=q)

        # No measurements here; expectation evaluation handled outside.
