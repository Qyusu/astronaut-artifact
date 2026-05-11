from typing import List, Optional, Sequence, Tuple, Dict, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ESADJBE2LRcD(BaseVQEAnsatz):
    """EchoSync-ADJ with Bridge-Extended Jastrowpre and Two-Range CAS Tail plus Conditional Minimal Dimer (ES-ADJ-BE+2LR+cD)

    Size-adaptive, particle- and spin-preserving ansatz implementing:
      - Exchange macro-blocks UB/UA as spin-restricted XY on two disjoint matchings per layer
      - Bridge-extended pre-Jastrow over spatial and CAS-bridge pairs (ZZ phases)
      - Pair mobility Upair2 on two CAS shells (XY + on-site pair-lock)
      - Per-CAS-orbital bridge couplings to kbridge environment neighbors (XY + ZZ)
      - Conditional minimal dimer channel for strict H2-like cases
      - Post-Jastrow over spatial pairs
      - CAS long-range tail with two ranges for layers >= 2
      - Geminal seed on top of RHF reference

    Notes:
      - Hyperparameters have defaults and auto-configure to the system size using only allowed
        MolecularHamiltonian getters.
      - The ansatz adapts to any number of qubits provided by the Hamiltonian mapping.
      - The variational parameters are provided via the `params` array; shapes are computed here.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        bj_bins: int = 3,
        kbridge: int = 3,
        sigma_bridge: float = 1.5,
        enable_dimer_detection: bool = True,
        cas_orbitals: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_layers: int = max(1, int(n_layers))
        self.bj_bins: int = max(1, int(bj_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.sigma_bridge: float = float(sigma_bridge)
        self.enable_dimer_detection: bool = bool(enable_dimer_detection)

        # System info via allowed getters only
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        self.n_mo: int = self.hamiltonian.get_molecular_orbitals()
        self.n_elec: int = self.hamiltonian.get_electrons()

        # Basic sanity fallbacks
        if self.n_spin_orb != self.n_qubits:
            # Fallback to using n_qubits as spin-orbital count if not provided consistently
            self.n_spin_orb = self.n_qubits
        self.n_alpha_beta_pairs: int = max(0, self.n_elec // 2)

        # Spatial <-> spin wire mapping (assume interleaved [Pα, Pβ] ordering)
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        self._w_alpha = w_alpha
        self._w_beta = w_beta

        # Hartree-Fock reference occupation (RHF): fill lowest spatial orbitals with both spins
        self.hf_occ_pairs: int = min(self.n_alpha_beta_pairs, self.n_mo)
        hf_state = np.zeros(self.n_qubits, dtype=int)
        occ_spin_orbs = min(2 * self.hf_occ_pairs, self.n_qubits)
        hf_state[:occ_spin_orbs] = 1
        self._hf_state = hf_state

        # Active space (CAS) selection: localized window around HOMO/LUMO
        if cas_orbitals is not None and len(cas_orbitals) > 0:
            cas = sorted({int(i) for i in cas_orbitals if 0 <= int(i) < self.n_mo})
            if len(cas) == 0:
                cas = list(range(min(self.n_mo, 4)))
        else:
            # Auto window capturing HOMO/LUMO: size in [4, floor(m/2)] with bias to occ+virt
            mcas_target = min(max(4, self.n_mo // 4 * 2), max(4, self.n_mo // 2))
            mcas_target = min(self.n_mo, max(2, mcas_target))
            center = self.hf_occ_pairs  # boundary between occ and virt
            start = max(0, center - mcas_target // 2)
            end = min(self.n_mo, start + mcas_target)
            start = max(0, end - mcas_target)
            cas = list(range(start, end))
        self.cas_spatial: List[int] = cas
        self.m_cas: int = len(self.cas_spatial)

        # Shells within CAS by chain distance
        self.shell1_pairs: List[Tuple[int, int]] = []  # |P-Q|==1 within CAS
        self.shell2_pairs: List[Tuple[int, int]] = []  # |P-Q|==2 within CAS
        cas_set = set(self.cas_spatial)
        for p in self.cas_spatial:
            for q in self.cas_spatial:
                if p < q:
                    d = abs(p - q)
                    if d == 1:
                        self.shell1_pairs.append((p, q))
                    elif d == 2:
                        self.shell2_pairs.append((p, q))

        # Global spatial matchings for UB/UA (two disjoint edge-colorings on the MO chain)
        self.matching_even: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(0, max(0, self.n_mo - 1), 2)
        ]
        self.matching_odd: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(1, max(0, self.n_mo - 1), 2)
        ]
        self.n_match_pairs_total: int = len(self.matching_even) + len(self.matching_odd)

        # Precompute spatial Jastrow sets per layer (here taken constant across layers)
        spatial_pairs: List[Tuple[int, int]] = []
        spatial_pairs.extend(self.matching_even)
        spatial_pairs.extend(self.matching_odd)
        spatial_pairs.extend(self.shell1_pairs)
        spatial_pairs.extend(self.shell2_pairs)
        # Deduplicate
        spatial_pairs = sorted(list({(min(p, q), max(p, q)) for (p, q) in spatial_pairs}))
        self.P_spatial: List[Tuple[int, int]] = spatial_pairs

        # Bridge neighbor selection for each CAS orbital
        self.bridge_neighbors: Dict[int, List[int]] = {p: [] for p in self.cas_spatial}
        self.bridge_weights: Dict[Tuple[int, int], float] = {}
        env_orbs = [i for i in range(self.n_mo) if i not in cas_set]
        for p in self.cas_spatial:
            scores: List[Tuple[float, int]] = []
            for q in env_orbs:
                d = abs(p - q)
                # Heuristic score ~ inverse distance + short-range exponential
                s = (1.0 / (d + 1e-3)) + 0.3 * math.exp(-d / max(1e-9, self.sigma_bridge))
                scores.append((s, q))
            scores.sort(reverse=True, key=lambda t: t[0])
            top = scores[: min(self.kbridge, len(scores))]
            if len(top) == 0:
                continue
            total = sum(s for s, _ in top)
            for s, q in top:
                w = (s / total) if total > 0 else (1.0 / len(top))
                self.bridge_neighbors[p].append(q)
                self.bridge_weights[(p, q)] = w

        # Bridge edges set for Jpre
        self.B_bridge: List[Tuple[int, int]] = []
        for p in self.cas_spatial:
            for q in self.bridge_neighbors[p]:
                self.B_bridge.append((min(p, q), max(p, q)))
        self.B_bridge = sorted(list(set(self.B_bridge)))

        # Geminal seed configuration
        if self.m_cas >= 8:
            self.Kref: int = 4
        elif self.m_cas >= 6:
            self.Kref: int = 3
        else:
            self.Kref: int = 2
        # Select Kref (occ -> virt) pairs centered at HOMO/LUMO within CAS window
        cas_sorted = self.cas_spatial
        n_occ_cas = sum(1 for p in cas_sorted if p < self.hf_occ_pairs)
        occ_candidates = [p for p in cas_sorted if p < self.hf_occ_pairs]
        virt_candidates = [p for p in cas_sorted if p >= self.hf_occ_pairs]
        if len(occ_candidates) == 0:
            occ_candidates = cas_sorted[: max(1, len(cas_sorted) // 2)]
        if len(virt_candidates) == 0:
            virt_candidates = cas_sorted[max(0, len(cas_sorted) // 2) :]
        occ_candidates = list(reversed(occ_candidates))  # prioritize near boundary
        self.geminal_pairs: List[Tuple[int, int]] = []
        for k in range(self.Kref):
            o = occ_candidates[min(k, len(occ_candidates) - 1)]
            v = virt_candidates[min(k, len(virt_candidates) - 1)]
            if o != v:
                self.geminal_pairs.append((o, v))
        self.Kref = len(self.geminal_pairs)

        # Conditional dimer detection (strict H2-like heuristic)
        self.dimer_active: bool = False
        self.dimer_pair: Optional[Tuple[int, int]] = None
        if self.enable_dimer_detection:
            if self.n_qubits == 4 or self.n_mo == 2:
                # Treat as a minimal dimer: occupied orbital 0 to virtual 1
                a = 0
                b = 1 if self.n_mo > 1 else 0
                if a != b:
                    self.dimer_active = True
                    self.dimer_pair = (a, b)

        # Distance binning for Jastrow (chain distance)
        # Default 3 bins: [1], [2], [>=3]
        def j_bin(d: int) -> int:
            if self.bj_bins == 1:
                return 0
            if self.bj_bins == 2:
                return 0 if d <= 2 else 1
            # bj_bins >= 3
            if d <= 1:
                return 0
            if d == 2:
                return 1
            return 2

        self._bin = j_bin

        # Parameter indexing layout
        idx = 0
        # UB exchange: per layer, per pair in both matchings
        self._start_ub = idx
        self._count_ub_per_layer = self.n_match_pairs_total
        idx += self.n_layers * self._count_ub_per_layer
        # UA exchange: per layer, per pair
        self._start_ua = idx
        self._count_ua_per_layer = self.n_match_pairs_total
        idx += self.n_layers * self._count_ua_per_layer
        # Jastrow pre and post bins
        self._start_lpre = idx
        idx += self.bj_bins
        self._start_lpost = idx
        idx += self.bj_bins
        # Upair2 per layer: [eta1, zeta1, eta2, zeta2]
        self._start_pair2 = idx
        self._count_pair2_per_layer = 4
        idx += self.n_layers * self._count_pair2_per_layer
        # Bridges per CAS orbital: [Theta_P, Lambda_P]
        self._start_bridge = idx
        self._count_bridge_per_P = 2
        idx += self.m_cas * self._count_bridge_per_P
        # Geminal: per k -> [gamma_k, delta_k]
        self._start_gem = idx
        self._count_gem_per_k = 2
        idx += self.Kref * self._count_gem_per_k
        # CAS-LR tail: [mu_mid, mu_far]
        self._start_lr = idx
        idx += 2
        # Dimer per layer (if active): [chi, nu]
        if self.dimer_active:
            self._start_dimer = idx
            self._count_dimer_per_layer = 2
            idx += self.n_layers * self._count_dimer_per_layer
        else:
            self._start_dimer = -1
            self._count_dimer_per_layer = 0

        self.n_params = idx

    # Helper methods to fetch parameter blocks
    def _ub_angle(self, params: qml.numpy.ndarray, layer: int, pair_idx: int) -> float:
        return params[self._start_ub + layer * self._count_ub_per_layer + pair_idx]

    def _ua_angle(self, params: qml.numpy.ndarray, layer: int, pair_idx: int) -> float:
        return params[self._start_ua + layer * self._count_ua_per_layer + pair_idx]

    def _lambda_pre(self, params: qml.numpy.ndarray, b: int) -> float:
        return params[self._start_lpre + b]

    def _lambda_post(self, params: qml.numpy.ndarray, b: int) -> float:
        return params[self._start_lpost + b]

    def _pair2_params(self, params: qml.numpy.ndarray, layer: int) -> Tuple[float, float, float, float]:
        base = self._start_pair2 + layer * self._count_pair2_per_layer
        return (
            params[base + 0],  # eta1
            params[base + 1],  # zeta1
            params[base + 2],  # eta2
            params[base + 3],  # zeta2
        )

    def _bridge_params_for_P(self, params: qml.numpy.ndarray, p_index_in_cas: int) -> Tuple[float, float]:
        base = self._start_bridge + p_index_in_cas * self._count_bridge_per_P
        return (params[base + 0], params[base + 1])  # Theta_P, Lambda_P

    def _geminal_params(self, params: qml.numpy.ndarray, k: int) -> Tuple[float, float]:
        base = self._start_gem + k * self._count_gem_per_k
        return (params[base + 0], params[base + 1])  # gamma_k, delta_k

    def _lr_params(self, params: qml.numpy.ndarray) -> Tuple[float, float]:
        return (params[self._start_lr + 0], params[self._start_lr + 1])

    def _dimer_params(self, params: qml.numpy.ndarray, layer: int) -> Tuple[float, float]:
        base = self._start_dimer + layer * self._count_dimer_per_layer
        return (params[base + 0], params[base + 1])

    # Primitive building blocks
    def _xy_spin_restricted(self, phi: float, p: int, q: int) -> None:
        # Apply spin-tied XY between spatial orbitals p and q
        qa = self._w_alpha(p)
        qb = self._w_alpha(q)
        ra = self._w_beta(p)
        rb = self._w_beta(q)
        if qa < self.n_qubits and qb < self.n_qubits:
            qml.SingleExcitation(phi=phi, wires=[qa, qb])
        if ra < self.n_qubits and rb < self.n_qubits:
            qml.SingleExcitation(phi=phi, wires=[ra, rb])

    def _pair_lock(self, zeta: float, p: int) -> None:
        # e^{i zeta n_p↑ n_p↓} approximated with ZZ rotation
        qa = self._w_alpha(p)
        qb = self._w_beta(p)
        if qa < self.n_qubits and qb < self.n_qubits:
            # exp(-i theta/2 ZZ) with theta = -zeta/2 -> exp(i zeta/4 ZZ). Approximation to density term
            qml.PauliRot(theta=-zeta / 2.0, pauli_word="ZZ", wires=[qa, qb])

    def _zz_density_pair(self, lam: float, p: int, q: int) -> None:
        # Spin-summed density-density phase approximated by same-spin ZZ rotations
        qa = self._w_alpha(p)
        qb = self._w_alpha(q)
        ra = self._w_beta(p)
        rb = self._w_beta(q)
        if qa < self.n_qubits and qb < self.n_qubits:
            qml.PauliRot(theta=-lam / 2.0, pauli_word="ZZ", wires=[qa, qb])
        if ra < self.n_qubits and rb < self.n_qubits:
            qml.PauliRot(theta=-lam / 2.0, pauli_word="ZZ", wires=[ra, rb])

    def _double_excitation_spin_pair(self, gamma: float, o: int, v: int) -> None:
        # Spin-adapted double excitation |11>_o -> |11>_v on spatial orbitals o (occ), v (virt)
        wires = [self._w_alpha(o), self._w_beta(o), self._w_alpha(v), self._w_beta(v)]
        if all(w < self.n_qubits for w in wires):
            qml.DoubleExcitation(phi=gamma, wires=wires)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ-BE+2LR+cD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # 1) Prepare RHF reference state
        qml.BasisState(state=self._hf_state, wires=list(range(self.n_qubits)))

        # 2) Geminal seed U_gem
        for k, (o, v) in enumerate(self.geminal_pairs):
            gamma_k, delta_k = self._geminal_params(params, k)
            self._double_excitation_spin_pair(gamma=gamma_k, o=o, v=v)
            # On-site pair locks on occ and virt orbitals
            self._pair_lock(zeta=delta_k, p=o)
            self._pair_lock(zeta=delta_k, p=v)

        # Layered macro structure
        for ell in range(self.n_layers):
            # UB exchange: two disjoint matchings
            pair_idx = 0
            for (p, q) in self.matching_even:
                phi = self._ub_angle(params, ell, pair_idx)
                self._xy_spin_restricted(phi=phi, p=p, q=q)
                pair_idx += 1
            for (p, q) in self.matching_odd:
                phi = self._ub_angle(params, ell, pair_idx)
                self._xy_spin_restricted(phi=phi, p=p, q=q)
                pair_idx += 1

            # UJpre over P_spatial ∪ B_bridge with weights for bridge edges
            # Distance-binned lambdas (shared across layers)
            # Apply only once per unordered pair
            for (p, q) in self.P_spatial:
                d = abs(p - q)
                b = self._bin(d)
                lam = self._lambda_pre(params, b)
                self._zz_density_pair(lam=lam, p=p, q=q)
            for (p, q) in self.B_bridge:
                d = abs(p - q)
                b = self._bin(d)
                lam = self._lambda_pre(params, b)
                # Weight for bridge: use normalized per-source P
                # Recover canonical (P in CAS, Q env). If reversed, swap to lookup weight
                if p in self.cas_spatial and q not in self.cas_spatial:
                    w = self.bridge_weights.get((p, q), 0.0)
                elif q in self.cas_spatial and p not in self.cas_spatial:
                    w = self.bridge_weights.get((q, p), 0.0)
                else:
                    w = 1.0
                self._zz_density_pair(lam=lam * w, p=p, q=q)

            # Upair2: shell1 (nearest) and shell2 (next-nearest)
            eta1, zeta1, eta2, zeta2 = self._pair2_params(params, ell)
            for (p, q) in self.shell1_pairs:
                self._xy_spin_restricted(phi=eta1, p=p, q=q)
                self._pair_lock(zeta=zeta1, p=p)
                self._pair_lock(zeta=zeta1, p=q)
            for (p, q) in self.shell2_pairs:
                self._xy_spin_restricted(phi=eta2, p=p, q=q)
                self._pair_lock(zeta=zeta2, p=p)
                self._pair_lock(zeta=zeta2, p=q)

            # Ubridge: per CAS orbital P to top-kbridge environment neighbors
            for iP, P in enumerate(self.cas_spatial):
                theta_P, lambda_P = self._bridge_params_for_P(params, iP)
                for Q in self.bridge_neighbors.get(P, []):
                    w = self.bridge_weights.get((P, Q), 0.0)
                    if w == 0.0:
                        continue
                    self._xy_spin_restricted(phi=theta_P * w, p=P, q=Q)
                    self._zz_density_pair(lam=lambda_P * w, p=P, q=Q)

            # Conditional minimal dimer (only for strict H2-like systems)
            if self.dimer_active and self.dimer_pair is not None:
                chi_l, nu_l = self._dimer_params(params, ell)
                a, b = self.dimer_pair
                self._xy_spin_restricted(phi=chi_l, p=b, q=a)
                self._pair_lock(zeta=nu_l, p=b)
                self._pair_lock(zeta=nu_l, p=a)

            # UA exchange: two disjoint matchings
            pair_idx = 0
            for (p, q) in self.matching_even:
                theta = self._ua_angle(params, ell, pair_idx)
                self._xy_spin_restricted(phi=theta, p=p, q=q)
                pair_idx += 1
            for (p, q) in self.matching_odd:
                theta = self._ua_angle(params, ell, pair_idx)
                self._xy_spin_restricted(phi=theta, p=p, q=q)
                pair_idx += 1

            # UJpost over spatial pairs only (no bridge scaling)
            for (p, q) in self.P_spatial:
                d = abs(p - q)
                b = self._bin(d)
                lam = self._lambda_post(params, b)
                self._zz_density_pair(lam=lam, p=p, q=q)

            # CAS-LR tail for layers >= 2 (1-indexed formulation => ell>=1 for 0-index)
            if ell >= 1 and self.m_cas >= 2:
                mu_mid, mu_far = self._lr_params(params)
                for i in range(self.m_cas):
                    for j in range(i + 1, self.m_cas):
                        p = self.cas_spatial[i]
                        q = self.cas_spatial[j]
                        dist = abs(p - q)
                        if 3 <= dist <= 4 and abs(mu_mid) != 0.0:
                            self._zz_density_pair(lam=mu_mid, p=p, q=q)
                        elif dist >= 5 and abs(mu_far) != 0.0:
                            self._zz_density_pair(lam=mu_far, p=p, q=q)
