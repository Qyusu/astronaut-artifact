from typing import List, Optional, Sequence, Tuple, Dict, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ESADJBE2dwLR(BaseVQEAnsatz):
    """EchoSync-ADJ with Bridge-Extended Jastrowpre and Two-Range Distance-Weighted CAS Tail (No Dimers).

    Macro-layer per layer ℓ: UB(φℓ) → UJpre(λpre) → Upair2(ηℓ, ζℓ) → Ubridge(ΘP, ΛP) → UA(θℓ) → UJpost(λpost),
    plus a staged long-range CAS Jastrow tail from layer 2 with a 1/(d+ε)^2 kernel. Spin-restricted XY and
    spin-summed diagonals preserve N, Sz, and identity at zero parameters.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        bj_bins: int = 3,
        kbridge: int = 3,
        sigma_bridge: float = 1.5,
        lr_eps: float = 1.0e-2,
        cas_orbitals: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_layers: int = max(1, int(n_layers))
        self.bj_bins: int = max(1, int(bj_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.sigma_bridge: float = float(sigma_bridge)
        self.lr_eps: float = float(lr_eps)

        # System information (allowed getters only)
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        n_mo_from_h = self.hamiltonian.get_molecular_orbitals()
        n_elec = self.hamiltonian.get_electrons()

        # Fallbacks for consistency
        if n_spin_orb <= 0:
            n_spin_orb = self.n_qubits
        if n_mo_from_h <= 0:
            n_mo_from_h = max(1, n_spin_orb // 2)

        self.n_spin_orb: int = n_spin_orb
        self.n_mo: int = max(1, n_mo_from_h)
        self.n_elec: int = max(0, n_elec)

        # Wire mapping: interleaved spin [Pα, Pβ]
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        self._w_alpha = w_alpha
        self._w_beta = w_beta

        # RHF reference
        n_pairs = max(0, self.n_elec // 2)
        self.hf_occ_pairs: int = min(n_pairs, self.n_mo)
        hf_state = np.zeros(self.n_qubits, dtype=int)
        occ_spin_orbs = min(2 * self.hf_occ_pairs, self.n_qubits)
        hf_state[:occ_spin_orbs] = 1
        self._hf_state = hf_state

        # Active CAS selection (window around HOMO/LUMO) or user-provided
        if cas_orbitals is not None and len(cas_orbitals) > 0:
            cas = sorted({int(i) for i in cas_orbitals if 0 <= int(i) < self.n_mo})
            if len(cas) == 0:
                cas = list(range(min(4, self.n_mo)))
        else:
            # auto window, 4 <= mCAS <= floor(m/2)
            target = min(max(4, self.n_mo // 4 * 2), max(4, self.n_mo // 2))
            target = min(self.n_mo, max(2, target))
            center = self.hf_occ_pairs
            start = max(0, center - target // 2)
            end = min(self.n_mo, start + target)
            start = max(0, end - target)
            cas = list(range(start, end))
        self.cas_spatial: List[int] = cas
        self.m_cas: int = len(self.cas_spatial)

        # CAS shells by chain distance within CAS
        self.shell1_pairs: List[Tuple[int, int]] = []  # distance 1
        self.shell2_pairs: List[Tuple[int, int]] = []  # distance 2
        cas_set = set(self.cas_spatial)
        for i, p in enumerate(self.cas_spatial):
            for q in self.cas_spatial[i + 1 :]:
                d = abs(p - q)
                if d == 1:
                    self.shell1_pairs.append((p, q))
                elif d == 2:
                    self.shell2_pairs.append((p, q))

        # Global matchings for UB/UA on MO chain (two disjoint matchings)
        self.matching_even: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(0, max(0, self.n_mo - 1), 2)
        ]
        self.matching_odd: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(1, max(0, self.n_mo - 1), 2)
        ]
        self.n_match_pairs_total: int = len(self.matching_even) + len(self.matching_odd)

        # Spatial Jastrow set: edges touched by matchings and CAS shells
        spatial_pairs: List[Tuple[int, int]] = []
        spatial_pairs.extend(self.matching_even)
        spatial_pairs.extend(self.matching_odd)
        spatial_pairs.extend(self.shell1_pairs)
        spatial_pairs.extend(self.shell2_pairs)
        spatial_pairs = sorted(list({(min(p, q), max(p, q)) for (p, q) in spatial_pairs}))
        self.P_spatial: List[Tuple[int, int]] = spatial_pairs

        # Bridge neighbors for each CAS orbital P (top-k by distance heuristic)
        self.bridge_neighbors: Dict[int, List[int]] = {p: [] for p in self.cas_spatial}
        self.bridge_weights: Dict[Tuple[int, int], float] = {}
        env_orbs = [i for i in range(self.n_mo) if i not in cas_set]
        for p in self.cas_spatial:
            scored: List[Tuple[float, int]] = []
            for q in env_orbs:
                d = abs(p - q)
                score = (1.0 / (d + 1.0e-3)) + 0.3 * math.exp(-d / max(1.0e-9, self.sigma_bridge))
                scored.append((score, q))
            scored.sort(reverse=True, key=lambda t: t[0])
            top = scored[: min(self.kbridge, len(scored))]
            total = sum(s for s, _ in top)
            for s, q in top:
                w = (s / total) if total > 0 else (1.0 / max(1, len(top)))
                self.bridge_neighbors[p].append(q)
                self.bridge_weights[(p, q)] = w

        # Bridge edges used by UJpre
        bset: List[Tuple[int, int]] = []
        for p in self.cas_spatial:
            for q in self.bridge_neighbors.get(p, []):
                bset.append((min(p, q), max(p, q)))
        self.B_bridge: List[Tuple[int, int]] = sorted(list(set(bset)))

        # Distance binning for Jastrow (BJ=3 by default): [1], [2], [>=3]
        def j_bin(d: int) -> int:
            if self.bj_bins == 1:
                return 0
            if self.bj_bins == 2:
                return 0 if d <= 2 else 1
            if d <= 1:
                return 0
            if d == 2:
                return 1
            return 2

        self._bin = j_bin

        # Geminal seed: pick Kref pairs near HOMO/LUMO within CAS
        if self.m_cas >= 8:
            self.Kref: int = 4
        elif self.m_cas >= 6:
            self.Kref: int = 3
        else:
            self.Kref: int = 2
        occ_cas = [p for p in self.cas_spatial if p < self.hf_occ_pairs]
        vir_cas = [p for p in self.cas_spatial if p >= self.hf_occ_pairs]
        if len(occ_cas) == 0:
            occ_cas = self.cas_spatial[: max(1, len(self.cas_spatial) // 2)]
        if len(vir_cas) == 0:
            vir_cas = self.cas_spatial[max(0, len(self.cas_spatial) // 2) :]
        occ_cas = list(reversed(occ_cas))
        self.geminal_pairs: List[Tuple[int, int]] = []
        for k in range(self.Kref):
            o = occ_cas[min(k, len(occ_cas) - 1)]
            v = vir_cas[min(k, len(vir_cas) - 1)]
            if o != v:
                self.geminal_pairs.append((o, v))
        self.Kref = len(self.geminal_pairs)

        # Parameter indexing layout
        idx = 0
        # UB exchange per layer (two matchings)
        self._start_ub = idx
        self._count_ub_per_layer = self.n_match_pairs_total
        idx += self.n_layers * self._count_ub_per_layer
        # UA exchange per layer
        self._start_ua = idx
        self._count_ua_per_layer = self.n_match_pairs_total
        idx += self.n_layers * self._count_ua_per_layer
        # Jastrow bins (shared across layers)
        self._start_lpre = idx
        idx += self.bj_bins
        self._start_lpost = idx
        idx += self.bj_bins
        # Upair2 per layer: [eta1, zeta1, eta2, zeta2]
        self._start_pair2 = idx
        self._count_pair2_per_layer = 4
        idx += self.n_layers * self._count_pair2_per_layer
        # Ubridge per CAS orbital: [Theta_P, Lambda_P]
        self._start_bridge = idx
        self._count_bridge_per_P = 2
        idx += self.m_cas * self._count_bridge_per_P
        # Geminal: per pair [gamma_k, delta_k]
        self._start_gem = idx
        self._count_gem_per_k = 2
        idx += self.Kref * self._count_gem_per_k
        # CAS-LR tail: [mu_mid, mu_far]
        self._start_lr = idx
        idx += 2

        self.n_params = idx

    # Helpers to slice params
    def _ub_angle(self, params: qml.numpy.ndarray, layer: int, j: int) -> float:
        return params[self._start_ub + layer * self._count_ub_per_layer + j]

    def _ua_angle(self, params: qml.numpy.ndarray, layer: int, j: int) -> float:
        return params[self._start_ua + layer * self._count_ua_per_layer + j]

    def _lambda_pre(self, params: qml.numpy.ndarray, b: int) -> float:
        return params[self._start_lpre + b]

    def _lambda_post(self, params: qml.numpy.ndarray, b: int) -> float:
        return params[self._start_lpost + b]

    def _pair2_params(self, params: qml.numpy.ndarray, layer: int) -> Tuple[float, float, float, float]:
        base = self._start_pair2 + layer * self._count_pair2_per_layer
        return params[base + 0], params[base + 1], params[base + 2], params[base + 3]

    def _bridge_params_for_P(self, params: qml.numpy.ndarray, p_index: int) -> Tuple[float, float]:
        base = self._start_bridge + p_index * self._count_bridge_per_P
        return params[base + 0], params[base + 1]

    def _geminal_params(self, params: qml.numpy.ndarray, k: int) -> Tuple[float, float]:
        base = self._start_gem + k * self._count_gem_per_k
        return params[base + 0], params[base + 1]

    def _lr_params(self, params: qml.numpy.ndarray) -> Tuple[float, float]:
        return params[self._start_lr + 0], params[self._start_lr + 1]

    # Primitive blocks
    def _xy_spin_restricted(self, phi: float, p: int, q: int) -> None:
        qa = self._w_alpha(p)
        qb = self._w_alpha(q)
        ra = self._w_beta(p)
        rb = self._w_beta(q)
        if qa < self.n_qubits and qb < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[qa, qb])
        if ra < self.n_qubits and rb < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[ra, rb])

    def _zz_density_pair(self, lam: float, p: int, q: int) -> None:
        qa = self._w_alpha(p)
        qb = self._w_alpha(q)
        ra = self._w_beta(p)
        rb = self._w_beta(q)
        if qa < self.n_qubits and qb < self.n_qubits:
            qml.IsingZZ(phi=lam, wires=[qa, qb])
        if ra < self.n_qubits and rb < self.n_qubits:
            qml.IsingZZ(phi=lam, wires=[ra, rb])

    def _pair_lock(self, zeta: float, p: int) -> None:
        qa = self._w_alpha(p)
        qb = self._w_beta(p)
        if qa < self.n_qubits and qb < self.n_qubits:
            qml.IsingZZ(phi=zeta, wires=[qa, qb])

    def _double_excitation_spin_pair(self, gamma: float, o: int, v: int) -> None:
        wires = [self._w_alpha(o), self._w_beta(o), self._w_alpha(v), self._w_beta(v)]
        if all(w < self.n_qubits for w in wires):
            qml.DoubleExcitation(phi=gamma, wires=wires)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ-BE+2dwLR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # RHF reference
        qml.BasisState(state=self._hf_state, wires=list(range(self.n_qubits)))

        # Geminal seed
        for k, (o, v) in enumerate(self.geminal_pairs):
            gamma_k, delta_k = self._geminal_params(params, k)
            self._double_excitation_spin_pair(gamma=gamma_k, o=o, v=v)
            self._pair_lock(zeta=delta_k, p=o)
            self._pair_lock(zeta=delta_k, p=v)

        # Layers
        for ell in range(self.n_layers):
            # UB exchange (two disjoint matchings)
            j = 0
            for (p, q) in self.matching_even:
                phi = self._ub_angle(params, ell, j)
                self._xy_spin_restricted(phi=phi, p=p, q=q)
                j += 1
            for (p, q) in self.matching_odd:
                phi = self._ub_angle(params, ell, j)
                self._xy_spin_restricted(phi=phi, p=p, q=q)
                j += 1

            # UJpre over spatial and bridge edges (bridge scaled by normalized weights)
            for (p, q) in self.P_spatial:
                d = abs(p - q)
                b = self._bin(d)
                lam = self._lambda_pre(params, b)
                self._zz_density_pair(lam=lam, p=p, q=q)
            for (p, q) in self.B_bridge:
                d = abs(p - q)
                b = self._bin(d)
                lam = self._lambda_pre(params, b)
                if p in self.cas_spatial and q not in self.cas_spatial:
                    w = self.bridge_weights.get((p, q), 0.0)
                elif q in self.cas_spatial and p not in self.cas_spatial:
                    w = self.bridge_weights.get((q, p), 0.0)
                else:
                    w = 1.0
                if w != 0.0:
                    self._zz_density_pair(lam=lam * w, p=p, q=q)

            # Upair2 on CAS shells (XY + on-site pair locks)
            eta1, z1, eta2, z2 = self._pair2_params(params, ell)
            for (p, q) in self.shell1_pairs:
                self._xy_spin_restricted(phi=eta1, p=p, q=q)
                self._pair_lock(zeta=z1, p=p)
                self._pair_lock(zeta=z1, p=q)
            for (p, q) in self.shell2_pairs:
                self._xy_spin_restricted(phi=eta2, p=p, q=q)
                self._pair_lock(zeta=z2, p=p)
                self._pair_lock(zeta=z2, p=q)

            # Ubridge: per CAS orbital P to top-k env neighbors with weights
            for iP, P in enumerate(self.cas_spatial):
                theta_P, lambda_P = self._bridge_params_for_P(params, iP)
                for Q in self.bridge_neighbors.get(P, []):
                    w = self.bridge_weights.get((P, Q), 0.0)
                    if w == 0.0:
                        continue
                    self._xy_spin_restricted(phi=theta_P * w, p=P, q=Q)
                    self._zz_density_pair(lam=lambda_P * w, p=P, q=Q)

            # UA exchange
            j = 0
            for (p, q) in self.matching_even:
                theta = self._ua_angle(params, ell, j)
                self._xy_spin_restricted(phi=theta, p=p, q=q)
                j += 1
            for (p, q) in self.matching_odd:
                theta = self._ua_angle(params, ell, j)
                self._xy_spin_restricted(phi=theta, p=p, q=q)
                j += 1

            # UJpost over spatial pairs only
            for (p, q) in self.P_spatial:
                d = abs(p - q)
                b = self._bin(d)
                lam = self._lambda_post(params, b)
                self._zz_density_pair(lam=lam, p=p, q=q)

            # CAS long-range tail (layers >= 2) with distance kernel K(d) = 1/(d+eps)^2
            if ell >= 1 and self.m_cas >= 2:
                mu_mid, mu_far = self._lr_params(params)
                for i in range(self.m_cas):
                    for j2 in range(i + 1, self.m_cas):
                        p = self.cas_spatial[i]
                        q = self.cas_spatial[j2]
                        d = abs(p - q)
                        if d >= 3:
                            Kd = 1.0 / ((d + self.lr_eps) ** 2)
                            if 3 <= d <= 4:
                                lam = mu_mid * Kd
                            else:
                                lam = mu_far * Kd
                            if lam != 0.0:
                                self._zz_density_pair(lam=lam, p=p, q=q)

    # Optional helper: provide a high-quality default parameter vector
    def default_params(self, seed: Optional[int] = 7) -> np.ndarray:
        rng = np.random.default_rng(seed)
        p = np.zeros(self.n_params, dtype=float)
        idx = 0
        # UB angles
        for _ in range(self.n_layers * self._count_ub_per_layer):
            p[idx] = rng.uniform(0.0, 0.08)
            idx += 1
        # UA angles
        for _ in range(self.n_layers * self._count_ua_per_layer):
            p[idx] = rng.uniform(0.0, 0.08)
            idx += 1
        # lambda_pre bins
        for _ in range(self.bj_bins):
            p[idx] = rng.uniform(0.0, 0.08)
            idx += 1
        # lambda_post bins
        for _ in range(self.bj_bins):
            p[idx] = rng.uniform(0.0, 0.08)
            idx += 1
        # Upair2 per layer (eta1, z1, eta2, z2)
        for _ in range(self.n_layers):
            p[idx + 0] = rng.uniform(0.0, 0.08)
            p[idx + 1] = rng.uniform(0.0, 0.06)
            p[idx + 2] = rng.uniform(0.0, 0.08)
            p[idx + 3] = rng.uniform(0.0, 0.06)
            idx += 4
        # Bridge per CAS orbital (Theta_P, Lambda_P)
        for _ in range(self.m_cas):
            p[idx + 0] = rng.uniform(0.0, 0.08)
            p[idx + 1] = rng.uniform(0.0, 0.08)
            idx += 2
        # Geminal (gamma_k in [0.06,0.10], delta_k in [0,0.05])
        for _ in range(self.Kref):
            p[idx + 0] = rng.uniform(0.06, 0.10)
            p[idx + 1] = rng.uniform(0.0, 0.05)
            idx += 2
        # LR tail (mu_mid, mu_far) in [0,0.03]
        p[idx + 0] = rng.uniform(0.0, 0.03)
        p[idx + 1] = rng.uniform(0.0, 0.03)
        return p
