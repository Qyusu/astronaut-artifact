from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class RETDBB_LR(BaseVQEAnsatz):
    """Reverted Echo with Toggled Diagonals, Bond-Targeted Bridges, and Lightweight Long-Range Density (RETDBB-LR).

    Macro-layer ordering (per layer): UB -> U~J_short -> Udimer -> Upair2 -> Ubridge-CAS -> Ubridge-Bond -> UA -> U~J_short -> U~J_LR.
    Includes a geminal seed prior to all layers. All toggling frames use a fixed beta = pi/4.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian
        layers: number of macro-layers L (default: 3)
        beta: fixed toggle frame angle in radians (default: pi/4)
        n_jastrow_bins: number of distance bins for short-range Jastrow (default: 3)
        kbridge_cas: number of env neighbors per CAS orbital (default: 2)
        kbridge_bond: number of env neighbors per bond for bond-targeted bridges (default: 2)
        num_shells: number of CAS shells in Upair2 (default: 2)
        Kref: number of geminal seed occupied–virtual pairs (default: auto)
        include_backbone_dimers: whether to include mandatory σ/π bond backbone (default: True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        beta: Optional[float] = None,
        n_jastrow_bins: int = 3,
        kbridge_cas: int = 2,
        kbridge_bond: int = 2,
        num_shells: int = 2,
        Kref: Optional[int] = None,
        include_backbone_dimers: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system info (allowed API only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.nelec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.beta: float = float(qml.numpy.pi / 4.0 if beta is None else beta)
        self.n_jastrow_bins: int = max(1, int(n_jastrow_bins))
        self.kbridge_cas: int = max(0, int(kbridge_cas))
        self.kbridge_bond: int = max(0, int(kbridge_bond))
        self.num_shells: int = max(1, int(num_shells))
        self.include_backbone_dimers: bool = bool(include_backbone_dimers)

        # Spin wire helpers (interleaved ordering: [P_up, P_dn])
        self._up = lambda P: 2 * P
        self._dn = lambda P: 2 * P + 1

        # RHF occupation partition (assumes ordered spin-orbitals)
        n_occ_spin = min(self.nelec, self.n_spin_orb)
        self.n_occ_spatial: int = max(0, n_occ_spin // 2)

        # Active-space (CAS) heuristic: frontier window; enforce 4 <= mCAS <= floor(m/2) when possible
        m = self.n_spatial
        lower = 4
        upper = max(1, m // 2)
        target = max(lower, m // 4)
        mCAS = min(max(target, lower), upper)
        mCAS = min(mCAS, m)
        if mCAS % 2 == 1:
            mCAS = max(2, mCAS - 1)
        if m <= 2:
            mCAS = m
        self.mCAS: int = max(2, min(mCAS, m))

        # Build CAS: mix last occupieds and first virtuals
        occ_spat = list(range(self.n_occ_spatial))
        virt_spat = list(range(self.n_occ_spatial, m))
        n_from_occ = min(len(occ_spat), self.mCAS // 2)
        n_from_virt = self.mCAS - n_from_occ
        occ_sel = occ_spat[-n_from_occ:] if n_from_occ > 0 else []
        virt_sel = virt_spat[:n_from_virt] if n_from_virt > 0 else []
        cas = sorted(list(dict.fromkeys(occ_sel + virt_sel)))
        while len(cas) < self.mCAS:
            cand = len(cas)
            if cand < m and cand not in cas:
                cas.append(cand)
            else:
                break
        self.cas_orbitals: List[int] = sorted(cas)[: self.mCAS]
        self.env_orbitals: List[int] = [p for p in range(m) if p not in self.cas_orbitals]

        # Geminal seed pairs (frontier occupied-virtual)
        n_virt_spatial = max(0, m - self.n_occ_spatial)
        auto_Kref = min(2, n_virt_spatial, self.n_occ_spatial)
        self.Kref: int = int(auto_Kref if Kref is None else max(0, min(int(Kref), max(0, auto_Kref))))
        self.ref_pairs: List[Tuple[int, int]] = []
        for k in range(self.Kref):
            o = self.n_occ_spatial - 1 - k
            v = self.n_occ_spatial + k
            if 0 <= o < m and 0 <= v < m and o < v:
                self.ref_pairs.append((o, v))

        # Mandatory bond backbone dimers near frontier (up to 3 disjoint)
        self.bonds: List[Tuple[int, int]] = []
        if self.include_backbone_dimers and m >= 2:
            used: set = set()
            cand: List[Tuple[int, int]] = []
            if 0 <= self.n_occ_spatial - 1 < m and 0 <= self.n_occ_spatial < m:
                cand.append((self.n_occ_spatial - 1, self.n_occ_spatial))
            if self.n_occ_spatial - 2 >= 0 and self.n_occ_spatial - 1 >= 0:
                cand.append((self.n_occ_spatial - 2, self.n_occ_spatial - 1))
            if self.n_occ_spatial + 1 < m and self.n_occ_spatial < m:
                cand.append((self.n_occ_spatial, self.n_occ_spatial + 1))
            for (a, b) in cand:
                if a in used or b in used or a == b or a < 0 or b < 0 or a >= m or b >= m:
                    continue
                self.bonds.append((min(a, b), max(a, b)))
                used.add(a)
                used.add(b)
                if len(self.bonds) >= 3:
                    break

        # XY matchings over spatial chain: even and odd neighbors (two disjoint matchings per spin)
        def even_pairs(n: int) -> List[Tuple[int, int]]:
            return [(i, i + 1) for i in range(0, n - 1, 2)]

        def odd_pairs(n: int) -> List[Tuple[int, int]]:
            return [(i, i + 1) for i in range(1, n - 1, 2)]

        self.xy_pairs: List[Tuple[int, int]] = even_pairs(m) + odd_pairs(m)
        self.perm_B: List[Tuple[int, int]] = even_pairs(m) + odd_pairs(m)
        self.perm_A: List[Tuple[int, int]] = odd_pairs(m) + even_pairs(m)

        # Short-range Jastrow bins by distance
        def j_bin(distance: int) -> int:
            if self.n_jastrow_bins == 1:
                return 0
            if self.n_jastrow_bins == 2:
                return 0 if distance == 1 else 1
            if distance == 1:
                return 0
            if distance in (2, 3):
                return 1
            return min(2, self.n_jastrow_bins - 1)

        self.jastrow_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_jastrow_bins)]
        for P in range(m):
            for Q in range(P + 1, m):
                b = j_bin(Q - P)
                self.jastrow_bins[b].append((P, Q))

        # Long-range Jastrow pairs and weights Kpq = 1/(d+eps)^2
        self.lr_pairs: List[Tuple[int, int, float]] = []
        eps_lr = 1e-9
        for P in range(m):
            for Q in range(P + 1, m):
                d = float(abs(Q - P))
                Kpq = 1.0 / ((d + 1.0) ** 2 + eps_lr)
                self.lr_pairs.append((P, Q, Kpq))

        # CAS shells for Upair2 (pair neighbors within CAS with different offsets)
        self.cas_shells: List[List[Tuple[int, int]]] = []
        for s in range(self.num_shells):
            pairs: List[Tuple[int, int]] = []
            for i in range(s, len(self.cas_orbitals) - 1, 2):
                P = self.cas_orbitals[i]
                Q = self.cas_orbitals[i + 1]
                if P != Q:
                    pairs.append((min(P, Q), max(P, Q)))
            self.cas_shells.append(pairs)

        # CAS–environment bridge weights per CAS orbital (top-k by simple proximity heuristic)
        self.bridges_cas: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_orbitals:
            cands: List[Tuple[int, float]] = []
            for Q in self.env_orbitals:
                d = abs(P - Q)
                w = 1.0 / float(d + 1) + 0.3 * float(qml.numpy.exp(-float(d)))
                cands.append((Q, w))
            cands.sort(key=lambda t: t[1], reverse=True)
            sel = cands[: self.kbridge_cas] if self.kbridge_cas > 0 else []
            norm = sum(w for _, w in sel) if sel else 1.0
            if norm == 0.0:
                norm = 1.0
            self.bridges_cas[P] = [(Q, w / norm) for Q, w in sel]

        # Bond-targeted bridges: weights per bond based on max(CAS-bridge weights) of endpoints
        self.bond_bridges: Dict[int, List[Tuple[int, float]]] = {}
        for bi, (bP, aP) in enumerate(self.bonds):
            cands: List[Tuple[int, float]] = []
            # Collect env candidates from union of CAS env lists and any remaining env
            envs = set(self.env_orbitals)
            for Q in envs:
                wb = 0.0
                wa = 0.0
                for (Qb, w) in self.bridges_cas.get(bP, []):
                    if Qb == Q:
                        wb = w
                        break
                for (Qa, w) in self.bridges_cas.get(aP, []):
                    if Qa == Q:
                        wa = w
                        break
                wBA = max(wb, wa)
                if wBA > 0.0:
                    cands.append((Q, wBA))
                else:
                    # fallback: distance-based tiny weight
                    dmin = min(abs(bP - Q), abs(aP - Q))
                    w_alt = 1.0 / float(dmin + 2)
                    cands.append((Q, w_alt))
            cands.sort(key=lambda t: t[1], reverse=True)
            sel = cands[: self.kbridge_bond] if self.kbridge_bond > 0 else []
            norm = sum(w for _, w in sel) if sel else 1.0
            if norm == 0.0:
                norm = 1.0
            self.bond_bridges[bi] = [(Q, w / norm) for Q, w in sel]

        # Parameter counting
        n_xy_pairs = len(self.xy_pairs)
        n_bonds = len(self.bonds)
        n_shell_params_per_layer = 2 * self.num_shells  # eta_s, zeta_s
        per_layer_params = 2 * n_xy_pairs + n_shell_params_per_layer  # UB phi + UA theta + Upair2 shell params

        n_geminal = 2 * len(self.ref_pairs)  # gamma_k, delta_k
        n_jastrow_short = self.n_jastrow_bins  # lambdas
        n_jastrow_lr = 1  # mu
        n_dimers = 2 * n_bonds  # chi_B, upsilon_B
        n_bridges_cas = 2 * len(self.cas_orbitals)  # Theta_P, Lambda_P
        n_bridges_bond = 2 * n_bonds  # Theta_B, Lambda_B

        self.n_params = (
            n_geminal
            + n_jastrow_short
            + n_jastrow_lr
            + n_dimers
            + n_bridges_cas
            + n_bridges_bond
            + self.layers * per_layer_params
        )

    # ----------------- Helper primitives -----------------
    def _xy_two_spin(self, P: int, Q: int, angle) -> None:
        """Spin-restricted XY (fermionic single excitation) on spatial pair (P, Q)."""
        if P == Q:
            return
        qml.FermionicSingleExcitation(weight=angle, wires=[self._up(P), self._up(Q)])
        qml.FermionicSingleExcitation(weight=angle, wires=[self._dn(P), self._dn(Q)])

    def _toggle_two_spin(self, P: int, Q: int, forward: bool = True) -> None:
        ang = self.beta if forward else -self.beta
        self._xy_two_spin(P, Q, ang)

    def _density_density(self, p: int, q: int, lam) -> None:
        """Implement exp(i lam n_p n_q)."""
        qml.PhaseShift(phi=lam / 2.0, wires=p)
        qml.PhaseShift(phi=lam / 2.0, wires=q)
        qml.PauliRot(theta=-lam / 2.0, pauli_word="ZZ", wires=[p, q])

    def _pairlock(self, P: int, lam) -> None:
        """exp(i lam n_{P_up} n_{P_dn})."""
        self._density_density(self._up(P), self._dn(P), lam)

    def _apply_perm(self, perm_pairs: List[Tuple[int, int]], inverse: bool = False) -> None:
        seq = list(reversed(perm_pairs)) if inverse else perm_pairs
        for (P, Q) in seq:
            if P == Q:
                continue
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._up(P), self._up(Q)])
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._dn(P), self._dn(Q)])

    # ----------------- Circuit -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """RETDBB-LR ansatz circuit.

        Args:
            params: flat parameter vector of length self.n_params
        """
        # RHF reference state
        n_occ_spin = min(self.nelec, self.n_spin_orb)
        for w in range(n_occ_spin):
            qml.X(wires=w)

        idx = 0
        # Geminal seed
        n_geminal = 2 * len(self.ref_pairs)
        gem = params[idx : idx + n_geminal]
        idx += n_geminal
        # Short-range Jastrow lambdas (shared)
        lams = params[idx : idx + self.n_jastrow_bins]
        idx += self.n_jastrow_bins
        # Long-range Jastrow mu (shared)
        mu = params[idx]
        idx += 1
        # Dimers (shared)
        Nb = len(self.bonds)
        chis = params[idx : idx + Nb]
        idx += Nb
        ups = params[idx : idx + Nb]
        idx += Nb
        # CAS bridges (shared)
        nP = len(self.cas_orbitals)
        Thetas_P = params[idx : idx + nP]
        idx += nP
        Lambdas_P = params[idx : idx + nP]
        idx += nP
        # Bond-targeted bridges (shared)
        Thetas_B = params[idx : idx + Nb]
        idx += Nb
        Lambdas_B = params[idx : idx + Nb]
        idx += Nb

        # Seed block U_gem
        for k, (o, v) in enumerate(self.ref_pairs):
            gamma_k = gem[2 * k + 0]
            delta_k = gem[2 * k + 1]
            self._xy_two_spin(o, v, gamma_k)
            self._toggle_two_spin(o, v, forward=True)
            self._pairlock(o, delta_k)
            self._pairlock(v, delta_k)
            self._toggle_two_spin(o, v, forward=False)

        n_xy_pairs = len(self.xy_pairs)

        for ell in range(self.layers):
            # UB(phi)
            self._apply_perm(self.perm_B, inverse=False)
            phis = params[idx : idx + n_xy_pairs]
            idx += n_xy_pairs
            for j, (P, Q) in enumerate(self.xy_pairs):
                self._xy_two_spin(P, Q, phis[j])
            self._apply_perm(self.perm_B, inverse=True)

            # Toggled short-range Jastrow U~J(lambda)
            for b in range(self.n_jastrow_bins):
                lam_b = lams[b]
                for (P, Q) in self.jastrow_bins[b]:
                    self._toggle_two_spin(P, Q, forward=True)
                    self._density_density(self._up(P), self._up(Q), lam_b)
                    self._density_density(self._dn(P), self._dn(Q), lam_b)
                    self._toggle_two_spin(P, Q, forward=False)

            # Udimer(chi_B, upsilon_B)
            for bi, (bP, aP) in enumerate(self.bonds):
                chi = chis[bi]
                upsilon = ups[bi]
                self._xy_two_spin(bP, aP, chi)
                self._toggle_two_spin(bP, aP, forward=True)
                self._pairlock(bP, upsilon)
                self._pairlock(aP, upsilon)
                self._toggle_two_spin(bP, aP, forward=False)

            # Upair2 per shell: (eta_s^{(ell)}, zeta_s^{(ell)})
            for s, shell_pairs in enumerate(getattr(self, "cas_shells", [])):
                eta_s = params[idx]
                zeta_s = params[idx + 1]
                idx += 2
                for (P, Q) in shell_pairs:
                    self._xy_two_spin(P, Q, eta_s)
                    self._toggle_two_spin(P, Q, forward=True)
                    self._pairlock(P, zeta_s)
                    self._pairlock(Q, zeta_s)
                    self._toggle_two_spin(P, Q, forward=False)

            # Ubridge-CAS({Theta_P, Lambda_P})
            for p_idx, P in enumerate(self.cas_orbitals):
                Theta_P = Thetas_P[p_idx]
                Lambda_P = Lambdas_P[p_idx]
                for (Q, w) in self.bridges_cas.get(P, []):
                    ang = Theta_P * w
                    lam = Lambda_P * w
                    self._xy_two_spin(P, Q, ang)
                    self._toggle_two_spin(P, Q, forward=True)
                    self._density_density(self._up(P), self._up(Q), lam)
                    self._density_density(self._dn(P), self._dn(Q), lam)
                    self._toggle_two_spin(P, Q, forward=False)

            # Ubridge-Bond({Theta_B, Lambda_B})
            for bi, (bP, aP) in enumerate(self.bonds):
                Theta_B = Thetas_B[bi]
                Lambda_B = Lambdas_B[bi]
                for (Q, w) in self.bond_bridges.get(bi, []):
                    ang = Theta_B * w
                    lam = Lambda_B * w
                    # XY bridges from both bond orbitals to Q
                    self._xy_two_spin(bP, Q, ang)
                    self._xy_two_spin(aP, Q, ang)
                    # Toggled density bridges: (n_b + n_a) n_Q via same-spin couplings
                    # b-Q term
                    self._toggle_two_spin(bP, Q, forward=True)
                    self._density_density(self._up(bP), self._up(Q), lam)
                    self._density_density(self._dn(bP), self._dn(Q), lam)
                    self._toggle_two_spin(bP, Q, forward=False)
                    # a-Q term
                    self._toggle_two_spin(aP, Q, forward=True)
                    self._density_density(self._up(aP), self._up(Q), lam)
                    self._density_density(self._dn(aP), self._dn(Q), lam)
                    self._toggle_two_spin(aP, Q, forward=False)

            # UA(theta)
            self._apply_perm(self.perm_A, inverse=False)
            thetas = params[idx : idx + n_xy_pairs]
            idx += n_xy_pairs
            for j, (P, Q) in enumerate(self.xy_pairs):
                self._xy_two_spin(P, Q, thetas[j])
            self._apply_perm(self.perm_A, inverse=True)

            # Toggled short-range Jastrow again
            for b in range(self.n_jastrow_bins):
                lam_b = lams[b]
                for (P, Q) in self.jastrow_bins[b]:
                    self._toggle_two_spin(P, Q, forward=True)
                    self._density_density(self._up(P), self._up(Q), lam_b)
                    self._density_density(self._dn(P), self._dn(Q), lam_b)
                    self._toggle_two_spin(P, Q, forward=False)

            # Lightweight long-range Jastrow U~J_LR(mu)
            if len(self.lr_pairs) > 0:
                for (P, Q, Kpq) in self.lr_pairs:
                    lam_lr = mu * Kpq
                    self._toggle_two_spin(P, Q, forward=True)
                    self._density_density(self._up(P), self._up(Q), lam_lr)
                    self._density_density(self._dn(P), self._dn(Q), lam_lr)
                    self._toggle_two_spin(P, Q, forward=False)

        return None
