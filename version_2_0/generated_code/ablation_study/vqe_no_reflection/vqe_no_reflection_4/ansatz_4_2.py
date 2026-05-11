from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DC_SE_BTB(BaseVQEAnsatz):
    """Dimer‑Centric Symmetric Echo with Bond‑Targeted Bridges and Long‑Range Density Channel (DC‑SE‑BTB).

    Features:
    - Identity-preserving XY exchange blocks with fSWAP scheduling (Π⋅XY⋅Π^{-1})
    - Symmetric ABA echo per macro-layer with split UB/UJ angles
    - Paired-XY composites within a compact CAS (with on-site pair-locks)
    - Per-CAS-orbital bridges and bond-targeted bridges into the environment
    - Bond-local dimer channels and a long-range density Jastrow
    - Spin-restricted, number-conserving; zero-parameter circuit equals identity

    Defaults chosen for high accuracy and robustness across molecules:
    L=3, BJ=3, kbridge=3, kbridge_bond=2, enable_shell3=False. All trainable angles should be
    initialized small (e.g., Uniform[0, 0.1]); geminal angles can be seeded from (clipped) MP2
    amplitudes externally by the optimization routine.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        L (int, optional): number of macro-layers (default: 3)
        BJ (int, optional): number of short-range Jastrow bins (default: 3)
        kbridge (int, optional): CAS-bridge neighbor count per CAS orbital (default: 3)
        kbridge_bond (int, optional): bond-targeted bridge neighbor count per bond (default: 2)
        longrange_epsilon (float, optional): epsilon in 1/(d+eps)^2 kernel (default: 1e-2)
        enable_shell3 (bool, optional): enable third CAS shell (default: False)
        Kref (Optional[int], optional): geminal seed pairs; if None, set automatically (default: None)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        kbridge_bond: int = 2,
        longrange_epsilon: float = 1e-2,
        enable_shell3: bool = False,
        Kref: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes and spin/spatial mapping
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin, int) or n_spin <= 0:
            n_spin = self.n_qubits
        self.n_spin_orbitals = n_spin
        m = self.hamiltonian.get_molecular_orbitals()
        if not isinstance(m, int) or m <= 0:
            m = max(1, self.n_spin_orbitals // 2)
        # Clamp spatial orbitals to available device wires/spin orbitals to avoid out-of-range wires
        m = int(max(1, min(m, self.n_spin_orbitals // 2, self.n_qubits // 2)))
        self.n_spatial_orbitals = m

        self.L = int(max(1, L))
        self.BJ = int(max(1, BJ))
        self.kbridge = int(max(0, kbridge))
        self.kbridge_bond = int(max(0, kbridge_bond))
        self.longrange_epsilon = float(longrange_epsilon)
        self.enable_shell3 = bool(enable_shell3)

        # Electron numbers; build RHF reference (closed-shell if even electrons)
        n_elec = self.hamiltonian.get_electrons()
        if not isinstance(n_elec, int) or n_elec < 0:
            n_elec = 0
        self.n_alpha = n_elec // 2
        self.n_beta = n_elec // 2
        self.n_occ_spatial = min(self.n_spatial_orbitals, self.n_alpha)

        # Spin wire map (interleaved α/β)
        self.alpha = lambda P: 2 * P
        self.beta = lambda P: 2 * P + 1

        # A/B matchings over spatial chain
        self.A_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(0, self.n_spatial_orbitals - 1, 2)]
        self.B_pairs: List[Tuple[int, int]] = [(i, i + 1) for i in range(1, self.n_spatial_orbitals - 1, 2)]

        # Short-range Jastrow binning on spatial-orbital distances
        self.jastrow_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.BJ)]
        def _bin_id(d: int) -> int:
            if self.BJ == 1:
                return 0
            if self.BJ == 2:
                return 0 if d == 1 else 1
            # BJ >= 3 default: [1], [2-3], [>=4]
            if d == 1:
                return 0
            if d <= 3:
                return 1
            return min(2, self.BJ - 1)
        for p in range(self.n_spatial_orbitals):
            for q in range(p + 1, self.n_spatial_orbitals):
                d = abs(p - q)
                self.jastrow_bins[_bin_id(d)].append((p, q))

        # Long-range kernel pairs Kpq = 1/(d+eps)^2
        self.lr_pairs: List[Tuple[int, int]] = []
        self.lr_weights: Dict[Tuple[int, int], float] = {}
        for p in range(self.n_spatial_orbitals):
            for q in range(p + 1, self.n_spatial_orbitals):
                d = abs(p - q)
                K = 1.0 / ((d + self.longrange_epsilon) ** 2)
                self.lr_pairs.append((p, q))
                self.lr_weights[(p, q)] = K

        # Compact CAS window around Fermi level
        act_orb = self.hamiltonian.get_active_orbitals()
        if isinstance(act_orb, int) and act_orb > 0:
            mCAS = min(act_orb, self.n_spatial_orbitals)
        else:
            occ = self.n_occ_spatial
            virt = self.n_spatial_orbitals - occ
            target = 2 * min(6, occ, virt)
            mCAS = min(self.n_spatial_orbitals, max(4, target))
        occ = self.n_occ_spatial
        n_occ_cas = min(occ, mCAS // 2)
        n_virt_cas = min(self.n_spatial_orbitals - occ, mCAS - n_occ_cas)
        self.cas_occ: List[int] = list(range(occ - n_occ_cas, occ))
        self.cas_virt: List[int] = list(range(occ, occ + n_virt_cas))
        self.cas_orbitals: List[int] = self.cas_occ + self.cas_virt
        self.mCAS = len(self.cas_orbitals)

        # CAS shells
        self.shell1_pairs: List[Tuple[int, int]] = []
        self.shell2_pairs: List[Tuple[int, int]] = []
        self.shell3_pairs: List[Tuple[int, int]] = []
        for i in range(self.mCAS - 1):
            self.shell1_pairs.append((self.cas_orbitals[i], self.cas_orbitals[i + 1]))
        for i in range(self.mCAS - 2):
            self.shell2_pairs.append((self.cas_orbitals[i], self.cas_orbitals[i + 2]))
        if self.enable_shell3:
            for i in range(self.mCAS - 3):
                self.shell3_pairs.append((self.cas_orbitals[i], self.cas_orbitals[i + 3]))

        # Environment set and CAS-bridge neighbors with normalized weights
        env = [p for p in range(self.n_spatial_orbitals) if p not in set(self.cas_orbitals)]
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        if self.kbridge > 0 and len(env) > 0:
            for P in self.cas_orbitals:
                cand = [(Q, abs(P - Q)) for Q in env]
                cand.sort(key=lambda x: x[1])
                chosen = cand[: self.kbridge]
                raw_w = [1.0 / ((d + self.longrange_epsilon) ** 2) for (_, d) in chosen]
                s = sum(raw_w) if raw_w else 1.0
                norm = [w / s for w in raw_w]
                self.bridge_neighbors[P] = [(chosen[i][0], norm[i]) for i in range(len(chosen))]
        else:
            for P in self.cas_orbitals:
                self.bridge_neighbors[P] = []

        # Dimer bonds (occupied-virtual within CAS). Limit to min(mCAS/2, 4)
        nbonds_max = min(len(self.cas_occ), len(self.cas_virt), max(0, self.mCAS // 2), 4)
        self.dimer_bonds: List[Tuple[int, int]] = []
        for i in range(nbonds_max):
            b = self.cas_occ[::-1][i]
            a = self.cas_virt[i]
            self.dimer_bonds.append((b, a))

        # Bond-targeted bridge neighbor lists per bond with weights \hat{W}_{BQ} ∝ max(\hat{W}_{bQ}, \hat{W}_{aQ})
        self.bond_bridge_neighbors: List[List[Tuple[int, float]]] = []
        if self.kbridge_bond > 0 and len(env) > 0:
            for (b, a) in self.dimer_bonds:
                cand = []
                for Q in env:
                    wb = 1.0 / ((abs(b - Q) + self.longrange_epsilon) ** 2)
                    wa = 1.0 / ((abs(a - Q) + self.longrange_epsilon) ** 2)
                    cand.append((Q, max(wb, wa)))
                cand.sort(key=lambda x: -x[1])
                chosen = cand[: self.kbridge_bond]
                s = sum(w for (_, w) in chosen) if chosen else 1.0
                norm = [(Q, w / s) for (Q, w) in chosen]
                self.bond_bridge_neighbors.append(norm)
        else:
            for _ in self.dimer_bonds:
                self.bond_bridge_neighbors.append([])

        # Geminal seed pairs (default: up to 2 top bonds if present)
        if Kref is None:
            self.Kref = min(2, len(self.dimer_bonds))
        else:
            self.Kref = max(0, min(int(Kref), len(self.dimer_bonds)))
        self.geminal_pairs: List[Tuple[int, int]] = self.dimer_bonds[: self.Kref]

        # ------------------- Parameter indexing layout -------------------
        self.idx_phi: List[List[int]] = []      # UB per-layer angles (B-matching)
        self.idx_theta: List[List[int]] = []    # UA per-layer angles (A-matching)
        self.idx_pair2: List[Tuple[int, int, int, int, Optional[int], Optional[int]]] = []  # per layer
        self.idx_lambda: List[int] = []         # Jastrow bins (shared)
        self.idx_mu: Optional[int] = None       # LR Jastrow scalar (shared)
        self.idx_bridge_cas: Dict[int, Tuple[int, int]] = {}  # P -> (ThetaP, LambdaP)
        self.idx_dimer: List[Tuple[int, int]] = []            # per bond: (chi_B, upsilon_B)
        self.idx_bridge_bond: List[Tuple[int, int]] = []      # per bond: (ThetaB, LambdaB)
        self.idx_geminal: List[Tuple[int, int]] = []          # seed pairs: (gamma_k, delta_k)

        idx = 0
        # UB (B-matching) per-layer
        NB = len(self.B_pairs)
        for _ in range(self.L):
            layer_idx = []
            for _p in range(NB):
                layer_idx.append(idx)
                idx += 1
            self.idx_phi.append(layer_idx)
        # UA (A-matching) per-layer
        NA = len(self.A_pairs)
        for _ in range(self.L):
            layer_idx = []
            for _p in range(NA):
                layer_idx.append(idx)
                idx += 1
            self.idx_theta.append(layer_idx)
        # Upair2 per-layer parameters (two shells; optional third)
        for _ in range(self.L):
            eta1 = idx; idx += 1
            zeta1 = idx; idx += 1
            eta2 = idx; idx += 1
            zeta2 = idx; idx += 1
            eta3 = None
            zeta3 = None
            if self.enable_shell3 and len(self.shell3_pairs) > 0:
                eta3 = idx; idx += 1
                zeta3 = idx; idx += 1
            self.idx_pair2.append((eta1, zeta1, eta2, zeta2, eta3, zeta3))
        # Jastrow lambda bins (shared)
        for _ in range(self.BJ):
            self.idx_lambda.append(idx)
            idx += 1
        # Long-range mu (shared)
        self.idx_mu = idx
        idx += 1
        # CAS bridge params per CAS orbital
        for P in self.cas_orbitals:
            th = idx; idx += 1
            la = idx; idx += 1
            self.idx_bridge_cas[P] = (th, la)
        # Dimer params per bond
        for _ in self.dimer_bonds:
            chi = idx; idx += 1
            ups = idx; idx += 1
            self.idx_dimer.append((chi, ups))
        # Bond-targeted bridge params per bond
        for _ in self.dimer_bonds:
            thB = idx; idx += 1
            laB = idx; idx += 1
            self.idx_bridge_bond.append((thB, laB))
        # Geminal seed params
        for _ in self.geminal_pairs:
            gam = idx; idx += 1
            delt = idx; idx += 1
            self.idx_geminal.append((gam, delt))

        self.n_params = idx

    # ============================= Helper primitives ============================= #
    def _apply_xy(self, angle: float, w0: int, w1: int) -> None:
        if qml.math.allclose(angle, 0.0):
            return
        qml.IsingXX(phi=angle, wires=[w0, w1])
        qml.IsingYY(phi=angle, wires=[w0, w1])

    def _apply_nn_phase(self, kappa: float, w0: int, w1: int) -> None:
        # Implements exp(i kappa n0 n1) up to global phase
        if qml.math.allclose(kappa, 0.0):
            return
        qml.RZ(phi=kappa / 2.0, wires=w0)
        qml.RZ(phi=kappa / 2.0, wires=w1)
        qml.IsingZZ(phi=-kappa / 2.0, wires=[w0, w1])

    def _apply_pair_lock(self, P: int, zeta: float) -> None:
        if qml.math.allclose(zeta, 0.0):
            return
        wa, wb = self.alpha(P), self.beta(P)
        qml.RZ(phi=zeta / 2.0, wires=wa)
        qml.RZ(phi=zeta / 2.0, wires=wb)
        qml.IsingZZ(phi=-zeta / 2.0, wires=[wa, wb])

    def _apply_summed_density_phase(self, kappa: float, P: int, Q: int) -> None:
        if qml.math.allclose(kappa, 0.0):
            return
        Pa, Pb = self.alpha(P), self.beta(P)
        Qa, Qb = self.alpha(Q), self.beta(Q)
        self._apply_nn_phase(kappa, Pa, Qa)
        self._apply_nn_phase(kappa, Pa, Qb)
        self._apply_nn_phase(kappa, Pb, Qa)
        self._apply_nn_phase(kappa, Pb, Qb)

    def _exchange_block(self, pairs: List[Tuple[int, int]], angles: List[float]) -> None:
        if len(pairs) == 0:
            return
        # Π forward
        for (P, Q) in pairs:
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self.alpha(P), self.alpha(Q)])
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self.beta(P), self.beta(Q)])
        # XY on pairs
        for (ang, (P, Q)) in zip(angles, pairs):
            if not qml.math.allclose(ang, 0.0):
                self._apply_xy(ang, self.alpha(P), self.alpha(Q))
                self._apply_xy(ang, self.beta(P), self.beta(Q))
        # Π^{-1}
        for (P, Q) in reversed(pairs):
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self.alpha(P), self.alpha(Q)])
            qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self.beta(P), self.beta(Q)])

    def _apply_dimer_half(self, params: qml.numpy.ndarray, split: float = 0.5) -> None:
        for i, (b, a) in enumerate(self.dimer_bonds):
            chi_idx, ups_idx = self.idx_dimer[i]
            chi = split * params[chi_idx]
            ups = split * params[ups_idx]
            if not qml.math.allclose(chi, 0.0):
                self._apply_xy(chi, self.alpha(b), self.alpha(a))
                self._apply_xy(chi, self.beta(b), self.beta(a))
            if not qml.math.allclose(ups, 0.0):
                self._apply_pair_lock(b, ups)
                self._apply_pair_lock(a, ups)

    def _apply_jastrow_half(self, params: qml.numpy.ndarray, split: float = 0.5) -> None:
        for j in range(self.BJ):
            lam = split * params[self.idx_lambda[j]]
            if qml.math.allclose(lam, 0.0):
                continue
            for (p, q) in self.jastrow_bins[j]:
                self._apply_summed_density_phase(lam, p, q)

    def _apply_lr_jastrow_half(self, params: qml.numpy.ndarray, split: float = 0.5) -> None:
        mu = split * params[self.idx_mu]
        if qml.math.allclose(mu, 0.0):
            return
        for (p, q) in self.lr_pairs:
            kappa = mu * self.lr_weights[(p, q)]
            if not qml.math.allclose(kappa, 0.0):
                self._apply_summed_density_phase(kappa, p, q)

    def _apply_pair2(self, params: qml.numpy.ndarray, layer: int) -> None:
        eta1, z1, eta2, z2, eta3, z3 = self.idx_pair2[layer]
        e1 = params[eta1]
        s1 = params[z1]
        e2 = params[eta2]
        s2 = params[z2]
        # shell 1
        if (not qml.math.allclose(e1, 0.0)) or (not qml.math.allclose(s1, 0.0)):
            for (P, Q) in self.shell1_pairs:
                if not qml.math.allclose(e1, 0.0):
                    self._apply_xy(e1, self.alpha(P), self.alpha(Q))
                    self._apply_xy(e1, self.beta(P), self.beta(Q))
                if not qml.math.allclose(s1, 0.0):
                    self._apply_pair_lock(P, s1)
                    self._apply_pair_lock(Q, s1)
        # shell 2
        if (not qml.math.allclose(e2, 0.0)) or (not qml.math.allclose(s2, 0.0)):
            for (P, Q) in self.shell2_pairs:
                if not qml.math.allclose(e2, 0.0):
                    self._apply_xy(e2, self.alpha(P), self.alpha(Q))
                    self._apply_xy(e2, self.beta(P), self.beta(Q))
                if not qml.math.allclose(s2, 0.0):
                    self._apply_pair_lock(P, s2)
                    self._apply_pair_lock(Q, s2)
        # optional shell 3
        if self.enable_shell3 and len(self.shell3_pairs) > 0 and eta3 is not None and z3 is not None:
            e3 = params[eta3]
            s3 = params[z3]
            if (not qml.math.allclose(e3, 0.0)) or (not qml.math.allclose(s3, 0.0)):
                for (P, Q) in self.shell3_pairs:
                    if not qml.math.allclose(e3, 0.0):
                        self._apply_xy(e3, self.alpha(P), self.alpha(Q))
                        self._apply_xy(e3, self.beta(P), self.beta(Q))
                    if not qml.math.allclose(s3, 0.0):
                        self._apply_pair_lock(P, s3)
                        self._apply_pair_lock(Q, s3)

    def _apply_bridges_cas(self, params: qml.numpy.ndarray) -> None:
        for P in self.cas_orbitals:
            th_idx, la_idx = self.idx_bridge_cas[P]
            ThetaP = params[th_idx]
            LambdaP = params[la_idx]
            if qml.math.allclose(ThetaP, 0.0) and qml.math.allclose(LambdaP, 0.0):
                continue
            for (Q, w_hat) in self.bridge_neighbors.get(P, []):
                angle = ThetaP * w_hat
                phase = LambdaP * w_hat
                if not qml.math.allclose(angle, 0.0):
                    self._apply_xy(angle, self.alpha(P), self.alpha(Q))
                    self._apply_xy(angle, self.beta(P), self.beta(Q))
                if not qml.math.allclose(phase, 0.0):
                    self._apply_summed_density_phase(phase, P, Q)

    def _apply_bridges_bond(self, params: qml.numpy.ndarray) -> None:
        for i, (b, a) in enumerate(self.dimer_bonds):
            thB_idx, laB_idx = self.idx_bridge_bond[i]
            ThetaB = params[thB_idx]
            LambdaB = params[laB_idx]
            if qml.math.allclose(ThetaB, 0.0) and qml.math.allclose(LambdaB, 0.0):
                continue
            for (Q, w_hat) in self.bond_bridge_neighbors[i]:
                angle = ThetaB * w_hat
                phase = LambdaB * w_hat
                if not qml.math.allclose(angle, 0.0):
                    # XY from both bond orbitals to Q
                    self._apply_xy(angle, self.alpha(b), self.alpha(Q))
                    self._apply_xy(angle, self.beta(b), self.beta(Q))
                    self._apply_xy(angle, self.alpha(a), self.alpha(Q))
                    self._apply_xy(angle, self.beta(a), self.beta(Q))
                if not qml.math.allclose(phase, 0.0):
                    # (n_b + n_a) n_Q = n_b n_Q + n_a n_Q
                    self._apply_summed_density_phase(phase, b, Q)
                    self._apply_summed_density_phase(phase, a, Q)

    def _apply_geminal(self, params: qml.numpy.ndarray) -> None:
        for i, (o, v) in enumerate(self.geminal_pairs):
            gam, delt = self.idx_geminal[i]
            g = params[gam]
            d = params[delt]
            if not qml.math.allclose(g, 0.0):
                self._apply_xy(g, self.alpha(o), self.alpha(v))
                self._apply_xy(g, self.beta(o), self.beta(v))
            if not qml.math.allclose(d, 0.0):
                self._apply_pair_lock(o, d)
                self._apply_pair_lock(v, d)

    # ============================= Circuit ============================= #
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DC-SE-BTB ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        # RHF reference |Phi_RHF>
        for P in range(self.n_occ_spatial):
            qml.PauliX(wires=self.alpha(P))
            qml.PauliX(wires=self.beta(P))

        # Geminal seed before first macro-layer
        self._apply_geminal(params)

        # Macro-layers with symmetric echo
        for l in range(self.L):
            # UB(φ/2)
            phi_half = [0.5 * params[i] for i in self.idx_phi[l]]
            self._exchange_block(self.B_pairs, phi_half)

            # Udimer(χ/2, υ/2)
            self._apply_dimer_half(params, split=0.5)

            # UJ(λ/2) and UJ^LR(μ/2)
            self._apply_jastrow_half(params, split=0.5)
            self._apply_lr_jastrow_half(params, split=0.5)

            # Upair2
            self._apply_pair2(params, layer=l)

            # Bridges: CAS and bond-targeted
            self._apply_bridges_cas(params)
            self._apply_bridges_bond(params)

            # UA(θ)
            theta_full = [params[i] for i in self.idx_theta[l]]
            self._exchange_block(self.A_pairs, theta_full)

            # Upair2 again
            self._apply_pair2(params, layer=l)

            # Udimer(χ/2, υ/2)
            self._apply_dimer_half(params, split=0.5)

            # UJ(λ/2) and UJ^LR(μ/2)
            self._apply_jastrow_half(params, split=0.5)
            self._apply_lr_jastrow_half(params, split=0.5)

            # Close with UB(φ/2)
            self._exchange_block(self.B_pairs, phi_half)
