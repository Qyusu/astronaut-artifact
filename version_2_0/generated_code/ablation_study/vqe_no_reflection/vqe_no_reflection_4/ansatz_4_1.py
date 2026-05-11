from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Silence third-party NumPy 2.0 deprecation warnings that are outside this code's control
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar",
    category=DeprecationWarning,
)


class SE_IDBLRJ(BaseVQEAnsatz):
    """Symmetric Echo with Identity-Preserving XY, Bond-Local Dimers, and Long-Range Jastrow (SE-IDBLRJ).

    This ansatz implements a symmetry-preserving, number-conserving, spin-restricted design with
    identity-preserving XY exchange blocks, bond-local dimer channels, short- and long-range
    Jastrow factors, paired-XY composites within a CAS, per-orbital bridges to the environment,
    and an initial geminal seed. It is independent of the number of qubits and adapts automatically
    from the Hamiltonian metadata available via the allowed API.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Default: 3
        BJ (int, optional): number of Jastrow distance bins. Default: 3
        kbridge (int, optional): number of bridge neighbors per CAS orbital. Default: 3
        longrange_epsilon (float, optional): epsilon for LR kernel 1/(d+eps)^2. Default: 1e-2
        enable_shell3 (bool, optional): enable a 3rd CAS shell in Upair2. Default: False
        Kref (Optional[int], optional): number of geminal reference pairs. If None, set automatically.
            Default: None
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        longrange_epsilon: float = 1e-2,
        enable_shell3: bool = False,
        Kref: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin, int) or n_spin <= 0:
            n_spin = self.n_qubits
        self.n_spin_orbitals = n_spin
        m_val = self.hamiltonian.get_molecular_orbitals()
        if not isinstance(m_val, int) or m_val <= 0:
            m_val = max(1, self.n_spin_orbitals // 2)
        # Clamp to available wires to avoid out-of-range wire indices
        max_m = min(self.n_spin_orbitals // 2, self.n_qubits // 2)
        self.n_spatial_orbitals = int(max(1, min(m_val, max_m)))

        self.L = int(max(1, L))
        self.BJ = int(max(1, BJ))
        self.kbridge = int(max(0, kbridge))
        self.longrange_epsilon = float(longrange_epsilon)
        self.enable_shell3 = bool(enable_shell3)

        # Electron count and RHF occupation (closed-shell assumption if even electrons)
        n_elec = self.hamiltonian.get_electrons()
        if not isinstance(n_elec, int) or n_elec < 0:
            n_elec = 0
        self.n_alpha = n_elec // 2
        self.n_beta = n_elec // 2
        self.n_occ_spatial = min(self.n_spatial_orbitals, self.n_alpha)

        # Helper lambdas for spin-wire mapping (alpha=2P, beta=2P+1)
        self.alpha = lambda P: 2 * P
        self.beta = lambda P: 2 * P + 1

        # Define A/B XY matchings over spatial-orbital chain
        self.A_pairs: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(0, self.n_spatial_orbitals - 1, 2)
        ]
        self.B_pairs: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(1, self.n_spatial_orbitals - 1, 2)
        ]

        # Short-range Jastrow binning based on chain distance
        self.jastrow_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.BJ)]
        def _bin_id(d: int) -> int:
            if self.BJ == 1:
                return 0
            if self.BJ == 2:
                return 0 if d == 1 else 1
            # BJ >= 3: default bins [1], [2-3], [>=4]
            if d == 1:
                return 0
            if d <= 3:
                return 1
            return min(2, self.BJ - 1)

        for p in range(self.n_spatial_orbitals):
            for q in range(p + 1, self.n_spatial_orbitals):
                d = abs(p - q)
                self.jastrow_bins[_bin_id(d)].append((p, q))

        # Long-range kernel weights Kpq = 1/(d+eps)^2 on spatial pairs
        self.lr_pairs: List[Tuple[int, int]] = []
        self.lr_weights: Dict[Tuple[int, int], float] = {}
        for p in range(self.n_spatial_orbitals):
            for q in range(p + 1, self.n_spatial_orbitals):
                d = abs(p - q)
                K = 1.0 / ((d + self.longrange_epsilon) ** 2)
                self.lr_pairs.append((p, q))
                self.lr_weights[(p, q)] = K

        # CAS selection using minimal metadata (choose window around Fermi)
        act_orb = self.hamiltonian.get_active_orbitals()
        if isinstance(act_orb, int) and act_orb > 0:
            mCAS = min(act_orb, self.n_spatial_orbitals)
        else:
            # Heuristic: balanced window around Fermi, bounded: 4 <= mCAS <= floor(m)
            occ = self.n_occ_spatial
            virt = self.n_spatial_orbitals - occ
            target = 2 * min(6, occ, virt)  # up to 12 if possible
            mCAS = min(self.n_spatial_orbitals, max(4, target))
        # Split CAS into top occupied and bottom virtual
        occ = self.n_occ_spatial
        n_occ_cas = min(occ, mCAS // 2)
        n_virt_cas = min(self.n_spatial_orbitals - occ, mCAS - n_occ_cas)
        self.cas_occ: List[int] = list(range(occ - n_occ_cas, occ))
        self.cas_virt: List[int] = list(range(occ, occ + n_virt_cas))
        self.cas_orbitals: List[int] = self.cas_occ + self.cas_virt
        self.mCAS = len(self.cas_orbitals)

        # CAS shells (by adjacency within CAS list)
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

        # Bridge neighbors from CAS to environment
        env = [p for p in range(self.n_spatial_orbitals) if p not in set(self.cas_orbitals)]
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        if self.kbridge > 0 and len(env) > 0:
            for P in self.cas_orbitals:
                cand = [(Q, abs(P - Q)) for Q in env]
                cand.sort(key=lambda x: x[1])
                chosen = cand[: self.kbridge]
                raw_w = [1.0 / ((d + self.longrange_epsilon) ** 2) for (_, d) in chosen]
                s = sum(raw_w) if len(raw_w) > 0 else 1.0
                norm = [w / s for w in raw_w]
                self.bridge_neighbors[P] = [
                    (chosen[i][0], norm[i]) for i in range(len(chosen))
                ]
        else:
            for P in self.cas_orbitals:
                self.bridge_neighbors[P] = []

        # Bond-local dimer pairs (occupied-virtual within CAS)
        nbonds_max = min(len(self.cas_occ), len(self.cas_virt), max(0, self.mCAS // 2))
        self.dimer_bonds: List[Tuple[int, int]] = []
        for i in range(nbonds_max):
            b = self.cas_occ[::-1][i]  # top occupied
            a = self.cas_virt[i]       # bottom virtual
            self.dimer_bonds.append((b, a))

        # Geminal reference pairs (default: 2 if available)
        if Kref is None:
            self.Kref = min(2, len(self.dimer_bonds))
        else:
            self.Kref = max(0, min(int(Kref), len(self.dimer_bonds)))
        self.geminal_pairs: List[Tuple[int, int]] = self.dimer_bonds[: self.Kref]

        # ------------------- Parameter indexing layout -------------------
        self.idx_phi: List[List[int]] = []  # UB per-layer angles (B-matching), split halves in circuit
        self.idx_theta: List[List[int]] = []  # UA per-layer angles (A-matching)
        self.idx_pair2: List[Tuple[int, int, int, int, Optional[int], Optional[int]]] = []
        # per-layer (eta1, zeta1, eta2, zeta2, [eta3, zeta3])
        self.idx_lambda: List[int] = []  # Jastrow bins (shared across layers/halves)
        self.idx_mu: Optional[int] = None  # LR Jastrow scalar (shared)
        self.idx_bridge: Dict[int, Tuple[int, int]] = {}  # P -> (ThetaP, LambdaP)
        self.idx_dimer: List[Tuple[int, int]] = []  # (chi_B, upsilon_B)
        self.idx_geminal: List[Tuple[int, int]] = []  # (gamma_k, delta_k)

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
        # Bridge parameters per CAS orbital
        for P in self.cas_orbitals:
            th = idx; idx += 1
            la = idx; idx += 1
            self.idx_bridge[P] = (th, la)
        # Dimer (shared)
        for _ in self.dimer_bonds:
            chi = idx; idx += 1
            ups = idx; idx += 1
            self.idx_dimer.append((chi, ups))
        # Geminal seed
        for _ in self.geminal_pairs:
            gam = idx; idx += 1
            delt = idx; idx += 1
            self.idx_geminal.append((gam, delt))

        self.n_params = idx

    # ============================= Helper primitives ============================= #
    def _apply_xy(self, angle, w0: int, w1: int) -> None:
        # e^{-i angle/2 (XX+YY)} = XX(angle) YY(angle) since [XX,YY]=0
        qml.IsingXX(phi=angle, wires=[w0, w1])
        qml.IsingYY(phi=angle, wires=[w0, w1])

    def _apply_nn_phase(self, kappa, w0: int, w1: int) -> None:
        # Implements exp(i kappa n0 n1) up to global phase via RZ and ZZ
        qml.RZ(phi=kappa / 2.0, wires=w0)
        qml.RZ(phi=kappa / 2.0, wires=w1)
        qml.IsingZZ(phi=-kappa / 2.0, wires=[w0, w1])

    def _apply_pair_lock(self, P: int, zeta) -> None:
        # exp(i zeta n_{Pα} n_{Pβ})
        wa, wb = self.alpha(P), self.beta(P)
        qml.RZ(phi=zeta / 2.0, wires=wa)
        qml.RZ(phi=zeta / 2.0, wires=wb)
        qml.IsingZZ(phi=-zeta / 2.0, wires=[wa, wb])

    def _apply_summed_density_phase(self, kappa, P: int, Q: int) -> None:
        # exp(i kappa (nPα+nPβ)(nQα+nQβ)) = prod over s,t in {α,β} exp(i kappa n_{Ps} n_{Qt})
        Pa, Pb = self.alpha(P), self.beta(P)
        Qa, Qb = self.alpha(Q), self.beta(Q)
        self._apply_nn_phase(kappa, Pa, Qa)
        self._apply_nn_phase(kappa, Pa, Qb)
        self._apply_nn_phase(kappa, Pb, Qa)
        self._apply_nn_phase(kappa, Pb, Qb)

    def _exchange_block(self, pairs: List[Tuple[int, int]], angles) -> None:
        # Identity-preserving: Π (fSWAPs) -> XY -> Π^{-1}
        if len(pairs) == 0:
            return
        # Π: forward fSWAPs
        for (P, Q) in pairs:
            qml.FermionicSWAP(phi=math.pi, wires=[self.alpha(P), self.alpha(Q)])
            qml.FermionicSWAP(phi=math.pi, wires=[self.beta(P), self.beta(Q)])
        # XY on each pair (α/β tied)
        for (angle, (P, Q)) in zip(angles, pairs):
            self._apply_xy(angle, self.alpha(P), self.alpha(Q))
            self._apply_xy(angle, self.beta(P), self.beta(Q))
        # Π^{-1}: reverse fSWAPs
        for (P, Q) in reversed(pairs):
            qml.FermionicSWAP(phi=math.pi, wires=[self.alpha(P), self.alpha(Q)])
            qml.FermionicSWAP(phi=math.pi, wires=[self.beta(P), self.beta(Q)])

    def _apply_dimer_half(self, params, split: float = 0.5) -> None:
        # Udimer with split angles (χ/2, υ/2)
        for (i, (b, a)) in enumerate(self.dimer_bonds):
            chi_idx, ups_idx = self.idx_dimer[i]
            chi = split * params[chi_idx]
            ups = split * params[ups_idx]
            self._apply_xy(chi, self.alpha(b), self.alpha(a))
            self._apply_xy(chi, self.beta(b), self.beta(a))
            self._apply_pair_lock(b, ups)
            self._apply_pair_lock(a, ups)

    def _apply_jastrow_half(self, params, split: float = 0.5) -> None:
        # Short-range Jastrow with BJ bins, split across echo halves
        for j in range(self.BJ):
            lam = split * params[self.idx_lambda[j]]
            for (p, q) in self.jastrow_bins[j]:
                self._apply_summed_density_phase(lam, p, q)

    def _apply_lr_jastrow_half(self, params, split: float = 0.5) -> None:
        # Long-range Jastrow with kernel weights, split across echo halves
        mu = split * params[self.idx_mu]
        for (p, q) in self.lr_pairs:
            kappa = mu * self.lr_weights[(p, q)]
            self._apply_summed_density_phase(kappa, p, q)

    def _apply_pair2(self, params, layer: int) -> None:
        # Two-shell paired-XY composite with on-site pair lock; optional third shell
        eta1, z1, eta2, z2, eta3, z3 = self.idx_pair2[layer]
        e1 = params[eta1]
        s1 = params[z1]
        e2 = params[eta2]
        s2 = params[z2]
        # shell 1
        for (P, Q) in self.shell1_pairs:
            self._apply_xy(e1, self.alpha(P), self.alpha(Q))
            self._apply_xy(e1, self.beta(P), self.beta(Q))
            self._apply_pair_lock(P, s1)
            self._apply_pair_lock(Q, s1)
        # shell 2
        for (P, Q) in self.shell2_pairs:
            self._apply_xy(e2, self.alpha(P), self.alpha(Q))
            self._apply_xy(e2, self.beta(P), self.beta(Q))
            self._apply_pair_lock(P, s2)
            self._apply_pair_lock(Q, s2)
        # optional shell 3
        if self.enable_shell3 and len(self.shell3_pairs) > 0 and eta3 is not None and z3 is not None:
            e3 = params[eta3]
            s3 = params[z3]
            for (P, Q) in self.shell3_pairs:
                self._apply_xy(e3, self.alpha(P), self.alpha(Q))
                self._apply_xy(e3, self.beta(P), self.beta(Q))
                self._apply_pair_lock(P, s3)
                self._apply_pair_lock(Q, s3)

    def _apply_bridges(self, params) -> None:
        # Per-CAS-orbital bridges to env: XY with ΘP * ŴPQ and ZZ-density with ΛP * ŴPQ
        for P in self.cas_orbitals:
            th_idx, la_idx = self.idx_bridge[P]
            ThetaP = params[th_idx]
            LambdaP = params[la_idx]
            for (Q, w_hat) in self.bridge_neighbors.get(P, []):
                angle = ThetaP * w_hat
                phase = LambdaP * w_hat
                self._apply_xy(angle, self.alpha(P), self.alpha(Q))
                self._apply_xy(angle, self.beta(P), self.beta(Q))
                self._apply_summed_density_phase(phase, P, Q)

    def _apply_geminal(self, params) -> None:
        # Geminal seed over selected (o,v) pairs
        for i, (o, v) in enumerate(self.geminal_pairs):
            gam, delt = self.idx_geminal[i]
            g = params[gam]
            d = params[delt]
            self._apply_xy(g, self.alpha(o), self.alpha(v))
            self._apply_xy(g, self.beta(o), self.beta(v))
            self._apply_pair_lock(o, d)
            self._apply_pair_lock(v, d)

    # ============================= Circuit ============================= #
    def circuit(self, params) -> None:
        """Define the SE-IDBLRJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        # 0) Prepare RHF reference |Phi_RHF>
        for P in range(self.n_occ_spatial):
            qml.PauliX(wires=self.alpha(P))
            qml.PauliX(wires=self.beta(P))

        # Geminal seed before first macro-layer
        self._apply_geminal(params)

        # Macro-layers with symmetric ABA echo around shared Jastrow
        for l in range(self.L):
            # UB half (φ/2)
            phi_half = [0.5 * params[i] for i in self.idx_phi[l]]
            self._exchange_block(self.B_pairs, phi_half)

            # Udimer(χ/2, υ/2)
            self._apply_dimer_half(params, split=0.5)

            # UJ(λ/2) and UJ^LR(μ/2)
            self._apply_jastrow_half(params, split=0.5)
            self._apply_lr_jastrow_half(params, split=0.5)

            # Upair2(η, ζ)
            self._apply_pair2(params, layer=l)

            # Ubridge(ΘP, ΛP)
            self._apply_bridges(params)

            # UA(θ)
            theta_full = [params[i] for i in self.idx_theta[l]]
            self._exchange_block(self.A_pairs, theta_full)

            # Upair2 again (reuse same angles)
            self._apply_pair2(params, layer=l)

            # Udimer(χ/2, υ/2) again
            self._apply_dimer_half(params, split=0.5)

            # UJ(λ/2) and UJ^LR(μ/2) again
            self._apply_jastrow_half(params, split=0.5)
            self._apply_lr_jastrow_half(params, split=0.5)

            # Close with UB(φ/2)
            self._exchange_block(self.B_pairs, phi_half)
