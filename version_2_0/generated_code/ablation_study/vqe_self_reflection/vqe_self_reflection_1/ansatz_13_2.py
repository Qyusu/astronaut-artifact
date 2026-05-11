from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class PCXYLockOVSeedGHNLCrossEcho(BaseVQEAnsatz):
    """PC–XYLock-OVSeed-GHNL + Cross-Echo (Global Sharing, Class×Shell Ties)

    Number-conserving XY ansatz with:
      - Seed same-spin XY matchings (odd/even) + OV-only untied seed edges.
      - Pre-geminal half-sweep with DoubleExcitation on spatial pairs.
      - L palindromic blocks: one global nonlocal stage, locals+banded mixers,
        shared-parameter EX by class×shell, cross-echo with SPB-like ZZ ring,
        MGJ (geminal–Jastrow) micro-echo, and pair-Z.

    Hyperparameters (auto, with overrides):
      - L: palindromic block count (default from active size, clamped [1,4]).
      - D: distance shells for shared EX/Jastrow (default ~log2(N_orb), clamped [2,6]).
      - w: band-width for U_BG same-spin banded XY (default ~0.2·N_orb, cap 6).
      - deg_ex: degree cap per spatial orbital in shared EX (default min(log2(N_orb),6)).
      - K_OV: #virtuals per occupied in OV seed (default 1).
      - alpha_k_gem: scaling to set k_gem (default 0.15; halved if CT-F12 on).
      - use_ct_f12: if True, reduce geminal/nonlocal burden via smaller k_gem.
      - nl_mode: nonlocal stage, one of {"expander","butterfly","analogue"}.
      - enable_spb: enable Cross-Echo SPB-style ZZ ring (default True; forced off for 2e).

    Parameter layout (trainable):
      [ s1, s2,
        theta_OV[|OV_seed_edges|],
        varphi_gem_pre[|G|],
        nl_params[nl_param_count],
        xi_locals[n_spatial],
        gamma_BG[w],
        Theta_EX[3*D],
        lambda_spb[1 if enabled],
        varphi_gem_mgj[|G|],
        chi_jastrow[D],
        xi_pairZZ[1] ]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        D: Optional[int] = None,
        w: Optional[int] = None,
        deg_ex: Optional[int] = None,
        K_OV: int = 1,
        alpha_k_gem: float = 0.15,
        use_ct_f12: bool = False,
        nl_mode: str = "expander",
        enable_spb: Optional[bool] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from Hamiltonian (using only allowed getters)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        try:
            so_act = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            try:
                so_act = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                so_act = self.n_qubits

        self.n_e_active = max(0, n_e)
        # Assume spin-ordering [pα,pβ] per spatial orbital
        self.n_spatial = max(1, self.n_qubits // 2)
        self.n_occ_spatial = max(0, min(self.n_spatial, self.n_e_active // 2))

        # Hyperparameters (auto rules with caps)
        if L is None:
            # mild growth with active size
            if self.n_spatial <= 4:
                L = 1
            elif self.n_spatial <= 10:
                L = 2
            else:
                L = 3
            L = max(1, min(4, L))
        self.L = int(L)

        if D is None:
            D = max(2, min(6, int(math.ceil(math.log2(max(2, self.n_spatial))))))
        self.D = int(D)

        if w is None:
            w = max(1, min(6, int(math.ceil(0.2 * self.n_spatial))))
        self.w = int(w)

        if deg_ex is None:
            deg_ex = max(1, min(6, int(math.ceil(math.log2(max(2, self.n_spatial))))))
        self.deg_ex = int(deg_ex)

        # k_gem via alpha scaling; reduce if CT-F12 enabled
        alpha = max(0.05, float(alpha_k_gem))
        if use_ct_f12:
            alpha *= 0.5
        self.k_gem = max(1, min(self.n_spatial - 1, int(math.ceil(alpha * self.n_spatial))))
        self.use_ct_f12 = bool(use_ct_f12)

        self.K_OV = int(max(0, K_OV))
        assert nl_mode in {"expander", "butterfly", "analogue"}
        self.nl_mode = nl_mode

        # Two-electron safeguard: disable SPB and strengthen geminals
        if enable_spb is None:
            enable_spb = self.n_e_active != 2
        self.enable_spb = bool(enable_spb)
        if self.n_e_active == 2:
            self.enable_spb = False
            self.k_gem = max(self.k_gem, max(1, self.n_spatial - 1))

        # Wire partitions
        self.alpha_wires = [2 * p for p in range(self.n_spatial) if 2 * p < self.n_qubits]
        self.beta_wires = [2 * p + 1 for p in range(self.n_spatial) if 2 * p + 1 < self.n_qubits]

        # Seed XY matchings (odd/even) on same-spin chains
        self.seed_edges_odd = self._same_spin_chain_edges(offset=0)
        self.seed_edges_even = self._same_spin_chain_edges(offset=1)

        # OV seed edges (free, same-spin)
        self.ov_seed_edges = self._build_ov_seed_edges(K=self.K_OV)

        # Geminal spatial pairs up to shell k_gem
        self.geminal_pairs = self._build_geminal_pairs(self.k_gem)

        # Shared EX edges by class and shell (degree-capped)
        self.ex_classes = ["OO", "OV", "VV"]
        self.ex_edges: Dict[Tuple[str, int], List[Tuple[int, int]]] = self._build_shared_ex_edges()

        # Jastrow shells (spatial)
        self.jastrow_pairs_by_shell: Dict[int, List[Tuple[int, int]]] = {
            d: [(p, p + d) for p in range(self.n_spatial - d)] for d in range(1, self.D + 1)
        }

        # Nonlocal param count
        if self.nl_mode == "expander":
            self.nl_param_count = 1
        elif self.nl_mode == "butterfly":
            self.nl_param_count = 2
        else:  # analogue
            self.nl_param_count = 1

        # Parameter indexing and total count
        idx = 0
        self.slice_s = slice(idx, idx + 2)  # s1,s2
        idx += 2

        self.n_ov = len(self.ov_seed_edges)
        self.slice_ov = slice(idx, idx + self.n_ov)
        idx += self.n_ov

        self.n_gem = len(self.geminal_pairs)
        self.slice_gem_pre = slice(idx, idx + self.n_gem)
        idx += self.n_gem

        self.slice_nl = slice(idx, idx + self.nl_param_count)
        idx += self.nl_param_count

        self.slice_locals = slice(idx, idx + self.n_spatial)
        idx += self.n_spatial

        self.slice_bg = slice(idx, idx + self.w)
        idx += self.w

        self.n_ex = len(self.ex_classes) * self.D
        self.slice_ex = slice(idx, idx + self.n_ex)
        idx += self.n_ex

        self.slice_spb = None
        if self.enable_spb:
            self.slice_spb = slice(idx, idx + 1)
            idx += 1

        self.slice_gem_mgj = slice(idx, idx + self.n_gem)
        idx += self.n_gem

        self.slice_jastrow = slice(idx, idx + self.D)
        idx += self.D

        self.slice_pairzz = slice(idx, idx + 1)
        idx += 1

        self.n_params = idx

    # ---------------- Structure builders ----------------
    def _same_spin_chain_edges(self, offset: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        # alpha
        for p in range(offset, self.n_spatial - 1, 2):
            a = 2 * p
            b = 2 * (p + 1)
            if b < self.n_qubits:
                edges.append((a, b))
        # beta
        for p in range(offset, self.n_spatial - 1, 2):
            a = 2 * p + 1
            b = 2 * (p + 1) + 1
            if b < self.n_qubits:
                edges.append((a, b))
        return edges

    def _build_ov_seed_edges(self, K: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        n_occ = self.n_occ_spatial
        n_vir = max(0, self.n_spatial - n_occ)
        if K <= 0 or n_occ == 0 or n_vir == 0:
            return edges
        for i in range(n_occ):
            for t in range(K):
                a_sp = n_vir and (n_occ + ((i + t) % n_vir))
                if not n_vir:
                    continue
                # same spin pairs
                # alpha
                w_i = 2 * i
                w_a = 2 * a_sp
                if w_a < self.n_qubits:
                    edges.append((w_i, w_a))
                # beta
                w_i = 2 * i + 1
                w_a = 2 * a_sp + 1
                if w_a < self.n_qubits:
                    edges.append((w_i, w_a))
        return edges

    def _build_geminal_pairs(self, k_gem: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        kmax = max(0, min(k_gem, self.n_spatial - 1))
        for d in range(1, kmax + 1):
            for p in range(self.n_spatial - d):
                pairs.append((p, p + d))
        return pairs

    def _build_shared_ex_edges(self) -> Dict[Tuple[str, int], List[Tuple[int, int]]]:
        edges: Dict[Tuple[str, int], List[Tuple[int, int]]] = {}
        n_occ = self.n_occ_spatial
        for d in range(1, self.D + 1):
            buckets = {c: [] for c in self.ex_classes}
            for p in range(self.n_spatial - d):
                q = p + d
                for s in (0, 1):
                    w1 = 2 * p + s
                    w2 = 2 * q + s
                    if w1 >= self.n_qubits or w2 >= self.n_qubits:
                        continue
                    p_occ = p < n_occ
                    q_occ = q < n_occ
                    if p_occ and q_occ:
                        cls = "OO"
                    elif (p_occ and not q_occ) or (q_occ and not p_occ):
                        cls = "OV"
                    else:
                        cls = "VV"
                    buckets[cls].append((w1, w2))
            for cls in self.ex_classes:
                # degree-capped selection
                deg_count: Dict[int, int] = {}
                selected: List[Tuple[int, int]] = []
                for (w1, w2) in buckets[cls]:
                    a_sp = w1 // 2
                    b_sp = w2 // 2
                    if deg_count.get(a_sp, 0) >= self.deg_ex:
                        continue
                    if deg_count.get(b_sp, 0) >= self.deg_ex:
                        continue
                    selected.append((w1, w2))
                    deg_count[a_sp] = deg_count.get(a_sp, 0) + 1
                    deg_count[b_sp] = deg_count.get(b_sp, 0) + 1
                edges[(cls, d)] = selected
        return edges

    # ---------------- Gate primitives ----------------
    @staticmethod
    def _xy(theta: float, wires: Tuple[int, int]) -> None:
        # exp(-i theta/2 (XX+YY)) using IsingXY with phi = -2*theta
        qml.IsingXY(phi=-2.0 * theta, wires=wires)

    @staticmethod
    def _pairzz(xi: float, wires: Tuple[int, int]) -> None:
        # exp(-i xi Z.Z) using IsingZZ with phi = 2*xi
        qml.IsingZZ(phi=2.0 * xi, wires=wires)

    @staticmethod
    def _rz_local(xi: float, wire: int) -> None:
        # exp(-i xi Z) using RZ with phi = 2*xi
        qml.RZ(phi=2.0 * xi, wires=wire)

    def _apply_seed(self, params) -> None:
        s1, s2 = params[self.slice_s][0], params[self.slice_s][1]
        for e in self.seed_edges_odd:
            self._xy(theta=s1, wires=e)
        for e in self.seed_edges_even:
            self._xy(theta=s2, wires=e)
        thetas_ov = params[self.slice_ov]
        for k, e in enumerate(self.ov_seed_edges):
            self._xy(theta=thetas_ov[k], wires=e)

    def _apply_geminal_layer(self, angles: List[float]) -> None:
        # angles aligned to self.geminal_pairs
        for k, (p, q) in enumerate(self.geminal_pairs):
            w = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(phi=angles[k], wires=w)

    def _apply_nonlocal(self, nl_params) -> None:
        if self.nl_mode == "expander":
            phi = nl_params[0]
            stride = max(1, self.n_spatial // 2)
            for s in (0, 1):
                for p in range(self.n_spatial - stride):
                    a = 2 * p + s
                    b = 2 * (p + stride) + s
                    if b < self.n_qubits:
                        self._xy(theta=phi, wires=(a, b))
        elif self.nl_mode == "butterfly":
            psi1, psi2 = nl_params[0], nl_params[1]
            for step, ang in zip((1, 2), (psi1, psi2)):
                for s in (0, 1):
                    for p in range(self.n_spatial - step):
                        a = 2 * p + s
                        b = 2 * (p + step) + s
                        if b < self.n_qubits:
                            self._xy(theta=ang, wires=(a, b))
        else:  # analogue: trotterized sum over nearest-neighbor XY
            phi = nl_params[0]
            # share total angle over edges
            nn_edges = self._same_spin_chain_edges(offset=0)
            m = max(1, len(nn_edges))
            per = phi / float(m)
            for e in nn_edges:
                self._xy(theta=per, wires=e)

    def _apply_locals(self, xi_locals) -> None:
        # spin-symmetric local Z on each spatial orbital
        for p in range(self.n_spatial):
            a = 2 * p
            b = 2 * p + 1
            if a < self.n_qubits:
                self._rz_local(xi=xi_locals[p], wire=a)
            if b < self.n_qubits:
                self._rz_local(xi=xi_locals[p], wire=b)

    def _apply_bg(self, gamma_bg) -> None:
        # banded same-spin XY up to distance w
        for d in range(1, self.w + 1):
            ang = gamma_bg[d - 1]
            for s in (0, 1):
                for p in range(self.n_spatial - d):
                    a = 2 * p + s
                    b = 2 * (p + d) + s
                    if b < self.n_qubits:
                        self._xy(theta=ang, wires=(a, b))

    def _apply_ex_shared(self, Theta_vec, half: bool = False) -> None:
        # class×shell shared angles; order OO, OV, VV per d=1..D
        for ci, cls in enumerate(self.ex_classes):
            for d in range(1, self.D + 1):
                angle = Theta_vec[ci * self.D + (d - 1)]
                angle = 0.5 * angle if half else angle
                for (w1, w2) in self.ex_edges.get((cls, d), []):
                    self._xy(theta=angle, wires=(w1, w2))

    def _apply_spb_ring(self, lam_val: float) -> None:
        # SPB-style ZZ ring (open chain) on occupied alpha wires
        if not self.enable_spb or self.n_occ_spatial <= 1:
            return
        for p in range(self.n_occ_spatial - 1):
            a = 2 * p
            b = 2 * (p + 1)
            if b < self.n_qubits:
                self._pairzz(xi=lam_val, wires=(a, b))

    def _apply_cross_echo(self, lam_val: float, Theta_vec) -> None:
        # Cross-echo: SPB(l/2) · EX(Θ/2) · SPB(-l) · EX(Θ/2) · SPB(l/2)
        self._apply_spb_ring(lam_val / 2.0)
        self._apply_ex_shared(Theta_vec, half=True)
        self._apply_spb_ring(-lam_val)
        self._apply_ex_shared(Theta_vec, half=True)
        self._apply_spb_ring(lam_val / 2.0)

    def _apply_jastrow(self, chi_vec) -> None:
        # density–density Jastrow via ZZ on shells
        for d in range(1, self.D + 1):
            chi = chi_vec[d - 1]
            for (p, q) in self.jastrow_pairs_by_shell.get(d, []):
                a_a = 2 * p
                a_b = 2 * p + 1
                b_a = 2 * q
                b_b = 2 * q + 1
                if b_a < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(a_a, b_a))
                if b_b < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(a_b, b_b))
                if b_b < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(a_a, b_b))
                if b_a < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(a_b, b_a))

    # ---------------- Circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """PC–XYLock-OVSeed-GHNL + Cross-Echo ansatz circuit."""
        # Prepare HF reference in default spin-orbital order
        n_ref = max(0, min(self.n_qubits, self.n_e_active))
        for i in range(n_ref):
            qml.PauliX(wires=i)

        # Seed movers
        self._apply_seed(params)

        # Pre-geminal half-sweep
        if self.n_gem > 0:
            self._apply_geminal_layer([0.5 * x for x in params[self.slice_gem_pre]])

        # Palindromic blocks
        for _ in range(self.L):
            # Global nonlocal stage (shared)
            self._apply_nonlocal(params[self.slice_nl])

            # H(+Θ/2)
            self._apply_locals(params[self.slice_locals])
            self._apply_bg(params[self.slice_bg])
            self._apply_ex_shared(params[self.slice_ex], half=True)
            if self.enable_spb and self.slice_spb is not None:
                self._apply_cross_echo(params[self.slice_spb][0], params[self.slice_ex])
            if self.n_gem > 0:
                self._apply_geminal_layer([0.5 * x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer([-x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer([0.5 * x for x in params[self.slice_gem_mgj]])
            # pair-Z (half)
            xi_pair = params[self.slice_pairzz][0] / 2.0
            for p in range(self.n_spatial):
                a = 2 * p
                b = 2 * p + 1
                if b < self.n_qubits:
                    self._pairzz(xi=xi_pair, wires=(a, b))

            # F(+Θ)
            self._apply_locals(params[self.slice_locals])
            self._apply_bg(params[self.slice_bg])
            self._apply_ex_shared(params[self.slice_ex], half=False)
            if self.enable_spb and self.slice_spb is not None:
                self._apply_cross_echo(params[self.slice_spb][0], params[self.slice_ex])
            if self.n_gem > 0:
                self._apply_geminal_layer([0.5 * x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer([-x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer([0.5 * x for x in params[self.slice_gem_mgj]])
            # pair-Z (half)
            xi_pair = params[self.slice_pairzz][0] / 2.0
            for p in range(self.n_spatial):
                a = 2 * p
                b = 2 * p + 1
                if b < self.n_qubits:
                    self._pairzz(xi=xi_pair, wires=(a, b))

            # H(-Θ/2)
            self._apply_locals(-params[self.slice_locals])
            self._apply_bg(-params[self.slice_bg])
            self._apply_ex_shared(-params[self.slice_ex], half=True)
            if self.enable_spb and self.slice_spb is not None:
                self._apply_cross_echo(-params[self.slice_spb][0], -params[self.slice_ex])
            if self.n_gem > 0:
                self._apply_geminal_layer([-0.5 * x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(-params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer([x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(-params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer([-0.5 * x for x in params[self.slice_gem_mgj]])
            # pair-Z (half, negative)
            xi_pair = -params[self.slice_pairzz][0] / 2.0
            for p in range(self.n_spatial):
                a = 2 * p
                b = 2 * p + 1
                if b < self.n_qubits:
                    self._pairzz(xi=xi_pair, wires=(a, b))
