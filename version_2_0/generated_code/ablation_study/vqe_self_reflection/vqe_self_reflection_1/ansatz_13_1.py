from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class XYLockOVSeedGhnlSpbExCrossEcho(BaseVQEAnsatz):
    """XYLock-OVSeed-GHNL + SPB–EX Cross-Echo (Pre-Geminal, Pure-Z locals) — final refinement

    A compact, number-conserving XY-based palindromic ansatz with:
      - Seed XY matchings (odd/even) plus OV-only free exchanges.
      - Pre-geminal (DoubleExcitation) half-sweep.
      - L palindromic blocks with shared-parameter EX movers, cross-echo SPB↔EX,
        geminal–Jastrow micro-echo, and pair-Z/locals.
      - Optional nonlocal stage per block: expander/butterfly/MPS (shared angles).

    Notes
    - Designed to be independent of qubit count; all structures derived from the Hamiltonian.
    - Uses pure-Z locals per spatial orbital applied to both spins (pair wires).
    - Two-electron safeguard: auto-tunes features for N_active_e = 2.

    Hyperparameters (auto with safe defaults; can be overridden):
      - L: number of palindromic layers (default from active size, 1..4).
      - D: distance shells for shared EX and Jastrow (default 2, clipped [1,3]).
      - w: band width for U_BG mixers (default 2, small banded XY).
      - deg_ex: degree cap per orbital for shared EX edges (default 2, in [1,3]).
      - K_OV: number of free OV seed edges per occupied orbital (default 1).
      - k_gem: geminal shells included (default 1; 1..3 reasonable).
      - enable_spb: enable SPB ring phases (default True unless 2-electron case).
      - nl_mode: nonlocal stage per block, one of {"expander","butterfly","mps"}.
      - use_gaussian_prep: apply fixed matchgate pre-rotation (default False); when True,
        provide gaussian_pairs/gaussian_angles (fixed, non-trainable).

    Parameter layout (trainable):
      [ s1, s2,
        theta_OV[|OV_seed_edges|],
        varphi_gem_pre[|G|],
        nl_params[nl_param_count],
        xi_locals[n_spatial],
        gamma_BG[w],
        Theta_EX[3*D],  # classes order OO, OV, VV for d=1..D
        lambda_spb[1 if enabled],
        varphi_gem_mgj[|G|],
        chi_jastrow[D],
        xi_pairZZ[1]
      ]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        D: Optional[int] = None,
        w: Optional[int] = None,
        deg_ex: int = 2,
        K_OV: int = 1,
        k_gem: int = 1,
        enable_spb: Optional[bool] = None,
        nl_mode: str = "expander",
        use_gaussian_prep: bool = False,
        gaussian_pairs: Optional[List[Tuple[int, int]]] = None,
        gaussian_angles: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes from Hamiltonian (allowed getters only)
        n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_elec_act = self.hamiltonian.get_active_electrons()
        except Exception:
            n_elec_act = self.hamiltonian.get_electrons()
        try:
            so_act = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            so_act = None
        if so_act is None or so_act == 0:
            try:
                so_act = self.hamiltonian.get_spin_orbitals()
            except Exception:
                so_act = n_qubits

        self.n_qubits = int(n_qubits)
        self.n_spatial = max(1, self.n_qubits // 2)
        self.n_e_active = int(n_elec_act)
        self.n_occ_spatial = max(0, min(self.n_spatial, self.n_e_active // 2))

        # Auto hyperparameters
        if L is None:
            # modest growth with active size
            L = int(max(1, min(4, round(0.6 * (self.n_spatial / 4)))))
            L = max(1, min(4, L))
        self.L = int(L)

        if D is None:
            D = 2 if self.n_spatial >= 3 else 1
            D = max(1, min(3, D))
        self.D = int(D)

        if w is None:
            w = 2 if self.n_spatial >= 3 else 1
        self.w = int(max(1, w))

        self.deg_ex = int(max(1, min(3, deg_ex)))
        self.K_OV = int(max(0, K_OV))
        self.k_gem = int(max(0, min(3, k_gem)))

        # Two-electron safeguard
        if enable_spb is None:
            enable_spb = self.n_e_active != 2
        self.enable_spb = bool(enable_spb)
        if self.n_e_active == 2:
            # Strengthen geminal sector, keep OV minimal
            self.K_OV = 1
            self.k_gem = max(self.k_gem, min(3, max(1, self.n_spatial - 1)))

        # Nonlocal mode
        assert nl_mode in {"expander", "butterfly", "mps"}
        self.nl_mode = nl_mode
        self.use_gaussian_prep = bool(use_gaussian_prep)
        self.gaussian_pairs = gaussian_pairs or []
        self.gaussian_angles = gaussian_angles or []

        # Precompute structural sets
        self.alpha_wires = [2 * p for p in range(self.n_spatial) if 2 * p < self.n_qubits]
        self.beta_wires = [2 * p + 1 for p in range(self.n_spatial) if 2 * p + 1 < self.n_qubits]

        # Seed matchings (odd/even) on same-spin chains with distance-1 in spatial index
        self.seed_edges_odd = self._same_spin_chain_edges(offset=0)  # pairs (p,p+1) for spins
        self.seed_edges_even = self._same_spin_chain_edges(offset=1)  # shifted matching

        # OV-only seed edges (free parameters): for each occupied spatial i, connect to first K_OV virtuals (same spin)
        self.ov_seed_edges = self._build_ov_seed_edges(K=self.K_OV)

        # Geminal pairs across spatial shells up to k_gem
        self.geminal_pairs = self._build_geminal_pairs(self.k_gem)

        # Shared EX edges by class and distance shells with degree cap
        self.ex_classes = ["OO", "OV", "VV"]
        self.ex_edges: Dict[Tuple[str, int], List[Tuple[int, int]]] = self._build_shared_ex_edges()

        # Jastrow pairs (spatial-shell based); applied as four ZZ per pair (aa,bb,ab,ba)
        self.jastrow_pairs_by_shell: Dict[int, List[Tuple[int, int]]] = {
            d: [(p, p + d) for p in range(self.n_spatial - d)] for d in range(1, self.D + 1)
        }

        # Count nonlocal shared params
        if self.nl_mode == "expander":
            self.nl_param_count = 1
        elif self.nl_mode == "butterfly":
            self.nl_param_count = 2
        else:  # mps
            self.nl_param_count = 1

        # Parameter bookkeeping and total count
        idx = 0
        self.slice_s = slice(idx, idx + 2)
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

    # ---------------------- Helpers: structure builders ----------------------
    def _same_spin_chain_edges(self, offset: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        # alpha chain
        for p in range(offset, self.n_spatial - 1, 2):
            a = 2 * p
            b = 2 * (p + 1)
            if b < self.n_qubits:
                edges.append((a, b))
        # beta chain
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
                a = n_occ + ((i + t) % n_vir)
                # same spin pairs
                wa = 2 * i
                wb = 2 * a
                if wb < self.n_qubits:
                    edges.append((wa, wb))
                wa = 2 * i + 1
                wb = 2 * a + 1
                if wb < self.n_qubits:
                    edges.append((wa, wb))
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
        # degree cap bookkeeping per spatial orbital, per class and shell
        for d in range(1, self.D + 1):
            buckets = {c: [] for c in self.ex_classes}
            for p in range(self.n_spatial - d):
                q = p + d
                for s in (0, 1):
                    w1 = 2 * p + s
                    w2 = 2 * q + s
                    if w1 >= self.n_qubits or w2 >= self.n_qubits:
                        continue
                    # class by occ/vir of spatial indices
                    p_occ = p < n_occ
                    q_occ = q < n_occ
                    if p_occ and q_occ:
                        cls = "OO"
                    elif (p_occ and not q_occ) or (q_occ and not p_occ):
                        cls = "OV"
                    else:
                        cls = "VV"
                    buckets[cls].append((w1, w2))
            # apply degree cap per spatial orbital for each class
            for cls in self.ex_classes:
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

    # ---------------------- Gate application primitives ----------------------
    @staticmethod
    def _xy(theta: float, wires: Tuple[int, int]) -> None:
        # target: exp(-i theta/2 (XX+YY)) => qml.IsingXY(phi=-2*theta)
        qml.IsingXY(phi=-2.0 * theta, wires=wires)

    @staticmethod
    def _pairzz(xi: float, wires: Tuple[int, int]) -> None:
        # exp(-i xi Z.Z) => qml.IsingZZ(phi=2*xi)
        qml.IsingZZ(phi=2.0 * xi, wires=wires)

    @staticmethod
    def _rz_local(xi: float, wire: int) -> None:
        # Apply exp(-i xi Z) => RZ(phi=2*xi)
        qml.RZ(phi=2.0 * xi, wires=wire)

    def _apply_seed(self, params) -> None:
        s1, s2 = params[self.slice_s][0], params[self.slice_s][1]
        for e in self.seed_edges_odd:
            self._xy(theta=s1, wires=e)
        for e in self.seed_edges_even:
            self._xy(theta=s2, wires=e)
        thetas_ov = params[self.slice_ov]
        for idx, e in enumerate(self.ov_seed_edges):
            self._xy(theta=thetas_ov[idx], wires=e)

    def _apply_geminal_layer(self, angles: List[float]) -> None:
        # angles aligned with self.geminal_pairs order
        for k, (p, q) in enumerate(self.geminal_pairs):
            w = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
            w = [ww for ww in w if ww < self.n_qubits]
            if len(w) == 4:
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
            steps = [1, 2]
            for step, ang in zip(steps, (psi1, psi2)):
                for s in (0, 1):
                    for p in range(self.n_spatial - step):
                        a = 2 * p + s
                        b = 2 * (p + step) + s
                        if b < self.n_qubits:
                            self._xy(theta=ang, wires=(a, b))
        else:  # mps
            ang = nl_params[0]
            for e in self._same_spin_chain_edges(offset=0):
                self._xy(theta=ang, wires=e)

    def _apply_locals(self, xi_locals) -> None:
        # spin-symmetric locals: apply to (pα, pβ) with same xi[p]
        for p in range(self.n_spatial):
            a = 2 * p
            b = 2 * p + 1
            if a < self.n_qubits:
                self._rz_local(xi=xi_locals[p], wire=a)
            if b < self.n_qubits:
                self._rz_local(xi=xi_locals[p], wire=b)

    def _apply_bg(self, gamma_bg) -> None:
        # Banded XY along same-spin chains for distances d=1..w
        for d in range(1, self.w + 1):
            ang = gamma_bg[d - 1]
            for s in (0, 1):
                for p in range(self.n_spatial - d):
                    a = 2 * p + s
                    b = 2 * (p + d) + s
                    if b < self.n_qubits:
                        self._xy(theta=ang, wires=(a, b))

    def _apply_ex_shared(self, Theta_vec, half: bool = False) -> None:
        # EX shared: classes OO, OV, VV per shell 1..D
        for ci, cls in enumerate(self.ex_classes):
            for d in range(1, self.D + 1):
                angle = Theta_vec[ci * self.D + (d - 1)]
                angle = 0.5 * angle if half else angle
                for (w1, w2) in self.ex_edges.get((cls, d), []):
                    self._xy(theta=angle, wires=(w1, w2))

    def _apply_spb_ring(self, lam_val: float) -> None:
        # ZZ ring (open chain) across occupied alpha wires only
        if not self.enable_spb or self.n_occ_spatial <= 1:
            return
        for p in range(self.n_occ_spatial - 1):
            a = 2 * p
            b = 2 * (p + 1)
            if b < self.n_qubits:
                self._pairzz(xi=lam_val, wires=(a, b))

    def _apply_cross_echo_spb_ex(self, lam_val: float, Theta_vec) -> None:
        # U_SPB(l/2) · U_EX(Θ/2) · U_SPB(-l) · U_EX(Θ/2) · U_SPB(l/2)
        self._apply_spb_ring(lam_val / 2.0)
        self._apply_ex_shared(Theta_vec, half=True)
        self._apply_spb_ring(-lam_val)
        self._apply_ex_shared(Theta_vec, half=True)
        self._apply_spb_ring(lam_val / 2.0)

    def _apply_jastrow(self, chi_vec) -> None:
        # Implement Jastrow per shell using four ZZ terms with shared chi[d]
        for d in range(1, self.D + 1):
            chi = chi_vec[d - 1]
            for (p, q) in self.jastrow_pairs_by_shell.get(d, []):
                wa = 2 * p
                wb = 2 * q
                # aa
                if wb < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(wa, wb))
                # bb
                wa_b = 2 * p + 1
                wb_b = 2 * q + 1
                if wb_b < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(wa_b, wb_b))
                # ab
                if (2 * q + 1) < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(2 * p, 2 * q + 1))
                # ba
                if (2 * p + 1) < self.n_qubits:
                    self._pairzz(xi=0.5 * chi, wires=(2 * p + 1, 2 * q))

    # ---------------------- Main circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the XYLock-OVSeed-GHNL + SPB–EX Cross-Echo ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), trainable angles.
        """
        # Reference state: Hartree-Fock occupation in the (rotated) active basis
        n_ref = max(0, min(self.n_qubits, self.n_e_active))
        for i in range(n_ref):
            qml.PauliX(wires=i)

        # Optional fixed Gaussian pre-rotation
        if self.use_gaussian_prep and len(self.gaussian_pairs) == len(self.gaussian_angles):
            for (w1, w2), ang in zip(self.gaussian_pairs, self.gaussian_angles):
                if max(w1, w2) < self.n_qubits:
                    self._xy(theta=ang, wires=(w1, w2))

        # Seed movers
        self._apply_seed(params)

        # Pre-geminal half-sweep
        if self.n_gem > 0:
            self._apply_geminal_layer(angles=[0.5 * x for x in params[self.slice_gem_pre]])

        # Palindromic L blocks
        for _ in range(self.L):
            # Nonlocal global stage (shared angles)
            self._apply_nonlocal(params[self.slice_nl])

            # H(+Θ/2)
            self._apply_locals(params[self.slice_locals])
            self._apply_bg(params[self.slice_bg])
            self._apply_ex_shared(params[self.slice_ex], half=True)
            if self.enable_spb and self.slice_spb is not None:
                self._apply_cross_echo_spb_ex(params[self.slice_spb][0], params[self.slice_ex])
            # MGJ micro-echo
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[0.5 * x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[-x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[0.5 * x for x in params[self.slice_gem_mgj]])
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
                self._apply_cross_echo_spb_ex(params[self.slice_spb][0], params[self.slice_ex])
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[0.5 * x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[-x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[0.5 * x for x in params[self.slice_gem_mgj]])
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
                self._apply_cross_echo_spb_ex(-params[self.slice_spb][0], -params[self.slice_ex])
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[-0.5 * x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(-params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[x for x in params[self.slice_gem_mgj]])
            self._apply_jastrow(-params[self.slice_jastrow] / 2.0)
            if self.n_gem > 0:
                self._apply_geminal_layer(angles=[-0.5 * x for x in params[self.slice_gem_mgj]])
            # pair-Z (half with negative)
            xi_pair = -params[self.slice_pairzz][0] / 2.0
            for p in range(self.n_spatial):
                a = 2 * p
                b = 2 * p + 1
                if b < self.n_qubits:
                    self._pairzz(xi=xi_pair, wires=(a, b))
