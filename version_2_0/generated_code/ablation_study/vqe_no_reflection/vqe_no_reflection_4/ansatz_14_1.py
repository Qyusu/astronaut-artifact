from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ES_ADJ_RSLR_s3(BaseVQEAnsatz):
    """EchoSync‑ADJ Rollback with Staged CAS Long‑Range Tail and Optional Shell‑3 (ES‑ADJ‑RSLR‑s3).

    Device-agnostic, spin-restricted ansatz with staged Jastrow diagonals, two-shell CAS pair layers
    (optional sparse shell-3), per-orbital bridges, CAS long-range tail, and pre-layer geminal seeding.

    Notes:
        - Interleaved spin-wire convention is assumed: for spatial orbital p,
          wires are (alpha=2*p, beta=2*p+1).
        - Identity at zero parameters; preserves N and Sz via spin-restricted XY; spin-summed ZZ preserves S^2.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper (use only get_* methods)
        n_layers (int, optional): number of layers L. Default 3.
        n_bj_bins (int, optional): number of distance bins for layer-synchronized Jastrow. Default 3.
        mcas (Optional[int], optional): active CAS spatial-orbital count. If None, auto = min(max(4, m_spatial//2), m_spatial).
        enable_shell3 (Optional[bool], optional): enable optional sparse shell-3 (distance=3) if mCAS>=8.
            If None, auto = True when mCAS>=8 else False.
        kbridge (int, optional): number of environment neighbors per CAS orbital for bridges. Default 3.
        bridge_sigma (float, optional): decay length σ for bridge weights. Default 1.5.
        cas_lr_eps (float, optional): small epsilon for CAS long-range kernel K(d)=1/(d+eps)^2. Default 1e-2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        n_bj_bins: int = 3,
        mcas: Optional[int] = None,
        enable_shell3: Optional[bool] = None,
        kbridge: int = 3,
        bridge_sigma: float = 1.5,
        cas_lr_eps: float = 1e-2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Prefer active space info when available, else fall back
        active_spin = self.hamiltonian.get_active_spin_orbitals()
        full_spin = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = active_spin if active_spin else full_spin
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        ae = self.hamiltonian.get_active_electrons()
        fe = self.hamiltonian.get_electrons()
        self.n_elec: int = ae if ae else fe

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.n_bj_bins: int = max(1, int(n_bj_bins))
        # Auto mCAS: smallest sensible window; bounded by available spatial orbitals
        auto_mcas = min(max(4, self.n_spatial // 2), self.n_spatial)
        self.mcas: int = min(self.n_spatial, int(mcas)) if mcas is not None else auto_mcas
        # Shell-3 gating
        self.enable_shell3: bool = (
            bool(enable_shell3) if enable_shell3 is not None else (self.mcas >= 8)
        )
        self.kbridge: int = max(0, int(kbridge))
        self.bridge_sigma: float = float(bridge_sigma)
        self.cas_lr_eps: float = float(cas_lr_eps)

        # CAS window: choose centered window for lack of orbital occupations
        center = self.n_spatial // 2
        half = self.mcas // 2
        self.cas_start: int = max(0, min(self.n_spatial - self.mcas, center - half))
        self.cas_end: int = self.cas_start + self.mcas  # exclusive
        self.cas_orbs: List[int] = list(range(self.cas_start, self.cas_end))

        # Precompute chain matchings for UB/UA per layer (two-disjoint-matchings across chain)
        self.ub_pairs_per_layer: List[List[Tuple[int, int]]] = []
        self.ua_pairs_per_layer: List[List[Tuple[int, int]]] = []
        for ell in range(self.n_layers):
            # even bonds: (0,1),(2,3),...
            even_pairs = [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]
            # odd bonds: (1,2),(3,4),...
            odd_pairs = [(p, p + 1) for p in range(1, self.n_spatial - 1, 2)]
            if ell % 2 == 0:
                self.ub_pairs_per_layer.append(even_pairs)
                self.ua_pairs_per_layer.append(odd_pairs)
            else:
                self.ub_pairs_per_layer.append(odd_pairs)
                self.ua_pairs_per_layer.append(even_pairs)

        # Optional shell-3 distance
        self.shell3_distance: int = 3 if self.enable_shell3 else 0

        # Precompute CAS long-range pairs (distance >= 3)
        self.cas_lr_pairs: List[Tuple[int, int, int]] = []  # (P,Q,d)
        for i in range(self.cas_start, self.cas_end):
            for j in range(i + 1, self.cas_end):
                d = j - i
                if d >= 3:
                    self.cas_lr_pairs.append((i, j, d))

        # Precompute bridge neighbors and weights per CAS orbital
        env_orbs: List[int] = [o for o in range(self.n_spatial) if o < self.cas_start or o >= self.cas_end]
        self.bridge_neighbors: Dict[int, List[int]] = {P: [] for P in self.cas_orbs}
        self.bridge_weights: Dict[int, List[float]] = {P: [] for P in self.cas_orbs}
        if self.kbridge > 0 and len(env_orbs) > 0:
            for P in self.cas_orbs:
                # Rank env orbs by distance to P
                ranked = sorted(env_orbs, key=lambda Q: abs(Q - P))
                selected = ranked[: min(self.kbridge, len(ranked))]
                # Exponential distance weights, then normalize per P
                ws = [qml.numpy.exp(-abs(Q - P) / max(1e-9, self.bridge_sigma)) for Q in selected]
                s = sum(ws)
                if s <= 1e-12:
                    ws = [1.0 / len(selected) for _ in selected]
                else:
                    ws = [w / s for w in ws]
                self.bridge_neighbors[P] = selected
                self.bridge_weights[P] = ws
        # Geminal seed pairs (occupied-virtual top Kref)
        n_occ_spatial = max(0, min(self.n_spatial, self.n_elec // 2))
        n_virt_spatial = max(0, self.n_spatial - n_occ_spatial)
        if self.mcas >= 8:
            default_kref = 4
        elif self.mcas >= 6:
            default_kref = 3
        else:
            default_kref = 2
        Kref = min(default_kref, n_occ_spatial, n_virt_spatial)
        self.geminal_pairs: List[Tuple[int, int]] = []  # (o, v)
        for k in range(Kref):
            o = n_occ_spatial - 1 - k
            v = n_occ_spatial + k
            if o >= 0 and v < self.n_spatial:
                self.geminal_pairs.append((o, v))
        self.kref: int = len(self.geminal_pairs)

        # Parameter counting and layout
        # Global: Geminal {gamma_k, delta_k}
        n_params = 2 * self.kref
        # Global: Jastrow bins pre and post
        n_params += 2 * self.n_bj_bins
        # Global: CAS-LR scalar muCAS
        n_params += 1
        # Bridges: {Theta_P, Lambda_P} per CAS orbital
        n_params += 2 * self.mcas
        # Per-layer params
        self.ub_counts: List[int] = []
        self.ua_counts: List[int] = []
        for ell in range(self.n_layers):
            ub_c = len(self.ub_pairs_per_layer[ell])
            ua_c = len(self.ua_pairs_per_layer[ell])
            self.ub_counts.append(ub_c)
            self.ua_counts.append(ua_c)
            n_params += ub_c  # UB XY angles
            # Upair2: eta1, zeta1, eta2, zeta2, optional eta3
            n_params += 4 + (1 if self.enable_shell3 else 0)
            n_params += ua_c  # UA XY angles

        self.n_params = n_params

    # --------- Helper indexers and gate applicators ----------
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _xy_spin_restricted(self, phi: float, p: int, q: int) -> None:
        # Spin-adapted XY via orbital rotation
        qml.OrbitalRotation(phi=phi, wires=[self._a(p), self._a(q), self._b(p), self._b(q)])

    def _zz_spin_summed(self, phi: float, p: int, q: int) -> None:
        # e^{i phi (nPα+nPβ)(nQα+nQβ)} via 4 controlled phases
        qml.CPhase(phi=phi, wires=[self._a(p), self._a(q)])
        qml.CPhase(phi=phi, wires=[self._a(p), self._b(q)])
        qml.CPhase(phi=phi, wires=[self._b(p), self._a(q)])
        qml.CPhase(phi=phi, wires=[self._b(p), self._b(q)])

    def _pair_lock(self, phi: float, p: int) -> None:
        # e^{i phi nPα nPβ}
        qml.CPhase(phi=phi, wires=[self._a(p), self._b(p)])

    def _shell_matching(self, ell: int, s: int) -> List[Tuple[int, int]]:
        # Disjoint matching within CAS for distance s; alternate parity with layer
        pairs: List[Tuple[int, int]] = []
        parity = (ell + s) % 2
        start = self.cas_start + parity
        end = self.cas_end - s
        for p in range(start, end, 2):
            q = p + s
            if p < self.cas_end and q < self.cas_end:
                pairs.append((p, q))
        return pairs

    def _p_spatial_pairs(self, ell: int) -> List[Tuple[int, int]]:
        # Union of UB, UA, S1, S2 pairs that are strictly intra-CAS or intra-env (exclude bridges)
        pairs_set = set()
        # UB/UA
        for p, q in self.ub_pairs_per_layer[ell] + self.ua_pairs_per_layer[ell]:
            in_cas = (self.cas_start <= p < self.cas_end) and (self.cas_start <= q < self.cas_end)
            in_env = not (self.cas_start <= p < self.cas_end) and not (self.cas_start <= q < self.cas_end)
            if in_cas or in_env:
                pairs_set.add((min(p, q), max(p, q)))
        # Shell 1 & 2 always active
        for s in (1, 2):
            for p, q in self._shell_matching(ell, s):
                pairs_set.add((min(p, q), max(p, q)))
        return sorted(list(pairs_set))

    def _bj_bin(self, p: int, q: int) -> int:
        d = abs(p - q)
        maxd = max(1, self.n_spatial - 1)
        # Bin indices 0..(n_bj_bins-1)
        return min(self.n_bj_bins - 1, (d - 1) * self.n_bj_bins // maxd)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define ES-ADJ-RSLR-s3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters, shape (n_params,).
        """
        # Prepare RHF reference |Φ_RHF>: fill first n_elec spin orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.X(wires=w)

        # Unpack parameter vector with a running index
        idx = 0

        # U_gem: geminal seed over Kref occupied-virtual pairs
        # Parameters: for each k: gamma_k (XY), delta_k (pair-lock)
        for k in range(self.kref):
            gamma_k = params[idx]
            delta_k = params[idx + 1]
            idx += 2
            o, v = self.geminal_pairs[k]
            self._xy_spin_restricted(phi=gamma_k, p=o, q=v)
            self._pair_lock(phi=delta_k, p=o)
            self._pair_lock(phi=delta_k, p=v)

        # Global Jastrow bins (shared across layers)
        lambda_pre = [params[idx + b] for b in range(self.n_bj_bins)]
        idx += self.n_bj_bins
        lambda_post = [params[idx + b] for b in range(self.n_bj_bins)]
        idx += self.n_bj_bins

        # Global CAS long-range scalar muCAS
        mu_cas = params[idx]
        idx += 1

        # Bridge parameters per CAS orbital: {Theta_P, Lambda_P}
        theta_bridge: Dict[int, float] = {}
        lambda_bridge: Dict[int, float] = {}
        for i, P in enumerate(self.cas_orbs):
            theta_bridge[P] = params[idx]
            lambda_bridge[P] = params[idx + 1]
            idx += 2

        # Layered structure
        for ell in range(self.n_layers):
            # UB block: XY on matching for layer ell
            for (p, q) in self.ub_pairs_per_layer[ell]:
                phi_pq = params[idx]
                idx += 1
                self._xy_spin_restricted(phi=phi_pq, p=p, q=q)

            # UJ_pre on P_spatial^(ell) (exclude CAS-env bridges)
            p_spatial = self._p_spatial_pairs(ell)
            for (p, q) in p_spatial:
                b = self._bj_bin(p, q)
                self._zz_spin_summed(phi=lambda_pre[b], p=p, q=q)

            # Upair2: shells 1 & 2 always; optional shell-3 XY-only
            eta1 = params[idx]
            zeta1 = params[idx + 1]
            eta2 = params[idx + 2]
            zeta2 = params[idx + 3]
            idx += 4
            # Shell-1
            for (p, q) in self._shell_matching(ell, 1):
                self._xy_spin_restricted(phi=eta1, p=p, q=q)
                self._pair_lock(phi=zeta1, p=p)
                self._pair_lock(phi=zeta1, p=q)
            # Shell-2
            for (p, q) in self._shell_matching(ell, 2):
                self._xy_spin_restricted(phi=eta2, p=p, q=q)
                self._pair_lock(phi=zeta2, p=p)
                self._pair_lock(phi=zeta2, p=q)
            # Optional Shell-3 (distance=3), XY-only
            if self.enable_shell3:
                eta3 = params[idx]
                idx += 1
                for (p, q) in self._shell_matching(ell, self.shell3_distance):
                    self._xy_spin_restricted(phi=eta3, p=p, q=q)

            # U_bridge: per-CAS orbital to top-k env neighbors (same each layer)
            for P in self.cas_orbs:
                neighs = self.bridge_neighbors.get(P, [])
                wh = self.bridge_weights.get(P, [])
                for Q, w_hat in zip(neighs, wh):
                    if w_hat == 0.0:
                        continue
                    self._xy_spin_restricted(phi=theta_bridge[P] * w_hat, p=P, q=Q)
                    self._zz_spin_summed(phi=lambda_bridge[P] * w_hat, p=P, q=Q)

            # UA block: complementary XY matching for layer ell
            for (p, q) in self.ua_pairs_per_layer[ell]:
                theta_pq = params[idx]
                idx += 1
                self._xy_spin_restricted(phi=theta_pq, p=p, q=q)

            # UJ_post on P_spatial^(ell) (exclude CAS-env bridges)
            for (p, q) in p_spatial:
                b = self._bj_bin(p, q)
                self._zz_spin_summed(phi=lambda_post[b], p=p, q=q)

            # Staged CAS long-range tail (ell >= 1 in 0-based indexing)
            if ell >= 1 and len(self.cas_lr_pairs) > 0 and abs(mu_cas) > 0.0:
                for (P, Q, d) in self.cas_lr_pairs:
                    k = 1.0 / ((d + self.cas_lr_eps) ** 2)
                    self._zz_spin_summed(phi=mu_cas * k, p=P, q=Q)

        # Ensure all parameters consumed
        # (no measurement ops here)
        return
