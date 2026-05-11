from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ES_ADJ_s3_cD(BaseVQEAnsatz):
    """EchoSync‑ADJ with Optional Shell‑3 and Conditional Minimal Dimer (ES‑ADJ‑s3+cD).

    Spin-restricted UB/UJpre/Upair2/Ubridge/[Udimer]/UA/UJpost structure with staged CAS-only long-range tail.
    Identity at zero parameters; N, Sz, and spin-summed diagonals preserve S^2. Device-agnostic.

    Assumptions:
        - Interleaved spin-wire layout: for spatial orbital p, wires are (alpha=2*p, beta=2*p+1).
        - RHF reference prepared by populating first Nelec spin orbitals.

    Args:
        device (BaseDevice): Backend device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper (use only allowed getters).
        n_layers (int, optional): Number of layers L. Default 3.
        n_bj_bins (int, optional): Number of distance bins for layer-synchronized Jastrow. Default 3.
        mcas (Optional[int], optional): Number of CAS spatial orbitals. If None, auto=min(max(4, m/2), m).
        enable_shell3 (Optional[bool], optional): Enable sparse shell-3 (distance=3) when mCAS>=8; if None, auto.
        kbridge (int, optional): Number of environment neighbors per CAS orbital for bridges. Default 3.
        bridge_sigma (float, optional): Exponential distance-decay length for bridge weights. Default 1.5.
        cas_lr_eps (float, optional): Epsilon in K(d)=1/(d+eps)^2 for CAS-LR. Default 1e-2.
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

        # System sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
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
        auto_mcas = min(max(4, self.n_spatial // 2), self.n_spatial)
        self.mcas: int = min(self.n_spatial, int(mcas)) if mcas is not None else auto_mcas
        self.enable_shell3: bool = (bool(enable_shell3) if enable_shell3 is not None else (self.mcas >= 8))
        self.kbridge: int = max(0, int(kbridge))
        self.bridge_sigma: float = float(bridge_sigma)
        self.cas_lr_eps: float = float(cas_lr_eps)

        # CAS window (centered fallback)
        center = self.n_spatial // 2
        half = self.mcas // 2
        self.cas_start: int = max(0, min(self.n_spatial - self.mcas, center - half))
        self.cas_end: int = self.cas_start + self.mcas
        self.cas_orbs: List[int] = list(range(self.cas_start, self.cas_end))

        # Conditional minimal dimer enablement (H2-like): heuristic mCAS==2 and Nelec==2
        self.enable_dimer: bool = (self.mcas == 2 and self.n_elec == 2)

        # UB/UA disjoint chain matchings across all spatial orbitals
        self.ub_pairs_per_layer: List[List[Tuple[int, int]]] = []
        self.ua_pairs_per_layer: List[List[Tuple[int, int]]] = []
        for ell in range(self.n_layers):
            even_pairs = [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]
            odd_pairs = [(p, p + 1) for p in range(1, self.n_spatial - 1, 2)]
            if ell % 2 == 0:
                self.ub_pairs_per_layer.append(even_pairs)
                self.ua_pairs_per_layer.append(odd_pairs)
            else:
                self.ub_pairs_per_layer.append(odd_pairs)
                self.ua_pairs_per_layer.append(even_pairs)

        # Shell-3 distance (only if enabled)
        self.shell3_distance: int = 3 if self.enable_shell3 else 0

        # CAS long-range pairs (distance >= 3)
        self.cas_lr_pairs: List[Tuple[int, int, int]] = []
        for i in range(self.cas_start, self.cas_end):
            for j in range(i + 1, self.cas_end):
                d = j - i
                if d >= 3:
                    self.cas_lr_pairs.append((i, j, d))

        # Bridge neighbors and normalized weights (per CAS orbital)
        env_orbs: List[int] = [o for o in range(self.n_spatial) if o < self.cas_start or o >= self.cas_end]
        self.bridge_neighbors: Dict[int, List[int]] = {P: [] for P in self.cas_orbs}
        self.bridge_weights: Dict[int, List[float]] = {P: [] for P in self.cas_orbs}
        if self.kbridge > 0 and len(env_orbs) > 0:
            for P in self.cas_orbs:
                ranked = sorted(env_orbs, key=lambda Q: abs(Q - P))
                selected = ranked[: min(self.kbridge, len(ranked))]
                raw = [qml.numpy.exp(-abs(Q - P) / max(1e-9, self.bridge_sigma)) for Q in selected]
                s = sum(raw)
                ws = [w / s for w in raw] if s > 1e-12 else [1.0 / len(selected) for _ in selected]
                self.bridge_neighbors[P] = selected
                self.bridge_weights[P] = ws

        # Geminal seed pairs (occupied-virtual)
        n_occ_spatial = max(0, min(self.n_spatial, self.n_elec // 2))
        n_virt_spatial = max(0, self.n_spatial - n_occ_spatial)
        if self.mcas >= 8:
            default_kref = 4
        elif self.mcas >= 6:
            default_kref = 3
        else:
            default_kref = 2
        Kref = min(default_kref, n_occ_spatial, n_virt_spatial)
        self.geminal_pairs: List[Tuple[int, int]] = []
        for k in range(Kref):
            o = n_occ_spatial - 1 - k
            v = n_occ_spatial + k
            if 0 <= o < self.n_spatial and 0 <= v < self.n_spatial:
                self.geminal_pairs.append((o, v))
        self.kref: int = len(self.geminal_pairs)

        # Parameter counting
        n_params = 0
        # Geminal {gamma_k, delta_k}
        n_params += 2 * self.kref
        # Jastrow bins pre and post (shared across layers)
        n_params += 2 * self.n_bj_bins
        # CAS-LR scalar muCAS
        n_params += 1
        # Bridges {Theta_P, Lambda_P} per CAS orbital
        n_params += 2 * self.mcas
        # Per-layer: UB XY angles, Upair2 (4 + optional 1), optional dimer (2), UA XY angles
        self.ub_counts: List[int] = []
        self.ua_counts: List[int] = []
        for ell in range(self.n_layers):
            ub_c = len(self.ub_pairs_per_layer[ell])
            ua_c = len(self.ua_pairs_per_layer[ell])
            self.ub_counts.append(ub_c)
            self.ua_counts.append(ua_c)
            n_params += ub_c
            n_params += 4 + (1 if self.enable_shell3 else 0)
            if self.enable_dimer:
                n_params += 2
            n_params += ua_c
        self.n_params = n_params

    # ----------------- Helpers -----------------
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _xy_spin_restricted(self, phi: float, p: int, q: int) -> None:
        # Spin-adapted XY via orbital rotation (applies same on alpha/beta)
        qml.OrbitalRotation(phi=phi, wires=[self._a(p), self._a(q), self._b(p), self._b(q)])

    def _zz_spin_summed(self, phi: float, p: int, q: int) -> None:
        # Approximate exp(i phi (nPα+nPβ)(nQα+nQβ)) via four controlled phases
        qml.CPhase(phi=phi, wires=[self._a(p), self._a(q)])
        qml.CPhase(phi=phi, wires=[self._a(p), self._b(q)])
        qml.CPhase(phi=phi, wires=[self._b(p), self._a(q)])
        qml.CPhase(phi=phi, wires=[self._b(p), self._b(q)])

    def _pair_lock(self, phi: float, p: int) -> None:
        # exp(i phi nPα nPβ)
        qml.CPhase(phi=phi, wires=[self._a(p), self._b(p)])

    def _shell_matching(self, ell: int, s: int) -> List[Tuple[int, int]]:
        # Disjoint matching within CAS for distance s; parity alternates with layer
        pairs: List[Tuple[int, int]] = []
        parity = (ell + s) % 2
        start = self.cas_start + parity
        end = self.cas_end - s
        for p in range(start, end, 2):
            q = p + s
            if q < self.cas_end:
                pairs.append((p, q))
        return pairs

    def _p_spatial_pairs(self, ell: int) -> List[Tuple[int, int]]:
        # P_spatial^(ell): pairs from UB/UA and CAS shells (exclude CAS-env bridges)
        ps = set()
        for p, q in self.ub_pairs_per_layer[ell] + self.ua_pairs_per_layer[ell]:
            in_cas = (self.cas_start <= p < self.cas_end) and (self.cas_start <= q < self.cas_end)
            in_env = not (self.cas_start <= p < self.cas_end) and not (self.cas_start <= q < self.cas_end)
            if in_cas or in_env:
                ps.add((min(p, q), max(p, q)))
        for s in (1, 2):
            for p, q in self._shell_matching(ell, s):
                ps.add((min(p, q), max(p, q)))
        return sorted(list(ps))

    def _bj_bin(self, p: int, q: int) -> int:
        d = abs(p - q)
        maxd = max(1, self.n_spatial - 1)
        return min(self.n_bj_bins - 1, (d - 1) * self.n_bj_bins // maxd)

    # ----------------- Circuit -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ES-ADJ-s3+cD ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Prepare RHF reference |Φ_RHF>
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.X(wires=w)

        idx = 0
        # U_gem: geminal seed
        for k in range(self.kref):
            gamma_k = params[idx]
            delta_k = params[idx + 1]
            idx += 2
            o, v = self.geminal_pairs[k]
            self._xy_spin_restricted(phi=gamma_k, p=o, q=v)
            self._pair_lock(phi=delta_k, p=o)
            self._pair_lock(phi=delta_k, p=v)

        # Global Jastrow bins
        lambda_pre = [params[idx + b] for b in range(self.n_bj_bins)]
        idx += self.n_bj_bins
        lambda_post = [params[idx + b] for b in range(self.n_bj_bins)]
        idx += self.n_bj_bins

        # Global CAS-LR scalar
        mu_cas = params[idx]
        idx += 1

        # Bridge parameters per CAS orbital
        theta_bridge: Dict[int, float] = {}
        lambda_bridge: Dict[int, float] = {}
        for P in self.cas_orbs:
            theta_bridge[P] = params[idx]
            lambda_bridge[P] = params[idx + 1]
            idx += 2

        # Layered product
        for ell in range(self.n_layers):
            # UB
            for (p, q) in self.ub_pairs_per_layer[ell]:
                phi_pq = params[idx]
                idx += 1
                self._xy_spin_restricted(phi=phi_pq, p=p, q=q)

            # UJ_pre on P_spatial^(ell)
            p_spatial = self._p_spatial_pairs(ell)
            for (p, q) in p_spatial:
                b = self._bj_bin(p, q)
                self._zz_spin_summed(phi=lambda_pre[b], p=p, q=q)

            # Upair2 (shells 1 & 2), optional shell-3 XY-only
            eta1 = params[idx]
            zeta1 = params[idx + 1]
            eta2 = params[idx + 2]
            zeta2 = params[idx + 3]
            idx += 4
            for (p, q) in self._shell_matching(ell, 1):
                self._xy_spin_restricted(phi=eta1, p=p, q=q)
                self._pair_lock(phi=zeta1, p=p)
                self._pair_lock(phi=zeta1, p=q)
            for (p, q) in self._shell_matching(ell, 2):
                self._xy_spin_restricted(phi=eta2, p=p, q=q)
                self._pair_lock(phi=zeta2, p=p)
                self._pair_lock(phi=zeta2, p=q)
            if self.enable_shell3:
                eta3 = params[idx]
                idx += 1
                for (p, q) in self._shell_matching(ell, self.shell3_distance):
                    self._xy_spin_restricted(phi=eta3, p=p, q=q)

            # Ubridge: per-CAS orbital to env neighbors (XY + ZZ with weights)
            for P in self.cas_orbs:
                neighs = self.bridge_neighbors.get(P, [])
                wts = self.bridge_weights.get(P, [])
                for Q, w_hat in zip(neighs, wts):
                    if w_hat == 0.0:
                        continue
                    self._xy_spin_restricted(phi=theta_bridge[P] * w_hat, p=P, q=Q)
                    self._zz_spin_summed(phi=lambda_bridge[P] * w_hat, p=P, q=Q)

            # Conditional minimal dimer before UA (only if enabled)
            if self.enable_dimer:
                chi_l = params[idx]
                ups_l = params[idx + 1]
                idx += 2
                b = self.cas_orbs[0]
                a = self.cas_orbs[1]
                self._xy_spin_restricted(phi=chi_l, p=b, q=a)
                self._pair_lock(phi=ups_l, p=b)
                self._pair_lock(phi=ups_l, p=a)

            # UA
            for (p, q) in self.ua_pairs_per_layer[ell]:
                theta_pq = params[idx]
                idx += 1
                self._xy_spin_restricted(phi=theta_pq, p=p, q=q)

            # UJ_post on P_spatial^(ell)
            for (p, q) in p_spatial:
                b = self._bj_bin(p, q)
                self._zz_spin_summed(phi=lambda_post[b], p=p, q=q)

            # Staged CAS-LR (ell >= 1)
            if ell >= 1 and len(self.cas_lr_pairs) > 0 and abs(mu_cas) > 0.0:
                for (P, Q, d) in self.cas_lr_pairs:
                    k = 1.0 / ((d + self.cas_lr_eps) ** 2)
                    self._zz_spin_summed(phi=mu_cas * k, p=P, q=Q)

        return
