from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
from typing import Optional, List, Tuple, Dict
import warnings as _warnings

# Silence NumPy 2.0 deprecation warning originating from ndarray subclasses
_warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class IR_pfSim_DB_LR_VIC(BaseVQEAnsatz):
    """IR-pfSim-DB-LR+VIC: Dual-Backbone Pair-fSim with Low-Rank Mixer and Irrep-Binned VIC.

    Particle-number and spin-conserving ansatz using singlet-scalar XY/ZZ generators.
    Automatically builds two disjoint occ->vir backbones, a sparse low-rank mixer, and
    virtual-interference couplers (VIC) binned by pseudo-irreps.

    Hyperparameters (with defaults):
    - L: number of layers (default 2)
    - rho_mix: mixer edge density multiplier (default 2.0)
    - rank: low-rank mixer rank R (default 1)
    - seed: RNG seed for default initialization (default None)
    - use_active_space: use active space sizes if available (default True)
    - clip_alpha: clip mixer XY angles to [0, 0.1] (default True)
    - n_irrep_bins: number of pseudo-irrep bins for spatial orbitals (default 4)
    - enable_vic_mixed: include a shared VIC parameter for cross-irrep pairs (default False)

    Notes:
    - Only uses allowed MolecularHamiltonian API methods.
    - No measurements are performed here; this class only defines the state-preparation circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        rho_mix: float = 2.0,
        rank: int = 1,
        seed: Optional[int] = None,
        use_active_space: bool = True,
        clip_alpha: bool = True,
        n_irrep_bins: int = 4,
        enable_vic_mixed: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        if use_active_space:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            n_elec = self.hamiltonian.get_active_electrons()
            if not isinstance(n_spin_orb, int) or n_spin_orb <= 0:
                n_spin_orb = self.hamiltonian.get_spin_orbitals()
            if not isinstance(n_elec, int) or n_elec <= 0:
                n_elec = self.hamiltonian.get_electrons()
        else:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
            n_elec = self.hamiltonian.get_electrons()

        # Spatial orbitals from available info, robust to minor inconsistencies
        self.n_spatial: int = max(1, min(int(self.n_qubits), int(n_spin_orb)) // 2)

        # Occupied/virtual partition assuming closed-shell RHF
        n_docc = max(0, min(self.n_spatial, int(n_elec) // 2))
        self.occ_orbs: List[int] = list(range(n_docc))
        self.vir_orbs: List[int] = list(range(n_docc, self.n_spatial))
        self.n_occ: int = len(self.occ_orbs)
        self.n_vir: int = len(self.vir_orbs)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.rho_mix: float = float(rho_mix)
        self.rank: int = max(1, int(rank))
        self.clip_alpha: bool = bool(clip_alpha)
        self.n_irrep_bins: int = max(1, int(n_irrep_bins))
        self.enable_vic_mixed: bool = bool(enable_vic_mixed)

        # RHF reference state (alpha then beta blocks)
        self.hf_state = self._build_rhf_state()

        # Pseudo-irreps: contiguous binning across spatial orbitals
        self.irrep_labels: List[int] = self._assign_irreps(self.n_spatial, self.n_irrep_bins)
        self.occ_irreps: List[int] = [self.irrep_labels[p] for p in self.occ_orbs]
        self.vir_irreps: List[int] = [self.irrep_labels[q] for q in self.vir_orbs]
        self.vic_irreps_sorted: List[int] = sorted(set(self.vir_irreps))
        self.vic_irrep_to_index: Dict[int, int] = {r: i for i, r in enumerate(self.vic_irreps_sorted)}

        # Index maps for occ/vir spatial to block indices
        self.occ_index_map: Dict[int, int] = {p: i for i, p in enumerate(self.occ_orbs)}
        self.vir_index_map: Dict[int, int] = {q: j for j, q in enumerate(self.vir_orbs)}

        # Heuristic MP2-like weights restricted by pseudo-irreps
        self.w_base = self._compute_base_weights()
        self.w_tilde = self._apply_irrep_mask(self.w_base)

        # Backbones M1, M2 (best-effort disjoint matchings)
        self.backbone_M1, self.backbone_M2 = self._build_two_backbones(self.w_tilde, self.w_base)

        # Sparse mixer edges: top-K in-irrep; fallback fill with cross-irrep by base weights
        max_edges = self.n_occ * self.n_vir
        K = int(round(self.rho_mix * self.n_occ)) if max_edges > 0 else 0
        K = max(0, min(max_edges, K))
        self.mixer_edges: List[Tuple[int, int]] = self._select_topK_edges(K)

        # Intra-space disjoint matchings (pairs) in occ and vir
        self.occ_pairs: List[Tuple[int, int]] = self._disjoint_pairs(self.occ_orbs)
        self.vir_pairs: List[Tuple[int, int]] = self._disjoint_pairs(self.vir_orbs)

        # VIC pairing groups (computed per occupied p)
        self.vic_pairs_by_irrep: Dict[int, List[Tuple[int, int]]] = {}
        self.vic_mixed_pairs: List[Tuple[int, int]] = []
        self._prepare_vic_pairs()

        # Parameter bookkeeping per layer
        # Scalars per layer: gamma_occ, gamma_vir, s, zeta
        # Vectors per layer: theta[n_occ], lambda[n_occ], u[rank*n_occ], v[rank*n_vir]
        # VIC psi per virtual irrep, and optional psi_mix
        self.per_layer_counts = {
            "gamma_occ": 1,
            "gamma_vir": 1,
            "theta": self.n_occ,
            "lambda": self.n_occ,
            "s": 1,
            "u": self.rank * self.n_occ,
            "v": self.rank * self.n_vir,
            "zeta": 1,
            "psi_vic": len(self.vic_irreps_sorted),
            "psi_mix": 1 if self.enable_vic_mixed else 0,
        }
        self._layer_param_layout = self._build_layer_param_layout()
        self.n_params = self.L * self._layer_param_layout["per_layer_total"]

        # Recommended default initialization vector
        self.default_init = self._build_default_init(seed=seed)

    # ---------------- Utility: wires and state ----------------
    def _alpha_wire(self, p: int) -> int:
        return p

    def _beta_wire(self, p: int) -> int:
        return p + self.n_spatial

    def _build_rhf_state(self) -> qml.numpy.ndarray:
        bits = qml.numpy.zeros(shape=(self.n_qubits,), dtype=int)
        for p in self.occ_orbs:
            a = self._alpha_wire(p)
            b = self._beta_wire(p)
            if 0 <= a < self.n_qubits:
                bits[a] = 1
            if 0 <= b < self.n_qubits:
                bits[b] = 1
        return bits

    # ---------------- Construction helpers ----------------
    def _assign_irreps(self, n_spatial: int, n_bins: int) -> List[int]:
        # Contiguous partition of orbitals into n_bins groups
        labels = [0] * n_spatial
        for p in range(n_spatial):
            # bin index via scaled floor to keep contiguity
            r = min(n_bins - 1, int(np.floor((p * n_bins) / max(1, n_spatial))))
            labels[p] = r
        return labels

    def _compute_base_weights(self) -> qml.numpy.ndarray:
        # Base heuristic: inverse index distance
        if self.n_occ == 0 or self.n_vir == 0:
            return qml.numpy.zeros((self.n_occ, self.n_vir))
        w = qml.numpy.zeros((self.n_occ, self.n_vir))
        for i, p in enumerate(self.occ_orbs):
            for j, q in enumerate(self.vir_orbs):
                w[i, j] = 1.0 / (1.0 + abs(q - p))
        # Normalize to [0,1]
        maxw = qml.numpy.max(w) if w.size > 0 else 1.0
        if float(maxw) > 0.0:
            w = w / maxw
        return w

    def _apply_irrep_mask(self, w_base: qml.numpy.ndarray) -> qml.numpy.ndarray:
        if self.n_occ == 0 or self.n_vir == 0:
            return qml.numpy.zeros((self.n_occ, self.n_vir))
        w = qml.numpy.zeros_like(w_base)
        for i, p in enumerate(self.occ_orbs):
            ir_p = self.occ_irreps[i]
            for j, q in enumerate(self.vir_orbs):
                ir_q = self.vir_irreps[j]
                if ir_p == ir_q:
                    w[i, j] = w_base[i, j]
                else:
                    w[i, j] = 0.0
        return w

    def _greedy_matching(self, w_pref: qml.numpy.ndarray, w_fallback: qml.numpy.ndarray, banned_vir: Optional[set] = None) -> List[int]:
        banned = set() if banned_vir is None else set(banned_vir)
        match: List[int] = [-1] * self.n_occ
        for i in range(self.n_occ):
            order_pref = qml.numpy.argsort(-w_pref[i])
            chosen = -1
            for j in order_pref:
                vir_abs = self.vir_orbs[int(j)]
                if vir_abs not in banned and float(w_pref[i, int(j)]) > 0.0:
                    chosen = vir_abs
                    banned.add(vir_abs)
                    break
            # fallback: best by base weight (may be cross-irrep)
            if chosen == -1 and self.n_vir > 0:
                order_base = qml.numpy.argsort(-w_fallback[i])
                for j in order_base:
                    vir_abs = self.vir_orbs[int(j)]
                    if vir_abs not in banned:
                        chosen = vir_abs
                        banned.add(vir_abs)
                        break
            match[i] = int(chosen) if chosen != -1 else -1
        return match

    def _build_two_backbones(self, w_pref: qml.numpy.ndarray, w_base: qml.numpy.ndarray) -> Tuple[List[int], List[int]]:
        M1 = self._greedy_matching(w_pref=w_pref, w_fallback=w_base, banned_vir=None)
        banned = set([q for q in M1 if q != -1])
        M2 = self._greedy_matching(w_pref=w_pref, w_fallback=w_base, banned_vir=banned)
        return M1, M2

    def _select_topK_edges(self, K: int) -> List[Tuple[int, int]]:
        # First collect in-irrep edges by w_tilde
        edges_in: List[Tuple[int, int, float]] = []
        edges_cross: List[Tuple[int, int, float]] = []
        for i, p in enumerate(self.occ_orbs):
            for j, q in enumerate(self.vir_orbs):
                wt = float(self.w_tilde[i, j])
                wb = float(self.w_base[i, j])
                if wt > 0.0:
                    edges_in.append((p, q, wt))
                else:
                    edges_cross.append((p, q, wb))
        edges_in.sort(key=lambda x: x[2], reverse=True)
        edges_cross.sort(key=lambda x: x[2], reverse=True)
        chosen = edges_in[:K]
        if len(chosen) < K:
            chosen += edges_cross[: (K - len(chosen))]
        return [(p, q) for (p, q, _) in chosen]

    def _disjoint_pairs(self, orbs: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for k in range(0, len(orbs) - 1, 2):
            pairs.append((orbs[k], orbs[k + 1]))
        return pairs

    def _prepare_vic_pairs(self) -> None:
        # For each occupied p, determine q1 and q2; if both valid and same irrep, group them
        for i_occ, p in enumerate(self.occ_orbs):
            q1 = self.backbone_M1[i_occ] if i_occ < len(self.backbone_M1) else -1
            q2 = self.backbone_M2[i_occ] if i_occ < len(self.backbone_M2) else -1
            if q1 == -1 or q2 == -1:
                continue
            # Map to vir indices to query irrreps
            if (q1 not in self.vir_index_map) or (q2 not in self.vir_index_map):
                continue
            ir1 = self.vir_irreps[self.vir_index_map[q1]]
            ir2 = self.vir_irreps[self.vir_index_map[q2]]
            if ir1 == ir2:
                idx = self.vic_irrep_to_index.get(ir1, None)
                if idx is not None:
                    self.vic_pairs_by_irrep.setdefault(ir1, []).append((q1, q2))
            else:
                if self.enable_vic_mixed:
                    self.vic_mixed_pairs.append((q1, q2))

    def _build_layer_param_layout(self) -> Dict:
        per_layer_total = (
            self.per_layer_counts["gamma_occ"]
            + self.per_layer_counts["gamma_vir"]
            + self.per_layer_counts["theta"]
            + self.per_layer_counts["lambda"]
            + self.per_layer_counts["s"]
            + self.per_layer_counts["u"]
            + self.per_layer_counts["v"]
            + self.per_layer_counts["zeta"]
            + self.per_layer_counts["psi_vic"]
            + self.per_layer_counts["psi_mix"]
        )
        layout: Dict[str, slice | int] = {}
        offset = 0
        layout["gamma_occ_slice"] = slice(offset, offset + 1)
        offset += 1
        layout["gamma_vir_slice"] = slice(offset, offset + 1)
        offset += 1
        layout["theta_slice"] = slice(offset, offset + self.n_occ)
        offset += self.n_occ
        layout["lambda_slice"] = slice(offset, offset + self.n_occ)
        offset += self.n_occ
        layout["s_slice"] = slice(offset, offset + 1)
        offset += 1
        layout["u_slice"] = slice(offset, offset + self.rank * self.n_occ)
        offset += self.rank * self.n_occ
        layout["v_slice"] = slice(offset, offset + self.rank * self.n_vir)
        offset += self.rank * self.n_vir
        layout["zeta_slice"] = slice(offset, offset + 1)
        offset += 1
        layout["psi_vic_slice"] = slice(offset, offset + len(self.vic_irreps_sorted))
        offset += len(self.vic_irreps_sorted)
        if self.enable_vic_mixed:
            layout["psi_mix_slice"] = slice(offset, offset + 1)
            offset += 1
        else:
            layout["psi_mix_slice"] = slice(offset, offset)  # empty
        layout["per_layer_total"] = per_layer_total
        return layout

    def _layer_window(self, layer: int) -> slice:
        Lw = self._layer_param_layout["per_layer_total"]
        start = layer * Lw
        return slice(start, start + Lw)

    def _shift_slice(self, base: slice, offset: int) -> slice:
        # Helper to offset a slice by an integer amount
        return slice(offset + base.start, offset + base.stop)

    def _build_default_init(self, seed: Optional[int]) -> qml.numpy.ndarray:
        size = self.L * self._layer_param_layout["per_layer_total"]
        vec = np.zeros((size,), dtype=float)
        rng = np.random.default_rng(seed if seed is not None else 2027)
        per = self._layer_param_layout["per_layer_total"]
        for ell in range(self.L):
            s_layer = ell * per
            # gamma_occ, gamma_vir ~ U[0, 0.08]
            sl = self._shift_slice(self._layer_param_layout["gamma_occ_slice"], s_layer)
            vec[sl] = rng.uniform(0.0, 0.08)
            sl = self._shift_slice(self._layer_param_layout["gamma_vir_slice"], s_layer)
            vec[sl] = rng.uniform(0.0, 0.08)
            # theta_p ~ U[0.02, 0.08]
            if self.n_occ > 0:
                sl = self._shift_slice(self._layer_param_layout["theta_slice"], s_layer)
                vec[sl] = rng.uniform(0.02, 0.08, size=self.n_occ)
            # lambda_p ~ U[0.01, 0.06]
            if self.n_occ > 0:
                sl = self._shift_slice(self._layer_param_layout["lambda_slice"], s_layer)
                vec[sl] = rng.uniform(0.01, 0.06, size=self.n_occ)
            # s = 0.06
            sl = self._shift_slice(self._layer_param_layout["s_slice"], s_layer)
            vec[sl] = 0.06
            # u ~ U[-0.02, 0.02]
            u_count = self.rank * self.n_occ
            if u_count > 0:
                sl = self._shift_slice(self._layer_param_layout["u_slice"], s_layer)
                vec[sl] = rng.uniform(-0.02, 0.02, size=u_count)
            # v ~ U[-0.02, 0.02]
            v_count = self.rank * self.n_vir
            if v_count > 0:
                sl = self._shift_slice(self._layer_param_layout["v_slice"], s_layer)
                vec[sl] = rng.uniform(-0.02, 0.02, size=v_count)
            # zeta ~ U[0, 0.06]
            sl = self._shift_slice(self._layer_param_layout["zeta_slice"], s_layer)
            vec[sl] = rng.uniform(0.0, 0.06)
            # psi_vic per irrep ~ U[0, 0.06]
            vic_count = len(self.vic_irreps_sorted)
            if vic_count > 0:
                sl = self._shift_slice(self._layer_param_layout["psi_vic_slice"], s_layer)
                vec[sl] = rng.uniform(0.0, 0.06, size=vic_count)
            # psi_mix ~ U[0, 0.06] if enabled
            if self.enable_vic_mixed:
                sl = self._shift_slice(self._layer_param_layout["psi_mix_slice"], s_layer)
                vec[sl] = rng.uniform(0.0, 0.06)
        return qml.numpy.array(vec, dtype=float)

    # ---------------- Gate primitives ----------------
    def _apply_xy_pair(self, theta: qml.numpy.ndarray | float, wires: Tuple[int, int]) -> None:
        # exp(-i (theta/2) (XX + YY)) implemented by IsingXY(phi = -2*theta)
        qml.IsingXY(phi=-2.0 * theta, wires=wires)

    def _apply_pair_fsim(self, theta: qml.numpy.ndarray | float, lam: qml.numpy.ndarray | float, wires: Tuple[int, int]) -> None:
        # U_pair = XY(theta) followed by ZZ(lambda)
        qml.IsingXY(phi=-2.0 * theta, wires=wires)
        qml.IsingZZ(phi=lam, wires=wires)

    # ---------------- Circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the IR-pfSim-DB-LR+VIC ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Prepare RHF reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        if self.n_occ == 0 and self.n_vir == 0:
            return

        per = self._layer_param_layout["per_layer_total"]

        for ell in range(self.L):
            w = self._layer_window(ell)

            gamma_occ = params[w][self._layer_param_layout["gamma_occ_slice"]][0]
            gamma_vir = params[w][self._layer_param_layout["gamma_vir_slice"]][0]
            theta_p = params[w][self._layer_param_layout["theta_slice"]] if self.n_occ > 0 else qml.numpy.array([])
            lambda_p = params[w][self._layer_param_layout["lambda_slice"]] if self.n_occ > 0 else qml.numpy.array([])
            s_scale = params[w][self._layer_param_layout["s_slice"]][0]
            u_flat = params[w][self._layer_param_layout["u_slice"]] if (self.rank * self.n_occ) > 0 else qml.numpy.array([])
            v_flat = params[w][self._layer_param_layout["v_slice"]] if (self.rank * self.n_vir) > 0 else qml.numpy.array([])
            zeta = params[w][self._layer_param_layout["zeta_slice"]][0]
            psi_vic = params[w][self._layer_param_layout["psi_vic_slice"]] if len(self.vic_irreps_sorted) > 0 else qml.numpy.array([])
            psi_mix = params[w][self._layer_param_layout["psi_mix_slice"]][0] if self.enable_vic_mixed else 0.0

            # Reshape u and v
            if self.rank * self.n_occ > 0:
                u = qml.numpy.reshape(u_flat, (self.rank, self.n_occ))
            else:
                u = qml.numpy.zeros((self.rank, self.n_occ))
            if self.rank * self.n_vir > 0:
                v = qml.numpy.reshape(v_flat, (self.rank, self.n_vir))
            else:
                v = qml.numpy.zeros((self.rank, self.n_vir))

            # 1) Intra-space relaxations on disjoint pairs (alpha and beta)
            for (i, j) in self.occ_pairs:
                self._apply_xy_pair(theta=gamma_occ, wires=(self._alpha_wire(i), self._alpha_wire(j)))
                self._apply_xy_pair(theta=gamma_occ, wires=(self._beta_wire(i), self._beta_wire(j)))
            for (u1, v1) in self.vir_pairs:
                self._apply_xy_pair(theta=gamma_vir, wires=(self._alpha_wire(u1), self._alpha_wire(v1)))
                self._apply_xy_pair(theta=gamma_vir, wires=(self._beta_wire(u1), self._beta_wire(v1)))

            # 2) Backbone M^(1)
            for i_occ, p in enumerate(self.occ_orbs):
                th = theta_p[i_occ] if i_occ < len(theta_p) else 0.0
                lam = lambda_p[i_occ] if i_occ < len(lambda_p) else 0.0
                q1 = self.backbone_M1[i_occ] if i_occ < len(self.backbone_M1) else -1
                if q1 != -1:
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(self._alpha_wire(p), self._alpha_wire(q1)))
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(self._beta_wire(p), self._beta_wire(q1)))

            # 3) Micro-Jastrow echo + low-rank mixer
            for (p_abs, q_abs) in self.mixer_edges:
                qml.IsingZZ(phi=zeta, wires=(self._alpha_wire(p_abs), self._alpha_wire(q_abs)))
                qml.IsingZZ(phi=zeta, wires=(self._beta_wire(p_abs), self._beta_wire(q_abs)))
            for (p_abs, q_abs) in self.mixer_edges:
                i = self.occ_index_map.get(p_abs, None)
                j = self.vir_index_map.get(q_abs, None)
                if i is None or j is None:
                    base = 0.0
                else:
                    base = self.w_tilde[i, j]
                corr = 0.0
                for r in range(self.rank):
                    up = u[r, i] if (self.n_occ > 0) else 0.0
                    vq = v[r, j] if (self.n_vir > 0) else 0.0
                    corr = corr + up * vq
                alpha_pq = s_scale * base + corr
                if self.clip_alpha:
                    alpha_pq = qml.numpy.clip(alpha_pq, 0.0, 0.1)
                self._apply_xy_pair(theta=alpha_pq, wires=(self._alpha_wire(p_abs), self._alpha_wire(q_abs)))
                self._apply_xy_pair(theta=alpha_pq, wires=(self._beta_wire(p_abs), self._beta_wire(q_abs)))
            for (p_abs, q_abs) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta, wires=(self._alpha_wire(p_abs), self._alpha_wire(q_abs)))
                qml.IsingZZ(phi=-zeta, wires=(self._beta_wire(p_abs), self._beta_wire(q_abs)))

            # 4) VIC: XY couplers between q1(p) and q2(p), binned by virtual irrep
            # per-irrep psi values are ordered by vic_irreps_sorted
            psi_map: Dict[int, float] = {r: (psi_vic[self.vic_irrep_to_index[r]] if len(psi_vic) > 0 else 0.0) for r in self.vic_irreps_sorted}
            # same-irrep pairs
            for r, pairs in self.vic_pairs_by_irrep.items():
                psi = psi_map.get(r, 0.0)
                for (qa, qb) in pairs:
                    self._apply_xy_pair(theta=psi, wires=(self._alpha_wire(qa), self._alpha_wire(qb)))
                    self._apply_xy_pair(theta=psi, wires=(self._beta_wire(qa), self._beta_wire(qb)))
            # mixed pairs (optional)
            if self.enable_vic_mixed and len(self.vic_mixed_pairs) > 0:
                for (qa, qb) in self.vic_mixed_pairs:
                    self._apply_xy_pair(theta=psi_mix, wires=(self._alpha_wire(qa), self._alpha_wire(qb)))
                    self._apply_xy_pair(theta=psi_mix, wires=(self._beta_wire(qa), self._beta_wire(qb)))

            # 5) Backbone M^(2)
            for i_occ, p in enumerate(self.occ_orbs):
                th = theta_p[i_occ] if i_occ < len(theta_p) else 0.0
                lam = lambda_p[i_occ] if i_occ < len(lambda_p) else 0.0
                q2 = self.backbone_M2[i_occ] if i_occ < len(self.backbone_M2) else -1
                if q2 != -1:
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(self._alpha_wire(p), self._alpha_wire(q2)))
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(self._beta_wire(p), self._beta_wire(q2)))

        # No measurements here
