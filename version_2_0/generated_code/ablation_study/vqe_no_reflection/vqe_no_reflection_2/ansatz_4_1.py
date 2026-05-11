from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class IR_pfSim_DB_LR(BaseVQEAnsatz):
    """IR-pfSim-DB-LR: Irrep-Aware Pair-fSim Dual-Backbone with Low-Rank Mixer and Micro-Jastrow

    This ansatz conserves particle number and spin using singlet-scalar two-qubit generators.
    It automatically builds two disjoint occ->vir backbones (when possible) and a low-rank
    mixer over a sparse occ-vir edge set. Irrep and MP2 scores are emulated with robust
    fallbacks using only the allowed Hamiltonian API.

    Hyperparameters
    - L: number of layers (default 2)
    - rho_mix: mixer edge density multiplier (default 2.0)
    - rank: low-rank mixer rank R (default 1)
    - seed: random seed for default initialization suggestions (default None)
    - use_active_space: if True, use active electrons/spin-orbitals, else full (default True)
    - clip_alpha: clip mixer XY angles alpha_pq to [0, 0.1] during application (default True)

    Notes
    - The circuit starts from the RHF reference determinant.
    - Only allowed MolecularHamiltonian methods are used.
    - No measurements are performed in this ansatz.

    Example:
        ansatz = IR_pfSim_DB_LR(device=dev, hamiltonian=mol_h)
        # params must have shape (ansatz.n_params,)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        rho_mix: float = 2.0,
        rank: int = 1,
        seed: int | None = None,
        use_active_space: bool = True,
        clip_alpha: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes via allowed API only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        if use_active_space:
            n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
            n_elec = self.hamiltonian.get_active_electrons()
            # Fallback safety: if active space not set or 0, use full values
            if not isinstance(n_spin_orb, int) or n_spin_orb <= 0:
                n_spin_orb = self.hamiltonian.get_spin_orbitals()
            if not isinstance(n_elec, int) or n_elec <= 0:
                n_elec = self.hamiltonian.get_electrons()
        else:
            n_spin_orb = self.hamiltonian.get_spin_orbitals()
            n_elec = self.hamiltonian.get_electrons()

        # Assume standard spin-blocked ordering: [alpha 0..(n_spatial-1), beta 0..(n_spatial-1)]
        self.n_spatial: int = max(1, int(n_spin_orb) // 2)
        self.n_alpha_beta_qubits_match: bool = (self.n_qubits == 2 * self.n_spatial)

        # Closed-shell RHF partition (robust even if odd electrons: floor division)
        n_docc = max(0, min(self.n_spatial, int(n_elec) // 2))
        self.occ_orbs = list(range(n_docc))
        self.vir_orbs = list(range(n_docc, self.n_spatial))
        self.n_occ = len(self.occ_orbs)
        self.n_vir = len(self.vir_orbs)

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.rho_mix: float = float(rho_mix)
        self.rank: int = max(1, int(rank))
        self.clip_alpha: bool = bool(clip_alpha)

        # Build RHF reference bitstring (alpha then beta blocks)
        self.hf_state = self._build_rhf_state()

        # Heuristic in-lieu-of-irrep and MP2 weights using only allowed info
        # w_tilde[p,q] over spatial indices p in occ, q in vir
        self.w_tilde = self._compute_occ_vir_weights()

        # Two disjoint backbone matchings (best effort)
        self.backbone_M1, self.backbone_M2 = self._build_two_backbones(self.w_tilde)

        # Sparse mixer edges E_ov: top-K by score
        max_edges = self.n_occ * self.n_vir
        K = int(round(self.rho_mix * self.n_occ)) if max_edges > 0 else 0
        K = max(0, min(max_edges, K))
        self.mixer_edges = self._select_topK_edges(self.w_tilde, K)

        # Intra-space disjoint matchings (pairs) for occ and vir
        self.occ_pairs = self._disjoint_pairs(self.occ_orbs)
        self.vir_pairs = self._disjoint_pairs(self.vir_orbs)

        # Parameter bookkeeping per layer
        # Per-layer parameters:
        # gamma_occ (1), gamma_vir (1), theta_p (n_occ), lambda_p (n_occ),
        # s (1), u (rank*n_occ), v (rank*n_vir), zeta (1)
        self.per_layer_counts = {
            "gamma_occ": 1,
            "gamma_vir": 1,
            "theta": self.n_occ,
            "lambda": self.n_occ,
            "s": 1,
            "u": self.rank * self.n_occ,
            "v": self.rank * self.n_vir,
            "zeta": 1,
        }
        self._layer_param_layout = self._build_layer_param_layout()
        self.n_params = self.L * self._layer_param_layout["per_layer_total"]

        # Provide a recommended default initialization (not used by circuit)
        self.default_init = self._build_default_init(seed=seed)

    def _alpha_wire(self, p: int) -> int:
        return p

    def _beta_wire(self, p: int) -> int:
        return p + self.n_spatial

    def _build_rhf_state(self) -> np.ndarray:
        bits = np.zeros(shape=(self.n_qubits,), dtype=int)
        # Fill doubly-occupied spatial orbitals in alpha and beta blocks
        for p in self.occ_orbs:
            a = self._alpha_wire(p)
            b = self._beta_wire(p)
            if 0 <= a < self.n_qubits:
                bits[a] = 1
            if 0 <= b < self.n_qubits:
                bits[b] = 1
        return bits

    def _compute_occ_vir_weights(self) -> qml.numpy.ndarray:
        # Heuristic proxy: larger for closer spatial indices; normalized to [0,1]
        if self.n_occ == 0 or self.n_vir == 0:
            return qml.numpy.zeros((self.n_occ, self.n_vir))
        w = np.zeros((self.n_occ, self.n_vir), dtype=float)
        for i, p in enumerate(self.occ_orbs):
            for j, q in enumerate(self.vir_orbs):
                # inverse-distance-like score in spatial index space
                w[i, j] = 1.0 / (1.0 + abs(q - p))
        # Normalize to [0,1]
        maxw = float(np.max(w)) if w.size > 0 else 1.0
        if maxw > 0.0:
            w = w / maxw
        return qml.numpy.array(w, dtype=float)

    def _greedy_matching(self, w: qml.numpy.ndarray, banned_vir: set[int] | None = None) -> list[int]:
        # Return list mapping each occ index i -> absolute spatial vir orbital index
        banned = set() if banned_vir is None else set(banned_vir)
        match = [-1] * self.n_occ
        # For each occ, choose best available vir by descending weight
        for i in range(self.n_occ):
            # sort vir indices by weight descending
            order = np.argsort(-np.asarray(w[i], dtype=float))
            chosen = -1
            for j in order:
                vir_abs = self.vir_orbs[int(j)]
                if vir_abs not in banned:
                    chosen = vir_abs
                    banned.add(vir_abs)
                    break
            # if none available, allow reuse (best-effort fallback)
            if chosen == -1 and self.n_vir > 0:
                chosen = self.vir_orbs[int(order[0])]
            match[i] = int(chosen) if chosen != -1 else -1
        return match

    def _build_two_backbones(self, w: qml.numpy.ndarray) -> tuple[list[int], list[int]]:
        # First disjoint matching M1
        M1 = self._greedy_matching(w, banned_vir=None)
        # Second disjoint matching M2, try to avoid M1 assignments
        banned = set([q for q in M1 if q != -1])
        M2 = self._greedy_matching(w, banned_vir=banned)
        return M1, M2

    def _select_topK_edges(self, w: qml.numpy.ndarray, K: int) -> list[tuple[int, int]]:
        edges: list[tuple[int, int, float]] = []
        for i, p in enumerate(self.occ_orbs):
            for j, q in enumerate(self.vir_orbs):
                edges.append((p, q, float(w[i, j])))
        edges.sort(key=lambda x: x[2], reverse=True)
        top = edges[:K]
        return [(p, q) for (p, q, _) in top]

    def _disjoint_pairs(self, orbs: list[int]) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        for k in range(0, len(orbs) - 1, 2):
            pairs.append((orbs[k], orbs[k + 1]))
        return pairs

    def _build_layer_param_layout(self) -> dict:
        per_layer_total = (
            self.per_layer_counts["gamma_occ"]
            + self.per_layer_counts["gamma_vir"]
            + self.per_layer_counts["theta"]
            + self.per_layer_counts["lambda"]
            + self.per_layer_counts["s"]
            + self.per_layer_counts["u"]
            + self.per_layer_counts["v"]
            + self.per_layer_counts["zeta"]
        )
        # Precompute slices for each block within a layer window
        layout = {}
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
        layout["per_layer_total"] = per_layer_total
        return layout

    def _layer_window(self, layer: int) -> slice:
        Lw = self._layer_param_layout["per_layer_total"]
        start = layer * Lw
        return slice(start, start + Lw)

    def _build_default_init(self, seed: int | None) -> qml.numpy.ndarray:
        size = self.L * self._layer_param_layout["per_layer_total"]
        vec = np.zeros((size,), dtype=float)
        rng = np.random.default_rng(seed if seed is not None else 1337)
        for ell in range(self.L):
            w = self._layer_window(ell)
            layer_view = vec[w]
            # gamma_occ ~ U[0, 0.08], gamma_vir ~ U[0, 0.08]
            layer_view[self._layer_param_layout["gamma_occ_slice"]] = rng.uniform(0.0, 0.08)
            layer_view[self._layer_param_layout["gamma_vir_slice"]] = rng.uniform(0.0, 0.08)
            # theta_p ~ U[0.02, 0.08]
            if self.n_occ > 0:
                layer_view[self._layer_param_layout["theta_slice"]] = rng.uniform(0.02, 0.08, size=self.n_occ)
            # lambda_p ~ U[0.01, 0.06]
            if self.n_occ > 0:
                layer_view[self._layer_param_layout["lambda_slice"]] = rng.uniform(0.01, 0.06, size=self.n_occ)
            # s = 0.06
            layer_view[self._layer_param_layout["s_slice"]] = 0.06
            # u_p^{(r)} ~ U[-0.02, 0.02]
            u_count = self.rank * self.n_occ
            if u_count > 0:
                layer_view[self._layer_param_layout["u_slice"]] = rng.uniform(-0.02, 0.02, size=u_count)
            # v_q^{(r)} ~ U[-0.02, 0.02]
            v_count = self.rank * self.n_vir
            if v_count > 0:
                layer_view[self._layer_param_layout["v_slice"]] = rng.uniform(-0.02, 0.02, size=v_count)
            # zeta ~ U[0, 0.06]
            layer_view[self._layer_param_layout["zeta_slice"]] = rng.uniform(0.0, 0.06)
        return qml.numpy.array(vec, dtype=float)

    def _apply_xy_pair(self, theta: qml.numpy.ndarray | float, wires: tuple[int, int]) -> None:
        # Implements exp(-i (theta/2) (XX+YY)) via IsingXY(phi=-2*theta)
        qml.IsingXY(phi=-2.0 * theta, wires=wires)

    def _apply_pair_fsim(self, theta: qml.numpy.ndarray | float, lam: qml.numpy.ndarray | float, wires: tuple[int, int]) -> None:
        # U_pair = XY(theta) then ZZ(lam)
        qml.IsingXY(phi=-2.0 * theta, wires=wires)
        qml.IsingZZ(phi=lam, wires=wires)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IR-pfSim-DB-LR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this argument.
        """
        # Prepare RHF reference state
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        if self.n_occ == 0 and self.n_vir == 0:
            return

        per = self._layer_param_layout["per_layer_total"]

        for ell in range(self.L):
            w = self._layer_window(ell)
            # Extract layer parameters by slices
            gamma_occ = params[w][self._layer_param_layout["gamma_occ_slice"]][0]
            gamma_vir = params[w][self._layer_param_layout["gamma_vir_slice"]][0]
            theta_p = params[w][self._layer_param_layout["theta_slice"]] if self.n_occ > 0 else qml.numpy.array([])
            lambda_p = params[w][self._layer_param_layout["lambda_slice"]] if self.n_occ > 0 else qml.numpy.array([])
            s_scale = params[w][self._layer_param_layout["s_slice"]][0]
            u_flat = params[w][self._layer_param_layout["u_slice"]] if (self.rank * self.n_occ) > 0 else qml.numpy.array([])
            v_flat = params[w][self._layer_param_layout["v_slice"]] if (self.rank * self.n_vir) > 0 else qml.numpy.array([])
            zeta = params[w][self._layer_param_layout["zeta_slice"]][0]

            # Reshape u and v into (rank, n_occ) and (rank, n_vir)
            if self.rank * self.n_occ > 0:
                u = qml.numpy.reshape(u_flat, (self.rank, self.n_occ))
            else:
                u = qml.numpy.zeros((self.rank, self.n_occ))
            if self.rank * self.n_vir > 0:
                v = qml.numpy.reshape(v_flat, (self.rank, self.n_vir))
            else:
                v = qml.numpy.zeros((self.rank, self.n_vir))

            # 1) Intra-space relaxations on disjoint pairs in occ and vir (alpha and beta)
            for (i, j) in self.occ_pairs:
                ai, aj = self._alpha_wire(i), self._alpha_wire(j)
                bi, bj = self._beta_wire(i), self._beta_wire(j)
                self._apply_xy_pair(theta=gamma_occ, wires=(ai, aj))
                self._apply_xy_pair(theta=gamma_occ, wires=(bi, bj))
            for (u1, v1) in self.vir_pairs:
                au, av = self._alpha_wire(u1), self._alpha_wire(v1)
                bu, bv = self._beta_wire(u1), self._beta_wire(v1)
                self._apply_xy_pair(theta=gamma_vir, wires=(au, av))
                self._apply_xy_pair(theta=gamma_vir, wires=(bu, bv))

            # 2) Backbone M^(1): per occupied, shared params (theta_p, lambda_p)
            for i_occ, p in enumerate(self.occ_orbs):
                if i_occ < len(theta_p):
                    th = theta_p[i_occ]
                    lam = lambda_p[i_occ]
                else:
                    th = 0.0
                    lam = 0.0
                q1 = self.backbone_M1[i_occ] if i_occ < len(self.backbone_M1) else -1
                if q1 != -1:
                    a_p, a_q = self._alpha_wire(p), self._alpha_wire(q1)
                    b_p, b_q = self._beta_wire(p), self._beta_wire(q1)
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(a_p, a_q))
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(b_p, b_q))

            # 3) Micro-Jastrow echo + low-rank mixer on sparse edges
            # Pre-echo ZZ(+zeta)
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=zeta, wires=(self._alpha_wire(p), self._alpha_wire(q)))
                qml.IsingZZ(phi=zeta, wires=(self._beta_wire(p), self._beta_wire(q)))
            # Mixer XY with alpha_pq = s*w_tilde + sum_r u_p^r v_q^r
            for (p_abs, q_abs) in self.mixer_edges:
                # indices in occ/vir lists
                i = p_abs  # since occ_orbs are 0..n_occ-1 in our partition
                j = q_abs - self.n_occ  # vir index within vir list
                base = self.w_tilde[i, j] if (self.n_occ > 0 and self.n_vir > 0) else 0.0
                corr = 0.0
                for r in range(self.rank):
                    up = u[r, i] if (self.n_occ > 0) else 0.0
                    vq = v[r, j] if (self.n_vir > 0) else 0.0
                    corr = corr + up * vq
                alpha_pq = s_scale * base + corr
                if self.clip_alpha:
                    alpha_pq = qml.numpy.clip(alpha_pq, 0.0, 0.1)
                # Apply identically on alpha and beta
                self._apply_xy_pair(theta=alpha_pq, wires=(self._alpha_wire(p_abs), self._alpha_wire(q_abs)))
                self._apply_xy_pair(theta=alpha_pq, wires=(self._beta_wire(p_abs), self._beta_wire(q_abs)))
            # Post-echo ZZ(-zeta)
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta, wires=(self._alpha_wire(p), self._alpha_wire(q)))
                qml.IsingZZ(phi=-zeta, wires=(self._beta_wire(p), self._beta_wire(q)))

            # 4) Backbone M^(2): same shared (theta_p, lambda_p)
            for i_occ, p in enumerate(self.occ_orbs):
                if i_occ < len(theta_p):
                    th = theta_p[i_occ]
                    lam = lambda_p[i_occ]
                else:
                    th = 0.0
                    lam = 0.0
                q2 = self.backbone_M2[i_occ] if i_occ < len(self.backbone_M2) else -1
                if q2 != -1:
                    a_p, a_q = self._alpha_wire(p), self._alpha_wire(q2)
                    b_p, b_q = self._beta_wire(p), self._beta_wire(q2)
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(a_p, a_q))
                    self._apply_pair_fsim(theta=th, lam=lam, wires=(b_p, b_q))

        # No measurements here
