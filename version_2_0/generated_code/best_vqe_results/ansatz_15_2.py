from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGA_XY2C_PJ_GG_K2_Pal_UT(BaseVQEAnsatz):
    """SAGA-XY2C-PJ-GG-K2-Pal-UT ansatz.

    Spin-safe XY backbone with parity-aware ordering (graph-guided heuristic),
    grouped low-rank pair mixer (K=2 by default) with spin-symmetric per-orbital
    corrections, frontier (pi) couplings, optional ZZ rank-2 J layer, and
    palindromic ordering for backbone layers.

    Defaults target high accuracy while keeping O(N) scaling.

    Args:
        device: execution device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int): trotter layers (L). Default 3.
        k_modes (int): number of low-rank pair modes K. Default 2.
        j_rank (int): rank of low-rank ZZ J-coupling. Default 2.
        delta_max (float): clamp for spin-symmetric per-orbital corrections δ. Default 0.05.
        initialize_hf (bool): prepare Hartree–Fock reference. Default True.
        occ_vir_mixer (bool): enable XY mixers within occ/vir subsets. Default True.
        backbone (bool): enable XY two-color backbone. Default True.
        pair_layer (bool): enable low-rank weighted pair XY layer. Default True.
        mix_layer (bool): enable distance-weighted XY mixing (even/odd). Default True.
        zz_layer (bool): enable ZZ J-coupling layer. Default True.
        use_rank2_J (bool): use rank-2 ZZ coupling. Default True.
        use_global_J (bool): use global ZZ if rank-2 disabled. Default False.
        palindromic (bool): palindromic backbone ordering. Default True.
        order_mode (str): spatial ordering heuristic ('occ_vir' only, deterministic). Default 'occ_vir'.
        pi_span (int): number of occ–vir frontier pairs to couple (P_pi width). Default 1.
        xi_decay (float): correlation length for distance-weighted mixing Gamma. Default 1.5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        k_modes: int = 2,
        j_rank: int = 2,
        delta_max: float = 0.05,
        initialize_hf: bool = True,
        occ_vir_mixer: bool = True,
        backbone: bool = True,
        pair_layer: bool = True,
        mix_layer: bool = True,
        zz_layer: bool = True,
        use_rank2_J: bool = True,
        use_global_J: bool = False,
        palindromic: bool = True,
        order_mode: str = "occ_vir",
        pi_span: int = 1,
        xi_decay: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electrons (prefer active electrons if present)
        n_e_act = 0
        n_e_tot = 0
        try:
            n_e_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e_act = 0
        try:
            n_e_tot = int(self.hamiltonian.get_electrons())
        except Exception:
            n_e_tot = 0
        if 0 < n_e_act <= self.n_qubits:
            self.n_electrons = n_e_act
        elif 0 < n_e_tot <= self.n_qubits:
            self.n_electrons = n_e_tot
        else:
            self.n_electrons = min(self.n_qubits, 2 * max(1, self.n_spatial // 2))
        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.K: int = max(1, int(k_modes))
        self.K_eff: int = min(self.K, self.n_spatial)
        self.j_rank: int = max(1, int(j_rank))
        self.j_rank_eff: int = min(self.j_rank, self.n_spatial)
        self.delta_max: float = float(delta_max)
        self.initialize_hf: bool = bool(initialize_hf)
        self.occ_vir_mixer: bool = bool(occ_vir_mixer)
        self.backbone: bool = bool(backbone)
        self.pair_layer: bool = bool(pair_layer)
        self.mix_layer: bool = bool(mix_layer)
        self.zz_layer: bool = bool(zz_layer)
        self.use_rank2_J: bool = bool(use_rank2_J)
        self.use_global_J: bool = bool(use_global_J)
        self.palindromic: bool = bool(palindromic)
        self.order_mode: str = str(order_mode)
        self.pi_span: int = max(0, int(pi_span))
        self.xi_decay: float = float(xi_decay)

        # Deterministic parity-aware spatial ordering (occ first, then vir)
        self.order: List[int] = self._build_spatial_order(self.order_mode)
        self.pos_in_order: List[int] = [0] * self.n_spatial
        for idx, p in enumerate(self.order):
            self.pos_in_order[p] = idx

        # Precompute even/odd matchings under ordering
        self.even_pairs: List[Tuple[int, int]] = self._pairs_even(self.order)
        self.odd_pairs: List[Tuple[int, int]] = self._pairs_odd(self.order)

        # Frontier (pi) pairs across the occ–vir boundary
        self.pi_pairs: List[Tuple[int, int]] = self._frontier_pairs(self.pi_span)

        # Distance-weighted mixing coefficients Gamma(p,q) = exp(-|Δ|/xi)
        self.Gamma: List[List[float]] = self._build_gamma(self.xi_decay)

        # Low-rank spatial modes (DCT-like) for pair layer and J layer
        self.s_modes: List[qml.numpy.ndarray] = self._build_dct_modes(self.K_eff, self.n_spatial)
        self.j_modes: List[qml.numpy.ndarray] = self._build_dct_modes(self.j_rank_eff, self.n_spatial)

        # Parameter count per layer
        per_layer = 0
        # Per-orbital phases
        per_layer += self.n_spatial
        # Occ/Vir mixers
        if self.occ_vir_mixer:
            per_layer += 2
        # XY backbone
        if self.backbone:
            per_layer += 2
        # Frontier pi-couplings
        if self.pi_span > 0 and len(self.pi_pairs) > 0:
            per_layer += 1  # gamma_pi
        # Distance-weighted mixing layer (even/odd scalars)
        if self.mix_layer:
            per_layer += 2  # g_mix_even, g_mix_odd
        # Pair-weighted XY layer
        if self.pair_layer:
            per_layer += 1  # beta_pair
            per_layer += self.K_eff  # gamma_k
            per_layer += self.K_eff * self.n_spatial  # deltas δ_{k,p}
        # ZZ J-coupling
        if self.zz_layer:
            if self.use_rank2_J:
                per_layer += self.j_rank_eff
            elif self.use_global_J:
                per_layer += 1
        self.n_params = self.layers * per_layer

    # --------------------- utilities ---------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _build_spatial_order(self, mode: str) -> List[int]:
        # Deterministic parity-aware: occ block then vir block
        if mode == "occ_vir":
            occ = list(range(self.n_occ_spatial))
            vir = list(range(self.n_occ_spatial, self.n_spatial))
            return occ + vir
        # fallback to identity
        return list(range(self.n_spatial))

    def _pairs_even(self, order: Sequence[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        n = len(order)
        for i in range(0, n - 1, 2):
            pairs.append((order[i], order[i + 1]))
        return pairs

    def _pairs_odd(self, order: Sequence[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        n = len(order)
        for i in range(1, n - 1, 2):
            pairs.append((order[i], order[i + 1]))
        return pairs

    def _frontier_pairs(self, span: int) -> List[Tuple[int, int]]:
        if span <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        left = self.n_occ_spatial - 1
        right = self.n_occ_spatial
        for d in range(span):
            p = left - d
            q = right + d
            if 0 <= p < self.n_spatial and 0 <= q < self.n_spatial:
                pairs.append((p, q))
        return pairs

    def _build_gamma(self, xi: float) -> List[List[float]]:
        n = self.n_spatial
        G = [[0.0 for _ in range(n)] for __ in range(n)]
        if xi <= 0.0:
            return G
        for p in range(n):
            for q in range(n):
                d = abs(self.pos_in_order[p] - self.pos_in_order[q])
                G[p][q] = float(qml.numpy.exp(-d / xi))
        return G

    def _build_dct_modes(self, k: int, n: int) -> List[qml.numpy.ndarray]:
        modes: List[qml.numpy.ndarray] = []
        p = qml.numpy.arange(n)
        for m in range(k):
            if m == 0:
                v = qml.numpy.ones(n)
            else:
                v = qml.numpy.cos(qml.numpy.pi * m * (p + 0.5) / n)
            v = v / (qml.numpy.linalg.norm(v) + 1e-12)
            modes.append(v)
        return modes

    def _apply_xy_pair(self, p: int, q: int, angle) -> None:
        # Spin-safe: apply identical exchange on alpha/beta
        if 2 * max(p, q) + 1 >= self.n_qubits:
            return
        qml.SingleExcitation(angle, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(angle, wires=[self._beta(p), self._beta(q)])

    def _apply_xy_matching(self, pairs: Sequence[Tuple[int, int]], angle) -> None:
        for (p, q) in pairs:
            self._apply_xy_pair(p, q, angle)

    def _apply_backbone(self, theta_even, theta_odd) -> None:
        if self.palindromic:
            for (p, q) in self.even_pairs:
                self._apply_xy_pair(p, q, theta_even)
            for (p, q) in self.odd_pairs:
                self._apply_xy_pair(p, q, theta_odd)
            for (p, q) in self.odd_pairs:
                self._apply_xy_pair(p, q, theta_odd)
            for (p, q) in self.even_pairs:
                self._apply_xy_pair(p, q, theta_even)
        else:
            self._apply_xy_matching(self.even_pairs, theta_even)
            self._apply_xy_matching(self.odd_pairs, theta_odd)

    def _apply_xy_chain_subset(self, subset: Sequence[int], angle) -> None:
        if len(subset) < 2:
            return
        pairs_even = self._pairs_even(subset)
        pairs_odd = self._pairs_odd(subset)
        self._apply_xy_matching(pairs_even, angle)
        self._apply_xy_matching(pairs_odd, angle)

    def _apply_pi_frontier(self, gamma_pi) -> None:
        for (u, v) in self.pi_pairs:
            self._apply_xy_pair(u, v, gamma_pi)

    def _apply_weighted_pair_xy(self, pairs: Sequence[Tuple[int, int]], beta_pair, W: List[List[float]]) -> None:
        for (p, q) in pairs:
            angle = beta_pair * W[p][q]
            self._apply_xy_pair(p, q, angle)

    def _apply_zz_pair(self, p: int, q: int, coeff) -> None:
        if 2 * max(p, q) + 1 >= self.n_qubits:
            return
        angle = coeff / 4.0
        qml.IsingZZ(angle, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingZZ(angle, wires=[self._alpha(p), self._beta(q)])
        qml.IsingZZ(angle, wires=[self._beta(p), self._alpha(q)])
        qml.IsingZZ(angle, wires=[self._beta(p), self._beta(q)])

    def _apply_zz_two_color(self, Z: List[List[float]]) -> None:
        for (p, q) in self.even_pairs:
            c = Z[p][q]
            self._apply_zz_pair(p, q, c)
        for (p, q) in self.odd_pairs:
            c = Z[p][q]
            self._apply_zz_pair(p, q, c)

    # --------------------- circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        idx = 0

        # Hartree–Fock reference (paired filling)
        if self.initialize_hf:
            bs = qml.numpy.zeros(self.n_qubits, dtype=int)
            for p in range(self.n_occ_spatial):
                a, b = self._alpha(p), self._beta(p)
                if a < self.n_qubits:
                    bs[a] = 1
                if b < self.n_qubits and 2 * (p + 1) <= self.n_electrons:
                    bs[b] = 1
            filled = int(qml.numpy.sum(bs))
            if filled < self.n_electrons and 2 * self.n_occ_spatial < self.n_qubits:
                a_next = self._alpha(self.n_occ_spatial)
                if a_next < self.n_qubits:
                    bs[a_next] = 1
            qml.BasisState(state=bs, wires=list(range(self.n_qubits)))

        for _ in range(self.layers):
            # Per-orbital RZ phases (spin-symmetric)
            for p in range(self.n_spatial):
                phi_p = params[idx]
                idx += 1
                a, b = self._alpha(p), self._beta(p)
                if a < self.n_qubits:
                    qml.RZ(phi_p, wires=a)
                if b < self.n_qubits:
                    qml.RZ(phi_p, wires=b)

            # Occ/Vir local XY mixers
            if self.occ_vir_mixer:
                gamma_occ = params[idx]
                gamma_vir = params[idx + 1]
                idx += 2
                occ_subset = [p for p in self.order if p < self.n_occ_spatial]
                vir_subset = [p for p in self.order if p >= self.n_occ_spatial]
                if len(occ_subset) > 1:
                    self._apply_xy_chain_subset(occ_subset, gamma_occ)
                if len(vir_subset) > 1:
                    self._apply_xy_chain_subset(vir_subset, gamma_vir)

            # XY backbone (two-color) under ordering
            if self.backbone:
                theta_e = params[idx]
                theta_o = params[idx + 1]
                idx += 2
                self._apply_backbone(theta_e, theta_o)

            # Frontier pi-couplings across occ–vir boundary
            if self.pi_span > 0 and len(self.pi_pairs) > 0:
                gamma_pi = params[idx]
                idx += 1
                self._apply_pi_frontier(gamma_pi)

            # Distance-weighted mixing (even/odd scalars times Gamma)
            if self.mix_layer:
                g_me = params[idx]
                g_mo = params[idx + 1]
                idx += 2
                for (p, q) in self.even_pairs:
                    w = float(self.Gamma[p][q])
                    if w != 0.0:
                        self._apply_xy_pair(p, q, g_me * w)
                for (p, q) in self.odd_pairs:
                    w = float(self.Gamma[p][q])
                    if w != 0.0:
                        self._apply_xy_pair(p, q, g_mo * w)

            # Pair-weighted XY (low-rank K with spin-safe deltas)
            if self.pair_layer:
                beta_pair = params[idx]
                idx += 1
                gamma_k = [params[idx + k] for k in range(self.K_eff)]
                idx += self.K_eff
                # deltas δ_{k,p} clamped to [-delta_max, delta_max]
                deltas: List[List[float]] = []
                for k in range(self.K_eff):
                    dk: List[float] = []
                    for p in range(self.n_spatial):
                        d_raw = params[idx]
                        idx += 1
                        dk.append(qml.numpy.clip(d_raw, -self.delta_max, self.delta_max))
                    deltas.append(dk)
                # corrected modes s_k(p)
                s_corr: List[List[float]] = []
                for k in range(self.K_eff):
                    base = self.s_modes[k]
                    s_corr.append([base[p] * (1.0 + deltas[k][p]) for p in range(self.n_spatial)])
                # weights W_{pq} = sum_k gamma_k s_k[p] s_k[q]
                W = [[0.0 for _ in range(self.n_spatial)] for __ in range(self.n_spatial)]
                for p in range(self.n_spatial):
                    for q in range(self.n_spatial):
                        acc = 0.0
                        for k in range(self.K_eff):
                            acc += gamma_k[k] * s_corr[k][p] * s_corr[k][q]
                        W[p][q] = acc
                # apply on even matching to control depth
                self._apply_weighted_pair_xy(self.even_pairs, beta_pair, W)

            # ZZ J-couplings (two-color) low-rank or global
            if self.zz_layer:
                Z = [[0.0 for _ in range(self.n_spatial)] for __ in range(self.n_spatial)]
                if self.use_rank2_J:
                    zetas = [params[idx + a] for a in range(self.j_rank_eff)]
                    idx += self.j_rank_eff
                    for p in range(self.n_spatial):
                        for q in range(p + 1, self.n_spatial):
                            coeff = 0.0
                            for a in range(self.j_rank_eff):
                                coeff += zetas[a] * self.j_modes[a][p] * self.j_modes[a][q]
                            Z[p][q] = coeff
                elif self.use_global_J:
                    zeta = params[idx]
                    idx += 1
                    for p in range(self.n_spatial):
                        for q in range(p + 1, self.n_spatial):
                            Z[p][q] = zeta
                self._apply_zz_two_color(Z)

        # end circuit
