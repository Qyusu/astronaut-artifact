from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class LRXJSNPlusAnsatz(BaseVQEAnsatz):
    """LR-XJ Swap-Network Compiled with Pair Micro-Layer and Bin Offsets (LRXJ-SN+).

    Spin-adapted, particle-number and Sz-conserving ansatz with a fermionic swap-network (FSN)
    XY pass, compiled ZZ Jastrow, a sparse seniority-zero pair micro-layer, and optional on-site Jastrow.

    Defaults are chosen for accuracy while remaining device-agnostic and scalable.

    Args:
        device: Backend device wrapper.
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods).
        L (int, optional): Number of layers. Default 2.
        eps (float, optional): Factorization tolerance controlling effective rank R. Default 1e-5.
        eta_zz (float, optional): ZZ sparsity threshold (relative). Default 0.10.
        D (Optional[int], optional): Number of distance/magnitude bins for XY offsets.
            Default min(5, ceil(log2(N))) with N=number of spatial orbitals, at least 2.
        G_top (Optional[int], optional): Micro-layer budget (# top spatial pairs). Default ceil(N/2).
        max_groups (Optional[int], optional): Max micro-layer groups. Default min(8, ceil(log2 N)).
        enable_onsite (bool, optional): Enable on-site alpha-beta Jastrow. Default True.
        xy_skip_threshold (float, optional): Skip XY gates with |theta_eff| below this value. Default 0.0.
        seed (Optional[int], optional): Random seed for any internal ties (not required). Default None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        eps: float = 1e-5,
        eta_zz: float = 0.10,
        D: Optional[int] = None,
        G_top: Optional[int] = None,
        max_groups: Optional[int] = None,
        enable_onsite: bool = True,
        xy_skip_threshold: float = 0.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_electrons: int = max(0, self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.eps: float = float(eps)
        self.eta_zz: float = max(0.0, float(eta_zz))
        if D is None:
            D = int(max(2, min(5, np.ceil(np.log2(self.n_spatial + 1)))))
        self.D: int = max(1, int(D))
        if G_top is None:
            G_top = int(np.ceil(self.n_spatial / 2))
        self.G_top: int = max(0, int(G_top))
        if max_groups is None:
            max_groups = int(min(8, max(1, np.ceil(np.log2(self.n_spatial + 1)))))
        self.max_groups: int = max(1, int(max_groups))
        self.enable_onsite: bool = bool(enable_onsite)
        self.xy_skip_threshold: float = max(0.0, float(xy_skip_threshold))

        # RNG for optional deterministic behavior
        self.rng = np.random.default_rng(seed)

        # Effective low-rank R from tolerance eps (heuristic, capped by N)
        self.R: int = max(1, min(self.n_spatial, int(np.ceil(2.0 * max(0.0, -np.log10(max(self.eps, 1e-12)))))))

        # Precompute structures for compiled weights and groupings
        (
            self.xy_pairs,
            self.xy_pair_to_idx,
            self.xy_bins,
            self.Wxy,  # (E_xy, R)
        ) = self._build_xy_weights()
        (
            self.zz_pairs,
            self.Wzz,  # (E_zz, R)
        ) = self._build_zz_weights()
        self.pair_groups: List[List[Tuple[int, int]]] = self._build_pair_micro_groups()
        self.G: int = len(self.pair_groups)

        # Parameter counts
        self.n_params_layer: int = 2 * self.R + self.D + self.G + (1 if self.enable_onsite else 0)
        self.n_params: int = self.L * self.n_params_layer

    # -------------------------
    # Helper: wires and pair generation
    # -------------------------
    def _alpha_wire(self, p: int) -> Optional[int]:
        w = p
        return w if 0 <= w < self.n_qubits else None

    def _beta_wire(self, p: int) -> Optional[int]:
        w = p + self.n_spatial
        return w if 0 <= w < self.n_qubits else None

    def _all_spatial_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                pairs.append((p, q))
        return pairs

    # -------------------------
    # Precompute weight models (heuristic, integral-free)
    # -------------------------
    def _build_xy_weights(
        self,
    ) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int], Dict[Tuple[int, int], int], qml.numpy.ndarray]:
        pairs = self._all_spatial_pairs()
        E = len(pairs)
        if E == 0:
            return [], {}, {}, qml.numpy.zeros((0, self.R))

        # Distance-based kernels per factor with smooth spatial modulation; normalized per factor
        dists = np.array([abs(q - p) for (p, q) in pairs], dtype=float)
        W = np.zeros((E, self.R), dtype=float)
        ls = np.linspace(0.75, max(0.75, self.n_spatial / 2), num=self.R)
        ls = np.maximum(ls, 1e-3)
        for k in range(self.R):
            lam = ls[k]
            base = np.exp(-dists / lam)
            mod = np.array(
                [
                    0.5
                    + 0.25 * abs(np.sin((k + 1) * np.pi * (p + 0.5) / max(1, self.n_spatial)))
                    + 0.25 * abs(np.sin((k + 1) * np.pi * (q + 0.5) / max(1, self.n_spatial)))
                    for (p, q) in pairs
                ]
            )
            wk = base * mod
            if wk.max() > 0:
                wk = wk / wk.max()
            W[:, k] = wk

        # Distance/magnitude bins via quantiles on dists
        q_edges = np.quantile(dists, q=np.linspace(0, 1, num=self.D + 1))
        q_edges[0] = -np.inf
        q_edges[-1] = np.inf
        bins: Dict[Tuple[int, int], int] = {}
        for (p, q) in pairs:
            d = abs(q - p)
            b = int(np.searchsorted(q_edges, d, side="right") - 1)
            b = min(max(b, 0), self.D - 1)
            bins[(p, q)] = b

        pair_to_idx: Dict[Tuple[int, int], int] = {pairs[i]: i for i in range(E)}
        return pairs, pair_to_idx, bins, qml.numpy.array(W, requires_grad=False)

    def _build_zz_weights(self) -> Tuple[List[Tuple[int, int]], qml.numpy.ndarray]:
        pairs = self._all_spatial_pairs()
        E = len(pairs)
        if E == 0:
            return [], qml.numpy.zeros((0, self.R))

        dists = np.array([abs(q - p) for (p, q) in pairs], dtype=float)
        W = np.zeros((E, self.R), dtype=float)
        ls = np.linspace(0.75, max(0.75, self.n_spatial / 2), num=self.R)
        ls = np.maximum(ls, 1e-3)
        for k in range(self.R):
            lam = ls[k]
            base = np.exp(-dists / lam)
            mod = np.array([0.5 + 0.5 * abs(np.cos((k + 1) * np.pi * (p + q + 1) / max(2, 2 * self.n_spatial))) for (p, q) in pairs])
            wk = base * mod
            if wk.max() > 0:
                wk = wk / wk.max()
            W[:, k] = wk

        # Sparsify by relative threshold on max over k
        max_per_pair = W.max(axis=1)
        thr = self.eta_zz * (max_per_pair.max() if max_per_pair.size > 0 else 1.0)
        keep = max_per_pair >= thr
        kept_idx = np.nonzero(keep)[0]
        kept_pairs = [pairs[i] for i in kept_idx]
        W_kept = W[kept_idx, :] if kept_idx.size > 0 else np.zeros((0, self.R))
        return kept_pairs, qml.numpy.array(W_kept, requires_grad=False)

    def _build_pair_micro_groups(self) -> List[List[Tuple[int, int]]]:
        # Rank by inverse distance proxy for static correlation
        pairs = self._all_spatial_pairs()
        if len(pairs) == 0 or self.G_top <= 0:
            return []
        ranked = sorted(pairs, key=lambda pq: 1.0 / (1.0 + abs(pq[1] - pq[0])), reverse=True)
        top_sel = ranked[: min(self.G_top, len(ranked))]
        if not top_sel:
            return []
        G_groups = int(min(self.max_groups, max(1, int(np.ceil(np.log2(self.n_spatial + 1))))))
        groups: List[List[Tuple[int, int]]] = [[] for _ in range(G_groups)]
        for (p, q) in top_sel:
            d = abs(q - p)
            g = int(d % G_groups)
            groups[g].append((p, q))
        groups = [g for g in groups if len(g) > 0]
        return groups

    # -------------------------
    # Circuit
    # -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ-SN+ ansatz.

        Params layout per layer l in [0, L):
            [alpha_0..alpha_{R-1}, beta_0..beta_{R-1}, delta_0..delta_{D-1}, kappa_0..kappa_{G-1}, (eta)]
        """
        # Prepare Hartree-Fock reference |HF>: occupy lowest spin orbitals
        n_occ_spin = int(min(self.n_qubits, self.n_electrons))
        for w in range(n_occ_spin):
            qml.PauliX(wires=w)

        if self.n_params == 0:
            return

        # Fixed position->wire maps for each spin sector
        wire_pos_alpha: List[int] = [self._alpha_wire(p) for p in range(self.n_spatial)]  # type: ignore
        wire_pos_beta: List[int] = [self._beta_wire(p) for p in range(self.n_spatial)]  # type: ignore

        # Initialize orbital-at-position maps (updated by fSWAPs) and their inverses
        orb_at_pos_alpha: List[int] = list(range(self.n_spatial))
        orb_at_pos_beta: List[int] = list(range(self.n_spatial))

        # Convenience
        E_xy = len(self.xy_pairs)
        E_zz = len(self.zz_pairs)

        # Helper to get Wxy row index
        def _xy_idx(u: int, v: int) -> Optional[int]:
            if u > v:
                u, v = v, u
            return self.xy_pair_to_idx.get((u, v), None)

        # Layers
        for l in range(self.L):
            base = l * self.n_params_layer
            idx = base

            # Extract parameters for this layer
            alpha = [params[idx + k] for k in range(self.R)]
            idx += self.R
            beta = [params[idx + k] for k in range(self.R)]
            idx += self.R
            delta = [params[idx + d] for d in range(self.D)]
            idx += self.D
            kappa = [params[idx + g] for g in range(self.G)] if self.G > 0 else []
            idx += self.G
            eta_val = params[idx] if self.enable_onsite else 0.0
            idx += (1 if self.enable_onsite else 0)

            # A) FSN XY pass for each spin sector (apply to both alpha and beta at the same positions)
            n = self.n_spatial
            if n >= 2 and E_xy > 0:
                T = 2 * n - 2
                for t in range(T):
                    offset = t % 2
                    for ppos in range(offset, n - 1, 2):
                        u = orb_at_pos_alpha[ppos]
                        v = orb_at_pos_alpha[ppos + 1]
                        ii = _xy_idx(u, v)
                        if ii is None:
                            theta_eff = 0.0
                        else:
                            # theta_eff = sum_k beta_k * Wxy + delta_bin
                            theta_eff = 0.0
                            for k in range(self.R):
                                theta_eff = theta_eff + beta[k] * self.Wxy[ii, k]
                            b = self.xy_bins.get((min(u, v), max(u, v)), 0)
                            theta_eff = theta_eff + (delta[b] if self.D > 0 else 0.0)
                        if abs(theta_eff) >= self.xy_skip_threshold:
                            phi_xy = 4.0 * theta_eff
                            wa = wire_pos_alpha[ppos]
                            wb = wire_pos_alpha[ppos + 1]
                            if wa is not None and wb is not None:
                                qml.IsingXY(phi=phi_xy, wires=[wa, wb])
                            wa = wire_pos_beta[ppos]
                            wb = wire_pos_beta[ppos + 1]
                            if wa is not None and wb is not None:
                                qml.IsingXY(phi=phi_xy, wires=[wa, wb])
                        # fSWAP to realize the network (full swap)
                        wa = wire_pos_alpha[ppos]
                        wb = wire_pos_alpha[ppos + 1]
                        if wa is not None and wb is not None:
                            qml.FermionicSWAP(phi=np.pi, wires=[wa, wb])
                        wa = wire_pos_beta[ppos]
                        wb = wire_pos_beta[ppos + 1]
                        if wa is not None and wb is not None:
                            qml.FermionicSWAP(phi=np.pi, wires=[wa, wb])
                        # Update orbital mapping due to fSWAPs
                        orb_at_pos_alpha[ppos], orb_at_pos_alpha[ppos + 1] = (
                            orb_at_pos_alpha[ppos + 1],
                            orb_at_pos_alpha[ppos],
                        )
                        orb_at_pos_beta[ppos], orb_at_pos_beta[ppos + 1] = (
                            orb_at_pos_beta[ppos + 1],
                            orb_at_pos_beta[ppos],
                        )

            # Compute inverse maps: orbital -> current position
            pos_of_orb_alpha = [0] * self.n_spatial
            pos_of_orb_beta = [0] * self.n_spatial
            for pos in range(self.n_spatial):
                pos_of_orb_alpha[orb_at_pos_alpha[pos]] = pos
                pos_of_orb_beta[orb_at_pos_beta[pos]] = pos

            # C) Seniority-zero pair micro-layer
            if self.G > 0:
                for g, group_pairs in enumerate(self.pair_groups):
                    phi_pair = 4.0 * kappa[g]
                    for (p, q) in group_pairs:
                        pa_pos = pos_of_orb_alpha[p]
                        qa_pos = pos_of_orb_alpha[q]
                        pb_pos = pos_of_orb_beta[p]
                        qb_pos = pos_of_orb_beta[q]
                        wa = wire_pos_alpha[pa_pos]
                        wb = wire_pos_alpha[qa_pos]
                        if wa is not None and wb is not None:
                            qml.IsingXY(phi=phi_pair, wires=[wa, wb])
                        wa = wire_pos_beta[pb_pos]
                        wb = wire_pos_beta[qb_pos]
                        if wa is not None and wb is not None:
                            qml.IsingXY(phi=phi_pair, wires=[wa, wb])

            # B) Compiled ZZ Jastrow
            if E_zz > 0:
                for p_idx, (p, q) in enumerate(self.zz_pairs):
                    gamma_eff = 0.0
                    for k in range(self.R):
                        gamma_eff = gamma_eff + alpha[k] * self.Wzz[p_idx, k]
                    phi_zz = -2.0 * gamma_eff  # IsingZZ exp(-i phi/2 ZZ) -> phi=-2*gamma for exp(i gamma ZZ)
                    pa_pos = pos_of_orb_alpha[p]
                    qa_pos = pos_of_orb_alpha[q]
                    pb_pos = pos_of_orb_beta[p]
                    qb_pos = pos_of_orb_beta[q]
                    pa = wire_pos_alpha[pa_pos]
                    qa = wire_pos_alpha[qa_pos]
                    pb = wire_pos_beta[pb_pos]
                    qb = wire_pos_beta[qb_pos]
                    if pa is not None and qa is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pa, qa])
                    if pa is not None and qb is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pa, qb])
                    if pb is not None and qa is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pb, qa])
                    if pb is not None and qb is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pb, qb])

            # D) Optional on-site alpha-beta Jastrow
            if self.enable_onsite:
                phi_on = -2.0 * eta_val
                for p in range(self.n_spatial):
                    pa_pos = pos_of_orb_alpha[p]
                    pb_pos = pos_of_orb_beta[p]
                    pa = wire_pos_alpha[pa_pos]
                    pb = wire_pos_beta[pb_pos]
                    if pa is not None and pb is not None:
                        qml.IsingZZ(phi=phi_on, wires=[pa, pb])
