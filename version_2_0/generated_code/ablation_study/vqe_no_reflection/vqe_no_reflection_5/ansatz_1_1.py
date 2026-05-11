from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class LRXJCPDAnsatz(BaseVQEAnsatz):
    """LR-XJ-Compiled with Pair Micro-Layer and Distance-Bin Offsets (LRXJ-CPD).

    Spin-adapted, number- and Sz-conserving ansatz combining compiled low-rank XY exchanges,
    compiled charge-charge Jastrow terms, a sparse seniority-zero pair micro-layer, and an
    optional on-site alpha-beta Jastrow. The circuit is independent of the number of qubits
    and automatically configures structure from Hamiltonian sizes.

    Hyperparameters use robust defaults designed for accuracy and scalability without requiring
    molecular integrals.

    Args:
        device: Backend device wrapper.
        hamiltonian: MolecularHamiltonian (only get_* methods listed in the task are used).
        L (int, optional): Number of compiled layers. Default 2.
        eps (float, optional): Factorization tolerance controlling the effective rank R. Default 1e-5.
        eta_xy (float, optional): XY edge selection threshold (relative). Default 0.15.
        eta_zz (float, optional): ZZ pair selection threshold (relative). Default 0.10.
        D (int, optional): Number of distance/magnitude bins for XY offsets. Default 4.
        G_top (Optional[int], optional): Budget of top pair edges for the micro-layer. Default ceil(N/2).
        max_groups (Optional[int], optional): Max groups for pair micro-layer. Default min(8, ceil(log2 N)).
        enable_onsite (bool, optional): Enable per-layer on-site alpha-beta Jastrow. Default True.
        seed (Optional[int], optional): Optional seed to stabilize deterministic choices if any. Default None.

    Notes:
        - No measurements are performed in this circuit.
        - The Hartree-Fock state is prepared by occupying the lowest spin-orbitals according to
          the electron count.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        eps: float = 1e-5,
        eta_xy: float = 0.15,
        eta_zz: float = 0.10,
        D: int = 4,
        G_top: Optional[int] = None,
        max_groups: Optional[int] = None,
        enable_onsite: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes from allowed MolecularHamiltonian API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_electrons: int = max(0, self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.eps: float = float(eps)
        self.eta_xy: float = max(0.0, float(eta_xy))
        self.eta_zz: float = max(0.0, float(eta_zz))
        self.D: int = max(1, int(D))
        self.enable_onsite: bool = bool(enable_onsite)

        # Seed for any optional randomized choices (not required for core logic)
        self.rng = np.random.default_rng(seed)

        # Derived quantities
        # Effective rank R from tolerance eps: R ~ 2 * (-log10(eps)), capped by n_spatial.
        self.R: int = max(1, min(self.n_spatial, int(np.ceil(2.0 * max(0.0, -np.log10(max(self.eps, 1e-12)))))))

        # Occupied/virtual spatial orbital partition (closed-shell by default)
        self.n_occ_spatial: int = int(min(self.n_spatial, self.n_electrons // 2))
        self.occ_spatial: List[int] = list(range(self.n_occ_spatial))
        self.virt_spatial: List[int] = list(range(self.n_occ_spatial, self.n_spatial))

        # Micro-layer budget defaults
        if G_top is None:
            G_top = int(np.ceil(self.n_spatial / 2))
        self.G_top: int = max(0, int(G_top))
        if max_groups is None:
            max_groups = int(min(8, max(1, np.ceil(np.log2(self.n_spatial + 1)))))
        self.max_groups: int = max(1, int(max_groups))

        # Precompute structures (weights, edges, bins, groups)
        (
            self.xy_edges,
            self.xy_bins,
            self.Wxy,  # shape: (E_xy, R)
        ) = self._build_compiled_xy()
        (
            self.zz_pairs,
            self.Wzz,  # shape: (E_zz, R)
        ) = self._build_compiled_zz()
        self.pair_groups: List[List[Tuple[int, int]]] = self._build_pair_micro_groups()
        self.G: int = len(self.pair_groups)  # number of groups with at least one pair

        # Total number of trainable parameters per layer: 2R + D + G + 1
        self.n_params_layer: int = 2 * self.R + self.D + self.G + (1 if self.enable_onsite else 0)
        self.n_params: int = self.L * self.n_params_layer

    # -------------------------
    # Precomputation utilities
    # -------------------------
    def _alpha_wire(self, p: int) -> Optional[int]:
        w = p
        return w if 0 <= w < self.n_qubits else None

    def _beta_wire(self, p: int) -> Optional[int]:
        w = p + self.n_spatial
        return w if 0 <= w < self.n_qubits else None

    def _all_xy_candidates(self) -> List[Tuple[int, int]]:
        # All occupied-virtual edges (spatial orbitals)
        edges: List[Tuple[int, int]] = []
        if len(self.occ_spatial) == 0 or len(self.virt_spatial) == 0:
            return edges
        for i in self.occ_spatial:
            for a in self.virt_spatial:
                if a > i:
                    edges.append((i, a))
        return edges

    def _all_zz_candidates(self) -> List[Tuple[int, int]]:
        # All spatial pairs p<q
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                pairs.append((p, q))
        return pairs

    def _ranked_distance_pairs(self) -> List[Tuple[int, int, float]]:
        # Rank by inverse distance as static-correlation proxy
        pairs = self._all_zz_candidates()
        ranked: List[Tuple[int, int, float]] = []
        for p, q in pairs:
            d = abs(q - p)
            score = 1.0 / (1.0 + float(d))
            ranked.append((p, q, score))
        ranked.sort(key=lambda x: x[2], reverse=True)
        return ranked

    def _build_compiled_xy(
        self,
    ) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int], qml.numpy.ndarray]:
        # Candidates and distances
        candidates = self._all_xy_candidates()
        if not candidates:
            return [], {}, qml.numpy.zeros((0, self.R))

        # Build factor-weighted scores per edge using distance-decaying kernels and sinusoidal modulation
        dists = np.array([abs(a - i) for (i, a) in candidates], dtype=float)
        E = len(candidates)
        W = np.zeros((E, self.R), dtype=float)
        # Characteristic length scales across factors
        ls = np.linspace(0.75, max(0.75, self.n_spatial / 2), num=self.R)
        ls = np.maximum(ls, 1e-3)
        for k in range(self.R):
            lam = ls[k]
            # distance kernel
            base = np.exp(-dists / lam)
            # add smooth spatial modulation for diversity
            mod_i = np.array([abs(np.sin((k + 1) * np.pi * (i + 0.5) / max(1, self.n_spatial))) for (i, a) in candidates])
            mod_a = np.array([abs(np.sin((k + 1) * np.pi * (a + 0.5) / max(1, self.n_spatial))) for (i, a) in candidates])
            wk = base * (0.6 * mod_i + 0.4 * mod_a)
            if wk.max() > 0:
                wk = wk / wk.max()  # normalize per factor to max=1
            W[:, k] = wk

        # Select edges by threshold on max_k W
        max_per_edge = W.max(axis=1)
        thresh = self.eta_xy * (max_per_edge.max() if max_per_edge.size > 0 else 1.0)
        keep_mask = max_per_edge >= thresh
        kept_indices = np.nonzero(keep_mask)[0]
        edges = [candidates[t] for t in kept_indices]
        W_kept = W[kept_indices, :] if kept_indices.size > 0 else np.zeros((0, self.R))

        # Distance bins (quantiles) for kept edges
        if len(edges) > 0:
            d_kept = np.array([abs(a - i) for (i, a) in edges], dtype=float)
            # Quantile edges
            quantiles = np.quantile(d_kept, q=np.linspace(0, 1, num=self.D + 1))
            # ensure unique monotonic bin boundaries
            quantiles[0] = -np.inf
            quantiles[-1] = np.inf
            bins: Dict[Tuple[int, int], int] = {}
            for idx, (i, a) in enumerate(edges):
                d = abs(a - i)
                # find bin
                b = int(np.searchsorted(quantiles, d, side="right") - 1)
                b = min(max(b, 0), self.D - 1)
                bins[(i, a)] = b
        else:
            bins = {}

        return edges, bins, qml.numpy.array(W_kept, requires_grad=False)

    def _build_compiled_zz(self) -> Tuple[List[Tuple[int, int]], qml.numpy.ndarray]:
        pairs = self._all_zz_candidates()
        if not pairs:
            return [], qml.numpy.zeros((0, self.R))
        E = len(pairs)
        dists = np.array([abs(q - p) for (p, q) in pairs], dtype=float)
        W = np.zeros((E, self.R), dtype=float)
        ls = np.linspace(0.75, max(0.75, self.n_spatial / 2), num=self.R)
        ls = np.maximum(ls, 1e-3)
        for k in range(self.R):
            lam = ls[k]
            base = np.exp(-dists / lam)
            mod = np.array([abs(np.cos((k + 1) * np.pi * (p + q + 1) / max(2, 2 * self.n_spatial))) for (p, q) in pairs])
            wk = base * (0.5 + 0.5 * mod)
            if wk.max() > 0:
                wk = wk / wk.max()  # normalize per factor
            W[:, k] = wk

        # Select pairs by threshold on max_k W
        max_per_pair = W.max(axis=1)
        thresh = self.eta_zz * (max_per_pair.max() if max_per_pair.size > 0 else 1.0)
        keep_mask = max_per_pair >= thresh
        kept_indices = np.nonzero(keep_mask)[0]
        pairs_kept = [pairs[t] for t in kept_indices]
        W_kept = W[kept_indices, :] if kept_indices.size > 0 else np.zeros((0, self.R))
        return pairs_kept, qml.numpy.array(W_kept, requires_grad=False)

    def _build_pair_micro_groups(self) -> List[List[Tuple[int, int]]]:
        ranked = self._ranked_distance_pairs()
        if self.G_top <= 0 or len(ranked) == 0:
            return []
        # Select top G_top pairs
        selected = [(p, q) for (p, q, s) in ranked[: min(self.G_top, len(ranked))]]
        if not selected:
            return []
        # Determine group count
        G_groups = int(min(self.max_groups, max(1, int(np.ceil(np.log2(self.n_spatial + 1))))))
        # Group by distance modulo G_groups to spread pairs and reduce conflicts
        groups: List[List[Tuple[int, int]]] = [[] for _ in range(G_groups)]
        for (p, q) in selected:
            d = abs(q - p)
            g = int(d % G_groups)
            groups[g].append((p, q))
        # Remove empty groups
        groups = [g for g in groups if len(g) > 0]
        return groups

    # -------------------------
    # Circuit
    # -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRXJ-CPD ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Layout per layer l in [0, L):
                    [alpha_0..alpha_{R-1}, beta_0..beta_{R-1}, delta_0..delta_{D-1}, kappa_0..kappa_{G-1}, (eta)]
        """
        # Prepare Hartree-Fock reference |HF> by occupying lowest spin-orbitals
        n_occ_spin = int(min(self.n_qubits, self.n_electrons))
        for w in range(n_occ_spin):
            qml.PauliX(wires=w)

        if self.n_params == 0:
            return

        # Convenience
        E_xy = len(self.xy_edges)
        E_zz = len(self.zz_pairs)

        # Layered application
        for l in range(self.L):
            base = l * self.n_params_layer
            idx = base

            # alpha_k^{(l)} for ZZ
            alpha = [params[idx + k] for k in range(self.R)]
            idx += self.R
            # beta_k^{(l)} for XY
            beta = [params[idx + k] for k in range(self.R)]
            idx += self.R
            # delta_d^{(l)} for XY bins
            delta = [params[idx + d] for d in range(self.D)]
            idx += self.D
            # kappa_g^{(l)} for pair micro-layer
            kappa = [params[idx + g] for g in range(self.G)] if self.G > 0 else []
            idx += self.G
            # eta^{(l)} for on-site Jastrow
            eta_val = params[idx] if self.enable_onsite else 0.0
            idx += (1 if self.enable_onsite else 0)

            # A) Compiled XY pass
            if E_xy > 0:
                # Effective theta for each edge: sum_k beta_k Wxy[e,k] + delta_{bin(e)}
                for e_idx, (i, a) in enumerate(self.xy_edges):
                    # Sum over rank factors
                    theta_eff = 0.0
                    for k in range(self.R):
                        theta_eff = theta_eff + beta[k] * self.Wxy[e_idx, k]
                    b = self.xy_bins.get((i, a), 0)
                    theta_eff = theta_eff + (delta[b] if self.D > 0 else 0.0)
                    phi_xy = 4.0 * theta_eff  # qml.IsingXY uses exp(i phi/4 (XX+YY))
                    wa = self._alpha_wire(i)
                    wb = self._alpha_wire(a)
                    if wa is not None and wb is not None:
                        qml.IsingXY(phi=phi_xy, wires=[wa, wb])
                    wa = self._beta_wire(i)
                    wb = self._beta_wire(a)
                    if wa is not None and wb is not None:
                        qml.IsingXY(phi=phi_xy, wires=[wa, wb])

            # B) Compiled ZZ Jastrow
            if E_zz > 0:
                for p_idx, (p, q) in enumerate(self.zz_pairs):
                    gamma_eff = 0.0
                    for k in range(self.R):
                        gamma_eff = gamma_eff + alpha[k] * self.Wzz[p_idx, k]
                    phi_zz = -2.0 * gamma_eff  # qml.IsingZZ implements exp(-i phi/2 ZZ)
                    pa = self._alpha_wire(p)
                    qa = self._alpha_wire(q)
                    pb = self._beta_wire(p)
                    qb = self._beta_wire(q)
                    if pa is not None and qa is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pa, qa])
                    if pa is not None and qb is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pa, qb])
                    if pb is not None and qa is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pb, qa])
                    if pb is not None and qb is not None:
                        qml.IsingZZ(phi=phi_zz, wires=[pb, qb])

            # C) Seniority-zero pair micro-layer
            if self.G > 0:
                for g, group_pairs in enumerate(self.pair_groups):
                    phi_pair = 4.0 * kappa[g]
                    for (p, q) in group_pairs:
                        pa = self._alpha_wire(p)
                        qa = self._alpha_wire(q)
                        pb = self._beta_wire(p)
                        qb = self._beta_wire(q)
                        if pa is not None and qa is not None:
                            qml.IsingXY(phi=phi_pair, wires=[pa, qa])
                        if pb is not None and qb is not None:
                            qml.IsingXY(phi=phi_pair, wires=[pb, qb])

            # D) Optional on-site alpha-beta Jastrow
            if self.enable_onsite:
                phi_on = -2.0 * eta_val
                for p in range(self.n_spatial):
                    pa = self._alpha_wire(p)
                    pb = self._beta_wire(p)
                    if pa is not None and pb is not None:
                        qml.IsingZZ(phi=phi_on, wires=[pa, pb])
