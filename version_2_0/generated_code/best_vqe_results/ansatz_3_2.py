from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as pnp
import math


class SAGAPBG2MPalV3(BaseVQEAnsatz):
    """SAGA-PBG-2M-Pal-v3: Validated Chemistry-Aware Dual-Backbone Palindromic
    Ansatz with S^2-Conscious Primitives and Costed Compilation.

    Spin-adapted, palindromic Givens-based ansatz with sparse chemistry-aware mixer,
    pair-hopping (seniority-zero), and optional intra-virtual chain. The design is
    independent of the number of qubits and adapts to active electrons/orbitals.

    Args:
        device (BaseDevice): QXMT device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper.
        n_layers (int, optional): Number of palindromic layers. Defaults to 2.
        k_cycle (int, optional): K for backbone target cycling per layer. Defaults to 2.
        tau_cum (float, optional): Mixer cumulative weight threshold per occupied orbital. Defaults to 0.90.
        s_max (int, optional): Max mixer edges per occupied orbital. Defaults to 6.
        use_per_occ_gain (bool, optional): Enable g_p gains in mixer. Defaults to True.
        enable_pair_block (bool, optional): Enable seniority-zero pair-hopping block. Defaults to True.
        enable_pi_block (bool, optional): Enable virtual-space Givens chain block. Defaults to True.
        init_hf_state (bool, optional): Prepare closed-shell HF reference. Defaults to True.
        weight_scale (float, optional): Mixer weight scale. Defaults to 1.0.
        decay_tau (float, optional): Exponential distance-decay for mixer weights. Defaults to 2.0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        k_cycle: int = 2,
        tau_cum: float = 0.90,
        s_max: int = 6,
        use_per_occ_gain: bool = True,
        enable_pair_block: bool = True,
        enable_pi_block: bool = True,
        init_hf_state: bool = True,
        weight_scale: float = 1.0,
        decay_tau: float = 2.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # Electrons (prefer active if available)
        try:
            n_active_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_active_elec = 0
        if n_active_elec is None or n_active_elec <= 0:
            try:
                n_active_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_active_elec = 0
        self.n_occ_spatial: int = max(0, min(self.n_spatial_orbitals, n_active_elec // 2))
        self.n_vir_spatial: int = max(0, self.n_spatial_orbitals - self.n_occ_spatial)

        # Index partitions (spatial orbitals)
        self.occ_orbs: List[int] = list(range(self.n_occ_spatial))
        self.vir_orbs: List[int] = list(range(self.n_occ_spatial, self.n_spatial_orbitals))

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.k_cycle: int = max(1, int(k_cycle))
        self.tau_cum: float = float(tau_cum)
        self.s_max: int = max(0, int(s_max))
        self.use_per_occ_gain: bool = bool(use_per_occ_gain)
        self.enable_pair_block: bool = bool(enable_pair_block)
        self.enable_pi_block: bool = bool(enable_pi_block)
        self.init_hf_state: bool = bool(init_hf_state)
        self.weight_scale: float = float(weight_scale)
        self.decay_tau: float = float(decay_tau)

        # Precompute adjacency/topology
        self._occ_adj_pairs: List[Tuple[int, int]] = [
            (self.occ_orbs[i], self.occ_orbs[i + 1]) for i in range(max(0, len(self.occ_orbs) - 1))
        ]
        self._vir_adj_pairs: List[Tuple[int, int]] = [
            (self.vir_orbs[i], self.vir_orbs[i + 1]) for i in range(max(0, len(self.vir_orbs) - 1))
        ]
        self._G_pairs: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(0, self.n_spatial_orbitals - 1))
        ]
        # Virtual chain for pi-block (adjacent chain)
        self._P_pi_pairs: List[Tuple[int, int]] = [
            (self.vir_orbs[i], self.vir_orbs[i + 1]) for i in range(max(0, len(self.vir_orbs) - 1))
        ]

        # Helper: nearest virtual target for each occupied
        self._q_star: List[int] = [
            (self.n_occ_spatial + min(p, max(0, self.n_vir_spatial - 1))) if self.n_vir_spatial > 0 else p
            for p in self.occ_orbs
        ]

        # K-cycle target list per occupied orbital
        self._q_targets: List[List[int]] = []
        for p_idx, _ in enumerate(self.occ_orbs):
            targets: List[int] = []
            if self.n_vir_spatial > 0:
                # choose k distinct targets around q_star by cyclic shifts
                for k in range(self.k_cycle):
                    q = self.n_occ_spatial + ((p_idx + k) % max(1, self.n_vir_spatial))
                    targets.append(q)
            self._q_targets.append(targets)

        # Sparse mixer edges E_p with normalized weights per occupied orbital
        self._E_p: List[List[int]] = []
        self._W_p: List[List[float]] = []
        for p_local, p in enumerate(self.occ_orbs):
            edges: List[int] = []
            weights: List[float] = []
            if self.n_vir_spatial > 0 and self.s_max > 0:
                q_candidates = list(self.vir_orbs)
                # raw weights: exponential decay with distance from q_star
                w_raw = [self._mixer_weight_raw(p, q) for q in q_candidates]
                # sort by weight descending
                order = list(range(len(q_candidates)))
                order.sort(key=lambda i: w_raw[i], reverse=True)
                total = sum(w_raw) + 1e-12
                cum = 0.0
                selected = 0
                for oi in order:
                    q = q_candidates[oi]
                    w = w_raw[oi]
                    edges.append(q)
                    weights.append(w)
                    cum += w
                    selected += 1
                    if (cum / total) >= self.tau_cum or selected >= self.s_max:
                        break
                # normalize selected weights
                s = sum(weights) + 1e-12
                weights = [wi / s for wi in weights]
            self._E_p.append(edges)
            self._W_p.append(weights)

        # Parameter count per layer
        phases = self.n_spin_orbitals
        scalars = 2  # gamma_occ, gamma_vir
        theta_count = self.n_occ_spatial
        gamma_mix = 1
        g_count = self.n_occ_spatial if self.use_per_occ_gain else 0
        gamma_pair = 1 if self.enable_pair_block else 0
        gamma_pi = 1 if self.enable_pi_block else 0

        self._params_per_layer: int = (
            phases + scalars + theta_count + gamma_mix + g_count + gamma_pair + gamma_pi
        )
        self.n_params = self.n_layers * self._params_per_layer

    # --- wire helpers ---
    def _a(self, s: int) -> int:
        return 2 * s

    def _b(self, s: int) -> int:
        return 2 * s + 1

    # --- weight helpers ---
    def _mixer_weight_raw(self, p: int, q: int) -> float:
        if self.n_vir_spatial <= 0:
            return 0.0
        q_star = self._q_star[self.occ_orbs.index(p)] if p in self.occ_orbs else (
            self.n_occ_spatial + min(p, max(0, self.n_vir_spatial - 1))
        )
        dist = abs(int(q) - int(q_star))
        return float(self.weight_scale * math.exp(-dist / max(1e-9, self.decay_tau)))

    # --- building blocks ---
    def _spin_adapted_single_excitation(self, phi: float, p: int, q: int) -> None:
        # alpha and beta channels
        qml.SingleExcitation(phi=phi, wires=[self._a(p), self._a(q)])
        qml.SingleExcitation(phi=phi, wires=[self._b(p), self._b(q)])

    def _orbital_rotation_pair(self, phi: float, p: int, q: int) -> None:
        qml.OrbitalRotation(phi=phi, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def _pair_hop(self, phi: float, p: int, q: int) -> None:
        # seniority-zero pair transfer between spatial orbitals p and q
        qml.DoubleExcitation(phi=phi, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the palindromic dual-backbone SAGA-PBG-2M-Pal-v3 ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
        """
        # HF reference state (closed shell)
        if self.init_hf_state:
            hf = pnp.zeros(self.n_spin_orbitals, dtype=int)
            for i in range(self.n_occ_spatial):
                if 2 * i < self.n_spin_orbitals:
                    hf[2 * i] = 1
                if 2 * i + 1 < self.n_spin_orbitals:
                    hf[2 * i + 1] = 1
            qml.BasisState(state=hf, wires=range(self.n_spin_orbitals))

        idx = 0
        for layer in range(self.n_layers):
            # 1) Per-spin-orbital phases
            for r in range(self.n_spin_orbitals):
                phi_r = params[idx]
                idx += 1
                qml.RZ(phi=phi_r, wires=r)

            # 2) U_occ(gamma_occ/2) and U_vir(gamma_vir/2) pre
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1

            if len(self._occ_adj_pairs) > 0 and not qml.math.allclose(gamma_occ, 0.0):
                scale = gamma_occ / (2.0 * len(self._occ_adj_pairs))
                for (p, q) in self._occ_adj_pairs:
                    self._orbital_rotation_pair(phi=scale, p=p, q=q)
            if len(self._vir_adj_pairs) > 0 and not qml.math.allclose(gamma_vir, 0.0):
                scale = gamma_vir / (2.0 * len(self._vir_adj_pairs))
                for (p, q) in self._vir_adj_pairs:
                    self._orbital_rotation_pair(phi=scale, p=p, q=q)

            # 3) Backbone: matched single-excitation p -> q_k(p)
            #    K-cycle selection by layer index
            k_sel = layer % max(1, self.k_cycle)
            theta_mem: List[float] = []
            for p_local, p in enumerate(self.occ_orbs):
                theta_p = params[idx]; idx += 1
                theta_mem.append(theta_p)
                if self.n_vir_spatial > 0:
                    q_targets = self._q_targets[p_local]
                    if len(q_targets) > 0:
                        qk = q_targets[k_sel % len(q_targets)]
                        self._spin_adapted_single_excitation(phi=0.5 * theta_p, p=p, q=qk)

            # 4) Sparse mixer forward
            gamma_mix = params[idx]; idx += 1
            g_vec = [1.0] * len(self.occ_orbs)
            if self.use_per_occ_gain:
                for p_local in range(len(self.occ_orbs)):
                    g_vec[p_local] = params[idx]; idx += 1

            if not qml.math.allclose(gamma_mix, 0.0):
                for p_local, p in enumerate(self.occ_orbs):
                    edges = self._E_p[p_local]
                    wts = self._W_p[p_local]
                    for e_idx, q in enumerate(edges):
                        amp = 0.5 * gamma_mix * g_vec[p_local] * wts[e_idx]
                        if not qml.math.allclose(amp, 0.0):
                            self._spin_adapted_single_excitation(phi=amp, p=p, q=q)

            # 5) Pair-hopping block (seniority-zero) optional
            if self.enable_pair_block:
                gamma_pair = params[idx]; idx += 1
                if len(self._G_pairs) > 0 and not qml.math.allclose(gamma_pair, 0.0):
                    per_pair = gamma_pair / len(self._G_pairs)
                    for (p, q) in self._G_pairs:
                        self._pair_hop(phi=per_pair, p=p, q=q)
            # if disabled, skip parameter consumption

            # 6) Pi-subspace virtual chain (light S^2 corrective)
            if self.enable_pi_block:
                gamma_pi = params[idx]; idx += 1
                if len(self._P_pi_pairs) > 0 and not qml.math.allclose(gamma_pi, 0.0):
                    per_pair = gamma_pi / len(self._P_pi_pairs)
                    for (p, q) in self._P_pi_pairs:
                        self._orbital_rotation_pair(phi=per_pair, p=p, q=q)
            # if disabled, skip parameter consumption

            # 7) Mixer palindromic repeat
            if not qml.math.allclose(gamma_mix, 0.0):
                for p_local, p in enumerate(self.occ_orbs):
                    edges = self._E_p[p_local]
                    wts = self._W_p[p_local]
                    for e_idx, q in enumerate(edges):
                        amp = 0.5 * gamma_mix * g_vec[p_local] * wts[e_idx]
                        if not qml.math.allclose(amp, 0.0):
                            self._spin_adapted_single_excitation(phi=amp, p=p, q=q)

            # 8) Backbone palindromic repeat (same q_k)
            for p_local, p in enumerate(self.occ_orbs):
                if self.n_vir_spatial > 0:
                    q_targets = self._q_targets[p_local]
                    if len(q_targets) > 0:
                        qk = q_targets[k_sel % len(q_targets)]
                        amp = 0.5 * theta_mem[p_local]
                        if not qml.math.allclose(amp, 0.0):
                            self._spin_adapted_single_excitation(phi=amp, p=p, q=qk)

            # 9) U_vir(gamma_vir/2) and U_occ(gamma_occ/2) post
            if len(self._vir_adj_pairs) > 0 and not qml.math.allclose(gamma_vir, 0.0):
                scale = gamma_vir / (2.0 * len(self._vir_adj_pairs))
                for (p, q) in self._vir_adj_pairs:
                    self._orbital_rotation_pair(phi=scale, p=p, q=q)
            if len(self._occ_adj_pairs) > 0 and not qml.math.allclose(gamma_occ, 0.0):
                scale = gamma_occ / (2.0 * len(self._occ_adj_pairs))
                for (p, q) in self._occ_adj_pairs:
                    self._orbital_rotation_pair(phi=scale, p=p, q=q)
