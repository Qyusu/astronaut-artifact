from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

from pennylane import numpy as qnp
from typing import Dict, List, Optional, Tuple


class S2SigmaPiBlockUGTiedABrhoBoosterHardened(BaseVQEAnsatz):
    """S2-σπ-BlockUG + Tied ABρ with Booster (Hardened)

    CAS-centric, spin-adapted ansatz with:
      - HF reference + geminal seed (spin-paired single excitations + intra-orbital ZZ)
      - Non-echoed block-UG inside σ and π subspaces and a thin σ–π inter-mesh
      - Echoed ABρ layers (ℓ>=2): tied base angles per (group, distance bin), per-layer scalars, and small offsets (clipped)
      - Spin-summed Jastrow per distance bin with per-layer scalars and small offsets (clipped)
      - Light long-range booster on bins d>=2
      - Optional sparse σ–π bridges (two subsets)

    Defaults are conservative and robust across sizes; independent of the number of qubits.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 4,
        distance_bins: Optional[List[Tuple[int, Optional[int]]]] = None,
        sigma_pi_mode: str = "auto",
        custom_sigma_set: Optional[List[int]] = None,
        K_ref: Optional[int] = None,
        inter_ratio: float = 0.03,
        bridge_ratio: float = 0.01,
        enable_bridges: bool = True,
        rho_main: int = +1,
        rho_boost: int = +1,
        delta_max_theta: float = 0.10,
        delta_max_lambda: float = 0.10,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_occ_spatial: int = min(self.n_spatial, max(0, self.n_elec // 2))

        # Layers
        self.L: int = max(1, int(L))

        # Distance bins over |P-Q|
        if distance_bins is None:
            self.distance_bins: List[Tuple[int, Optional[int]]] = [(1, 1), (2, 3), (4, None)]
        else:
            self.distance_bins = distance_bins
        self.n_bins: int = len(self.distance_bins)

        # σ/π sets
        self.sigma_pi_mode: str = sigma_pi_mode if sigma_pi_mode in ("auto", "manual") else "auto"
        if self.sigma_pi_mode == "manual" and custom_sigma_set is not None:
            sigma_set = {int(i) for i in custom_sigma_set if 0 <= int(i) < self.n_spatial}
        else:
            sigma_set = {i for i in range(self.n_spatial) if (i % 2) == 0}
        self.sigma_set = sigma_set
        self.pi_set = set(range(self.n_spatial)) - self.sigma_set

        # Seeds: choose HOMO->LUMO-like if available
        if K_ref is None:
            self.K_ref: int = 1 if (self.n_occ_spatial >= 1 and self.n_occ_spatial < self.n_spatial) else 0
        else:
            self.K_ref = max(0, int(K_ref))
        self.seed_pairs: List[Tuple[int, int]] = []
        if self.K_ref > 0 and self.n_occ_spatial >= 1 and self.n_occ_spatial < self.n_spatial:
            self.seed_pairs.append((self.n_occ_spatial - 1, self.n_occ_spatial))
        self.K_ref = len(self.seed_pairs)

        # Edge catalog
        self.edges_all: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        self.n_edges: int = len(self.edges_all)
        self.edge_index: Dict[Tuple[int, int], int] = {e: i for i, e in enumerate(self.edges_all)}

        # Bins by distance
        self.edges_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_bins)]
        for (p, q) in self.edges_all:
            b_idx = self._bin_index(abs(p - q))
            if b_idx is not None:
                self.edges_by_bin[b_idx].append((p, q))

        # Grouping {ss, pp, sp}
        self.groups = ["ss", "pp", "sp"]
        self.edges_by_group_bin: Dict[str, List[List[Tuple[int, int]]]] = {g: [[] for _ in range(self.n_bins)] for g in self.groups}
        for b in range(self.n_bins):
            for (p, q) in self.edges_by_bin[b]:
                if (p in self.sigma_set) and (q in self.sigma_set):
                    g = "ss"
                elif (p in self.pi_set) and (q in self.pi_set):
                    g = "pp"
                else:
                    g = "sp"
                self.edges_by_group_bin[g][b].append((p, q))

        # Thin σ–π inter-mesh for the first layer
        cross_edges = [(p, q) for (p, q) in self.edges_all if (p in self.sigma_set) ^ (q in self.sigma_set)]
        cross_edges = sorted(cross_edges, key=lambda e: abs(e[0] - e[1]))
        k_inter = max(0, int(qnp.ceil(inter_ratio * len(cross_edges)))) if len(cross_edges) > 0 else 0
        self.inter_edges: List[Tuple[int, int]] = cross_edges[:k_inter]

        # Bridges: two disjoint small subsets of cross edges, disjoint from inter_edges
        remaining_cross = [e for e in cross_edges if e not in self.inter_edges]
        k_bridge = max(0, int(qnp.ceil(bridge_ratio * len(remaining_cross)))) if len(remaining_cross) > 0 else 0
        self.bridge_edges_b: List[List[Tuple[int, int]]] = [remaining_cross[:k_bridge], remaining_cross[k_bridge : 2 * k_bridge]]
        self.enable_bridges = bool(enable_bridges)

        # Echo signs
        self.rho_main = int(qnp.sign(rho_main)) if rho_main != 0 else 1
        self.rho_boost = int(qnp.sign(rho_boost)) if rho_boost != 0 else 1

        # Offset caps
        self.delta_max_theta = float(delta_max_theta)
        self.delta_max_lambda = float(delta_max_lambda)

        # Parameter layout
        B = self.n_bins
        # 1) Seeds: 2 per seed (theta, phi)
        n_seed = 2 * self.K_ref
        # 2) First-layer UG: theta_sigma, theta_pi, theta_inter
        n_ug = 3
        # 3) Per-layer scalars (length L each)
        n_s_theta = self.L
        n_s_lambda = self.L
        # 4) Base tied angles per (g,d)
        n_theta_base = 3 * B
        # 5) Offsets Δθ per layer (for layers 2..L)
        n_delta_theta = max(0, self.L - 1) * 3 * B
        # 6) Base Jastrow per bin + offsets per layer
        n_lambda_mag = B
        n_delta_lambda = max(0, self.L - 1) * B
        # 7) Booster (bins index>=1): kappa and lambda_boost
        n_kappa = max(0, B - 1)
        n_lambda_boost = max(0, B - 1)
        # 8) Bridges: theta and lambda for two subsets
        n_theta_bridge = 2
        n_lambda_bridge = 2

        # Slices
        idx = 0
        self.slice_seed = (idx, idx + n_seed); idx += n_seed
        self.slice_ug = (idx, idx + n_ug); idx += n_ug
        self.slice_s_theta = (idx, idx + n_s_theta); idx += n_s_theta
        self.slice_s_lambda = (idx, idx + n_s_lambda); idx += n_s_lambda
        self.slice_theta_base = (idx, idx + n_theta_base); idx += n_theta_base
        self.slice_delta_theta = (idx, idx + n_delta_theta); idx += n_delta_theta
        self.slice_lambda_mag = (idx, idx + n_lambda_mag); idx += n_lambda_mag
        self.slice_delta_lambda = (idx, idx + n_delta_lambda); idx += n_delta_lambda
        self.slice_kappa = (idx, idx + n_kappa); idx += n_kappa
        self.slice_lambda_boost = (idx, idx + n_lambda_boost); idx += n_lambda_boost
        self.slice_theta_bridge = (idx, idx + n_theta_bridge); idx += n_theta_bridge
        self.slice_lambda_bridge = (idx, idx + n_lambda_bridge); idx += n_lambda_bridge

        self.n_params: int = idx

    # helpers
    def _bin_index(self, dist: int) -> Optional[int]:
        for i, (low, high) in enumerate(self.distance_bins):
            if (high is None and dist >= low) or (high is not None and low <= dist <= high):
                return i
        return None

    @staticmethod
    def _hf_bitstring(n_qubits: int, n_elec: int) -> qnp.ndarray:
        k = int(qnp.clip(n_elec, 0, n_qubits))
        return qnp.array([1 if i < k else 0 for i in range(n_qubits)], dtype=int)

    def _qubit_up(self, p: int) -> int:
        return 2 * p

    def _qubit_dn(self, p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _apply_heisenberg_block(phi: float, wires_pair: Tuple[int, int]) -> None:
        qml.IsingXX(phi=phi, wires=wires_pair)
        qml.IsingYY(phi=phi, wires=wires_pair)
        qml.IsingZZ(phi=phi, wires=wires_pair)

    def _apply_HPQ(self, theta: float, p: int, q: int) -> None:
        # exp(-i (theta/4) * (XX+YY+ZZ)_up) * same for down; Ising gates use exp(-i phi/2 * P⊗P)
        phi = 0.5 * theta
        self._apply_heisenberg_block(phi=phi, wires_pair=(self._qubit_up(p), self._qubit_up(q)))
        self._apply_heisenberg_block(phi=phi, wires_pair=(self._qubit_dn(p), self._qubit_dn(q)))

    def _apply_echo_HPQ(self, theta: float, rho: int, p: int, q: int) -> None:
        phi = -0.5 * rho * theta
        self._apply_heisenberg_block(phi=phi, wires_pair=(self._qubit_up(p), self._qubit_up(q)))
        self._apply_heisenberg_block(phi=phi, wires_pair=(self._qubit_dn(p), self._qubit_dn(q)))

    def _apply_density_pair(self, lam: float, p: int, q: int) -> None:
        if p == q:
            return
        qml.IsingZZ(phi=lam, wires=(self._qubit_up(p), self._qubit_up(q)))
        qml.IsingZZ(phi=lam, wires=(self._qubit_dn(p), self._qubit_dn(q)))

    @staticmethod
    def _alt_sign(layer: int) -> int:
        return 1 if (layer % 2 == 1) else -1

    @staticmethod
    def _norm_scale(n_terms: int) -> float:
        return 1.0 / qnp.sqrt(max(1, n_terms))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the hardened S2-σπ-BlockUG + Tied ABρ with Booster ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # HF reference
        qml.BasisState(state=self._hf_bitstring(self.n_qubits, self.n_elec), wires=range(self.n_qubits))

        # Unpack slices (do not modify params)
        s0, s1 = self.slice_seed
        ug0, ug1 = self.slice_ug
        st0, st1 = self.slice_s_theta
        sl0, sl1 = self.slice_s_lambda
        tb0, tb1 = self.slice_theta_base
        dt0, dt1 = self.slice_delta_theta
        lm0, lm1 = self.slice_lambda_mag
        dl0, dl1 = self.slice_delta_lambda
        k0, k1 = self.slice_kappa
        lb0, lb1 = self.slice_lambda_boost
        thb0, thb1 = self.slice_theta_bridge
        lbb0, lbb1 = self.slice_lambda_bridge

        seed_params = params[s0:s1]
        theta_ug_sigma, theta_ug_pi, theta_ug_inter = (
            (params[ug0:ug1][i] if (ug1 - ug0) > i else 0.0) for i in range(3)
        )
        s_theta_layers = params[st0:st1] if (st1 - st0) > 0 else qnp.zeros((self.L,))
        s_lambda_layers = params[sl0:sl1] if (sl1 - sl0) > 0 else qnp.zeros((self.L,))
        theta_base = params[tb0:tb1] if (tb1 - tb0) > 0 else qnp.zeros((3 * self.n_bins,))
        delta_theta = params[dt0:dt1] if (dt1 - dt0) > 0 else qnp.zeros(((self.L - 1) * 3 * self.n_bins,))
        lambda_mag = params[lm0:lm1] if (lm1 - lm0) > 0 else qnp.zeros((self.n_bins,))
        delta_lambda = params[dl0:dl1] if (dl1 - dl0) > 0 else qnp.zeros(((self.L - 1) * self.n_bins,))
        kappa = params[k0:k1] if (k1 - k0) > 0 else qnp.zeros((max(0, self.n_bins - 1),))
        lambda_boost = params[lb0:lb1] if (lb1 - lb0) > 0 else qnp.zeros((max(0, self.n_bins - 1),))
        theta_bridge = params[thb0:thb1] if (thb1 - thb0) > 0 else qnp.zeros((2,))
        lambda_bridge = params[lbb0:lbb1] if (lbb1 - lbb0) > 0 else qnp.zeros((2,))

        # Views
        B = self.n_bins
        theta_base_mat = qnp.reshape(theta_base, (3, B)) if theta_base.size > 0 else qnp.zeros((3, B))
        delta_theta_tens = (
            qnp.reshape(delta_theta, (max(0, self.L - 1), 3, B)) if delta_theta.size > 0 else qnp.zeros((max(0, self.L - 1), 3, B))
        )
        delta_lambda_mat = (
            qnp.reshape(delta_lambda, (max(0, self.L - 1), B)) if delta_lambda.size > 0 else qnp.zeros((max(0, self.L - 1), B))
        )

        # 1) Geminal seed(s)
        for k in range(self.K_ref):
            th = seed_params[2 * k] if seed_params.size >= 2 * (k + 1) else 0.0
            ph = seed_params[2 * k + 1] if seed_params.size >= 2 * (k + 1) else 0.0
            i, a = self.seed_pairs[k]
            # ↑ spin single-excitation along JW chain interval
            iu, au = self._qubit_up(i), self._qubit_up(a)
            if iu != au:
                wires_up = list(range(min(iu, au), max(iu, au) + 1))
                qml.FermionicSingleExcitation(weight=th, wires=wires_up)
            # ↓ spin
            idn, adn = self._qubit_dn(i), self._qubit_dn(a)
            if idn != adn:
                wires_dn = list(range(min(idn, adn), max(idn, adn) + 1))
                qml.FermionicSingleExcitation(weight=th, wires=wires_dn)
            # Intra-orbital ZZ priming
            qml.IsingZZ(phi=ph, wires=(self._qubit_up(i), self._qubit_dn(i)))
            qml.IsingZZ(phi=ph, wires=(self._qubit_up(a), self._qubit_dn(a)))

        # 2) Non-echoed first layer: block UG inside σ and π
        # σ block
        sig_list = sorted(list(self.sigma_set))
        sig_pairs = [(sig_list[t], sig_list[t + 1]) for t in range(len(sig_list) - 1)] if len(sig_list) >= 2 else []
        scale_sig = self._norm_scale(len(sig_pairs))
        for (p, q) in sig_pairs:
            qml.OrbitalRotation(phi=theta_ug_sigma * scale_sig, wires=[self._qubit_up(p), self._qubit_dn(p), self._qubit_up(q), self._qubit_dn(q)])
        # π block
        pi_list = sorted(list(self.pi_set))
        pi_pairs = [(pi_list[t], pi_list[t + 1]) for t in range(len(pi_list) - 1)] if len(pi_list) >= 2 else []
        scale_pi = self._norm_scale(len(pi_pairs))
        for (p, q) in pi_pairs:
            qml.OrbitalRotation(phi=theta_ug_pi * scale_pi, wires=[self._qubit_up(p), self._qubit_dn(p), self._qubit_up(q), self._qubit_dn(q)])
        # Thin inter σ–π mesh via Heisenberg blocks
        scale_int = self._norm_scale(len(self.inter_edges))
        if scale_int != 0.0 and theta_ug_inter != 0.0:
            for (p, q) in self.inter_edges:
                self._apply_HPQ(theta=theta_ug_inter * scale_int, p=p, q=q)

        # 3) Echoed ABρ layers (ℓ = 2..L)
        for ell in range(2, self.L + 1):
            lidx = ell - 1  # 0-based index
            s_th = s_theta_layers[lidx] if s_theta_layers.size > lidx else 0.0
            s_lm = s_lambda_layers[lidx] if s_lambda_layers.size > lidx else 0.0
            sgn = self._alt_sign(ell)

            # Exchange blocks per (group, bin)
            for g_idx, g in enumerate(self.groups):
                for b in range(B):
                    base_val = theta_base_mat[g_idx, b] if theta_base_mat.size > 0 else 0.0
                    dtheta = delta_theta_tens[lidx - 1, g_idx, b] if (ell >= 2 and delta_theta_tens.size > 0) else 0.0
                    dtheta = qnp.clip(dtheta, -self.delta_max_theta, self.delta_max_theta)
                    eff_theta = s_th * base_val + dtheta
                    if eff_theta == 0.0:
                        continue
                    for (p, q) in self.edges_by_group_bin[g][b]:
                        self._apply_HPQ(theta=eff_theta, p=p, q=q)

            # Jastrow per distance bin
            for b in range(B):
                base_l = lambda_mag[b] if lambda_mag.size > b else 0.0
                dl = delta_lambda_mat[lidx - 1, b] if (ell >= 2 and delta_lambda_mat.size > 0) else 0.0
                dl = qnp.clip(dl, -self.delta_max_lambda, self.delta_max_lambda)
                lam_eff = sgn * s_lm * base_l + dl
                if lam_eff == 0.0:
                    continue
                for (p, q) in self.edges_by_bin[b]:
                    self._apply_density_pair(lam=lam_eff, p=p, q=q)

            # Echo pass
            for g_idx, g in enumerate(self.groups):
                for b in range(B):
                    base_val = theta_base_mat[g_idx, b] if theta_base_mat.size > 0 else 0.0
                    dtheta = delta_theta_tens[lidx - 1, g_idx, b] if (ell >= 2 and delta_theta_tens.size > 0) else 0.0
                    dtheta = qnp.clip(dtheta, -self.delta_max_theta, self.delta_max_theta)
                    eff_theta = s_th * base_val + dtheta
                    if eff_theta == 0.0:
                        continue
                    for (p, q) in self.edges_by_group_bin[g][b]:
                        self._apply_echo_HPQ(theta=eff_theta, rho=self.rho_main, p=p, q=q)

            # Sparse σ–π bridges
            if self.enable_bridges:
                s_bt = 1.0 / qnp.sqrt(ell)
                s_bl = 0.5 / qnp.sqrt(ell)
                for bsub in range(2):
                    thb = theta_bridge[bsub] if theta_bridge.size > bsub else 0.0
                    lbb = lambda_bridge[bsub] if lambda_bridge.size > bsub else 0.0
                    if thb != 0.0:
                        for (p, q) in self.bridge_edges_b[bsub]:
                            self._apply_HPQ(theta=s_bt * thb, p=p, q=q)
                    if lbb != 0.0:
                        for (p, q) in self.bridge_edges_b[bsub]:
                            self._apply_density_pair(lam=s_bl * lbb, p=p, q=q)

        # 4) Long-range booster for bins index>=1
        for rel in range(max(0, B - 1)):
            b = rel + 1
            kap = kappa[rel] if kappa.size > rel else 0.0
            lam_b = lambda_boost[rel] if lambda_boost.size > rel else 0.0
            if kap != 0.0:
                for (p, q) in self.edges_by_bin[b]:
                    self._apply_HPQ(theta=kap, p=p, q=q)
            if lam_b != 0.0:
                for (p, q) in self.edges_by_bin[b]:
                    self._apply_density_pair(lam=lam_b, p=p, q=q)
            if kap != 0.0:
                for (p, q) in self.edges_by_bin[b]:
                    self._apply_echo_HPQ(theta=kap, rho=self.rho_boost, p=p, q=q)

        return None
