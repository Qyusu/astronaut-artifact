from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class EPDDBTXYMixPfRelDecVIC(BaseVQEAnsatz):
    """EPD-DB-TXYMix-pfRel+DecVIC ansatz: Trainable-Coupler Twisted EPD Dual-Backbone with
    TXY Mixer, Pair-fSim Relaxations, and Decoupled Echoed VIC.

    The circuit prepares an HF reference and then applies L layers of:
        - Two-color intra-space pair-fSim relaxations on occupied and virtual spaces
        - Dual EPD backbones (q1 and q2) with per-occupied singles and a shared trainable coupler
        - Echoed TXY mixer with micro-Jastrow and phase echo (decoupled phases for occ/vir)
        - Echoed VIC within virtual space buckets

    Parameterization per layer is O(N) (N = number of spatial orbitals), preserving particle number.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): problem Hamiltonian (only allowed get_* methods are used)
        n_layers (int, optional): number of layers. Defaults to 2.
        rho_mix (float, optional): mixer edge density K ≈ rho_mix * |occ|. Defaults to 2.0.
        use_vic (bool, optional): enable VIC block. Defaults to True.
        vic_stretched (bool, optional): if True, initialize ζ_vic small >0; else 0. Defaults to False.
        n_vir_irreps (int, optional): number of virtual buckets (proxy for irreps). Defaults to 1.
        add_mixed_vic_bucket (bool, optional): placeholder for mixed pairs; if True, adds an extra
            bucket but default mapping keeps all in main bucket. Defaults to False.
        seed (int, optional): random seed for building default init params. Defaults to 123.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        use_vic: bool = True,
        vic_stretched: bool = False,
        n_vir_irreps: int = 1,
        add_mixed_vic_bucket: bool = False,
        seed: int = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (allowed API only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)

        # Closed-shell assumption fallback
        self.n_occ: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_vir: int = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)
        self.use_vic: bool = bool(use_vic)
        self.vic_stretched: bool = bool(vic_stretched)
        self.n_vir_irreps: int = max(1, int(n_vir_irreps))
        self.add_mixed_vic_bucket: bool = bool(add_mixed_vic_bucket)
        self.seed: int = int(seed)

        # Spatial orbital indexing helpers (assume wire ordering [pα, pβ] per spatial orbital p)
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Spatial orbital sets
        self.occ_list: List[int] = list(range(self.n_occ))
        self.vir_list: List[int] = list(range(self.n_occ, self.n_spatial))

        # Two-color disjoint matchings within occ/vir (on spatial orbitals)
        self.M_occ_c1, self.M_occ_c2 = self._build_two_color_matching(self.occ_list)
        self.M_vir_c1, self.M_vir_c2 = self._build_two_color_matching(self.vir_list)

        # Dual backbones q1(p), q2(p)
        self.q1_map: List[int] = [self._vir_for_p(p, shift=0) for p in self.occ_list]
        self.q2_map: List[int] = [self._vir_for_p(p, shift=1) for p in self.occ_list]

        # Mixer edge set E_ov (size K ≈ rho_mix*|occ|)
        self.mixer_edges: List[Tuple[int, int]] = self._build_mixer_edges()

        # Endpoints for echoed phases
        self.occ_end: List[int] = sorted({p for (p, _) in self.mixer_edges} | set(self.occ_list))
        self.vir_end: List[int] = sorted({q for (_, q) in self.mixer_edges} | set(self.q1_map) | set(self.q2_map))

        # VIC buckets over virtual space (proxy irreps). Map vir spatial -> bucket id
        self.vir_bucket_of: Dict[int, int] = {
            v: (v - self.n_occ) % self.n_vir_irreps if self.n_vir > 0 else 0 for v in self.vir_list
        }
        self.vic_buckets: List[int] = sorted(set(self.vir_bucket_of.values())) if self.use_vic else []

        # Parameter indexing per layer
        self.layer_slices: List[Dict[str, object]] = []
        pos = 0
        K = len(self.mixer_edges)
        B = len(self.vic_buckets)
        for _ in range(self.n_layers):
            sl: Dict[str, object] = {}
            # Intra-space relax: 8 scalars
            sl["gam_occ1"] = pos; pos += 1
            sl["lam_occ1"] = pos; pos += 1
            sl["gam_occ2"] = pos; pos += 1
            sl["lam_occ2"] = pos; pos += 1
            sl["gam_vir1"] = pos; pos += 1
            sl["lam_vir1"] = pos; pos += 1
            sl["gam_vir2"] = pos; pos += 1
            sl["lam_vir2"] = pos; pos += 1
            # Backbones per occupied: chi_p, theta_p
            sl["chi_p_start"] = pos; sl["chi_p_len"] = self.n_occ; pos += self.n_occ
            sl["theta_p_start"] = pos; sl["theta_p_len"] = self.n_occ; pos += self.n_occ
            # Coupler and twists
            sl["kappa_c"] = pos; pos += 1
            sl["phi_even"] = pos; pos += 1
            sl["phi_odd"] = pos; pos += 1
            # Mixer: edge alphas, zeta, phi_mix
            sl["alpha_start"] = pos; sl["alpha_len"] = K; pos += K
            sl["zeta_mix"] = pos; pos += 1
            sl["phi_mix"] = pos; pos += 1
            # Phase echo
            sl["delta_occ"] = pos; pos += 1
            sl["delta_vir"] = pos; pos += 1
            # VIC
            sl["psi_start"] = pos; sl["psi_len"] = B; pos += B
            sl["zeta_vic"] = pos; pos += 1

            self.layer_slices.append(sl)

        self.n_params = pos  # total number of trainable parameters

        # Build a recommended initialization vector (not used inside circuit)
        self._default_params = self._build_initial_params()

    def _build_two_color_matching(self, spatial_list: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Color 1: (0,1), (2,3), ...; Color 2: (1,2), (3,4), ...
        c1: List[Tuple[int, int]] = []
        c2: List[Tuple[int, int]] = []
        if len(spatial_list) < 2:
            return c1, c2
        for k in range(0, len(spatial_list) - 1, 2):
            c1.append((spatial_list[k], spatial_list[k + 1]))
        for k in range(1, len(spatial_list) - 1, 2):
            c2.append((spatial_list[k], spatial_list[k + 1]))
        return c1, c2

    def _vir_for_p(self, p: int, shift: int) -> int:
        if self.n_vir == 0:
            return max(self.n_occ, 0)
        idx = (p + shift) % self.n_vir
        return self.vir_list[idx]

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_occ == 0 or self.n_vir == 0:
            return edges
        K_target = max(0, int(round(self.rho_mix * self.n_occ)))
        # Fill by increasing shift d over a ring mapping
        used = set()
        d = 0
        while len(edges) < K_target and d < max(1, self.n_vir):
            for p in self.occ_list:
                q = self._vir_for_p(p, shift=d)
                if (p, q) not in used:
                    used.add((p, q))
                    edges.append((p, q))
                    if len(edges) >= K_target:
                        break
            d += 1
        return edges

    def _apply_TXY_pair(self, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray, p: int, q: int) -> None:
        # Applies exp(-i theta/2 [cos(phi) XX + sin(phi) YY]) on alpha and beta
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        # alpha spin
        qml.IsingXX(phi=theta * c, wires=[self.alpha(p), self.alpha(q)])
        qml.IsingYY(phi=theta * s, wires=[self.alpha(p), self.alpha(q)])
        # beta spin
        qml.IsingXX(phi=theta * c, wires=[self.beta(p), self.beta(q)])
        qml.IsingYY(phi=theta * s, wires=[self.beta(p), self.beta(q)])

    def _apply_XY_pair(self, theta: qml.numpy.ndarray, p: int, q: int) -> None:
        # Applies exp(-i theta/2 (XX + YY)) on alpha and beta
        qml.IsingXX(phi=theta, wires=[self.alpha(p), self.alpha(q)])
        qml.IsingYY(phi=theta, wires=[self.alpha(p), self.alpha(q)])
        qml.IsingXX(phi=theta, wires=[self.beta(p), self.beta(q)])
        qml.IsingYY(phi=theta, wires=[self.beta(p), self.beta(q)])

    def _apply_RZZ_singlet(self, phi: qml.numpy.ndarray, p: int) -> None:
        # RZZ on (pα, pβ)
        qml.IsingZZ(phi=phi, wires=[self.alpha(p), self.beta(p)])

    def _apply_pair_fsim_block(self, gamma: qml.numpy.ndarray, lam: qml.numpy.ndarray, pair: Tuple[int, int]) -> None:
        i, j = pair
        # alpha
        qml.IsingXX(phi=gamma, wires=[self.alpha(i), self.alpha(j)])
        qml.IsingYY(phi=gamma, wires=[self.alpha(i), self.alpha(j)])
        qml.IsingZZ(phi=lam, wires=[self.alpha(i), self.alpha(j)])
        # beta
        qml.IsingXX(phi=gamma, wires=[self.beta(i), self.beta(j)])
        qml.IsingYY(phi=gamma, wires=[self.beta(i), self.beta(j)])
        qml.IsingZZ(phi=lam, wires=[self.beta(i), self.beta(j)])

    def _build_initial_params(self) -> qml.numpy.ndarray:
        # Recommended initialization within [0, 0.1]-like ranges
        # Use module-level RNG to avoid RandomState (not present in qml.numpy)
        qml.numpy.random.seed(self.seed)
        rs = qml.numpy.random
        L = self.n_layers
        K = len(self.mixer_edges)
        B = len(self.vic_buckets)
        total = self.layer_slices[-1]["zeta_vic"] + 1 if self.layer_slices else 0
        init = qml.numpy.zeros((total,), dtype=float)
        pos = 0
        for _ in range(L):
            # Relaxations
            g_occ1 = rs.uniform(0.0, 0.1)
            l_occ1 = rs.uniform(0.0, 0.08)
            g_occ2 = rs.uniform(0.0, 0.1)
            l_occ2 = rs.uniform(0.0, 0.08)
            g_vir1 = rs.uniform(0.0, 0.1)
            l_vir1 = rs.uniform(0.0, 0.08)
            g_vir2 = rs.uniform(0.0, 0.1)
            l_vir2 = rs.uniform(0.0, 0.08)
            vals = [g_occ1, l_occ1, g_occ2, l_occ2, g_vir1, l_vir1, g_vir2, l_vir2]
            init[pos : pos + 8] = qml.numpy.array(vals)
            pos += 8
            # chi_p, theta_p
            if self.n_occ > 0:
                init[pos : pos + self.n_occ] = rs.uniform(0.0, 0.1, size=(self.n_occ,))
            pos += self.n_occ
            if self.n_occ > 0:
                init[pos : pos + self.n_occ] = rs.uniform(0.0, 0.1, size=(self.n_occ,))
            pos += self.n_occ
            # kappa_c, phi_even, phi_odd
            init[pos] = rs.uniform(0.0, 0.1); pos += 1
            init[pos] = qml.numpy.pi / 4.0 + rs.uniform(0.0, 0.1); pos += 1
            init[pos] = qml.numpy.pi / 4.0 + rs.uniform(0.0, 0.1); pos += 1
            # mixer alphas using heuristic MP2-like weights ~ 1/(1+|Δ|)
            if K > 0:
                alphas = []
                for (p, q) in self.mixer_edges:
                    d = abs((q - self.n_occ) - p)
                    w = 1.0 / (1.0 + float(d))
                    alphas.append(min(0.1, 0.06 * w))
                init[pos : pos + K] = qml.numpy.array(alphas)
            pos += K
            # zeta_mix, phi_mix
            init[pos] = rs.uniform(0.0, 0.08); pos += 1
            init[pos] = rs.uniform(0.0, 0.1); pos += 1
            # phase echo deltas
            init[pos] = rs.uniform(0.0, 0.08); pos += 1
            init[pos] = rs.uniform(0.0, 0.08); pos += 1
            # VIC psi_r, zeta_vic
            if B > 0:
                init[pos : pos + B] = rs.uniform(0.0, 0.06, size=(B,))
            pos += B
            init[pos] = (rs.uniform(0.0, 0.03) if self.vic_stretched else 0.0); pos += 1
        return init

    def get_recommended_initial_params(self) -> qml.numpy.ndarray:
        """Return a recommended initial parameter vector matching n_params."""
        return self._default_params.copy()

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPD-DB-TXYMix-pfRel+DecVIC ansatz.

        Args:
            params (qml.numpy.ndarray): flat vector of shape (n_params,).
                Note: Do not reassign or modify 'params' itself.
        """
        # Prepare restricted HF reference by occupying lowest spin orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.X(wires=w)

        # Nothing to do if no spatial orbitals
        if self.n_spatial <= 0:
            return

        # Helper lambdas to access slices
        def _slice_vals(sl: Dict[str, object], key: str) -> qml.numpy.ndarray:
            start = sl[f"{key}_start"]  # type: ignore[index]
            ln = sl[f"{key}_len"]  # type: ignore[index]
            return params[start : start + ln]

        pos_layer = 0
        for ell in range(self.n_layers):
            sl = self.layer_slices[ell]

            # Intra-space pair-fSim relaxations (two-color)
            g_occ1 = params[sl["gam_occ1"]]  # type: ignore[index]
            l_occ1 = params[sl["lam_occ1"]]  # type: ignore[index]
            g_occ2 = params[sl["gam_occ2"]]  # type: ignore[index]
            l_occ2 = params[sl["lam_occ2"]]  # type: ignore[index]
            g_vir1 = params[sl["gam_vir1"]]  # type: ignore[index]
            l_vir1 = params[sl["lam_vir1"]]  # type: ignore[index]
            g_vir2 = params[sl["gam_vir2"]]  # type: ignore[index]
            l_vir2 = params[sl["lam_vir2"]]  # type: ignore[index]

            for pair in self.M_occ_c1:
                self._apply_pair_fsim_block(gamma=g_occ1, lam=l_occ1, pair=pair)
            for pair in self.M_occ_c2:
                self._apply_pair_fsim_block(gamma=g_occ2, lam=l_occ2, pair=pair)
            for pair in self.M_vir_c1:
                self._apply_pair_fsim_block(gamma=g_vir1, lam=l_vir1, pair=pair)
            for pair in self.M_vir_c2:
                self._apply_pair_fsim_block(gamma=g_vir2, lam=l_vir2, pair=pair)

            # Backbone M^(1): EPD then per-p singles
            chi_p = _slice_vals(sl, "chi_p")
            th_p = _slice_vals(sl, "theta_p")
            kappa_c = params[sl["kappa_c"]]  # type: ignore[index]
            phi_even = params[sl["phi_even"]]  # type: ignore[index]
            phi_odd = params[sl["phi_odd"]]  # type: ignore[index]
            theta_c = qml.numpy.pi / 4.0 + kappa_c

            for idx_p, p in enumerate(self.occ_list):
                q = self.q1_map[idx_p]
                chi = chi_p[idx_p] if idx_p < len(chi_p) else 0.0
                phi_b = phi_even if (p % 2 == 0) else phi_odd
                # EPD twist
                self._apply_RZZ_singlet(phi=chi, p=p)
                self._apply_RZZ_singlet(phi=chi, p=q)
                self._apply_TXY_pair(theta=theta_c, phi=phi_b, p=p, q=q)
                self._apply_RZZ_singlet(phi=-chi, p=p)
                self._apply_RZZ_singlet(phi=-chi, p=q)
                # Per-occupied singles
                theta_p = th_p[idx_p] if idx_p < len(th_p) else 0.0
                self._apply_TXY_pair(theta=theta_p, phi=phi_b, p=p, q=q)

            # Echoed mixer with micro-Jastrow and phase echo
            alpha_e = _slice_vals(sl, "alpha")
            zeta_mix = params[sl["zeta_mix"]]  # type: ignore[index]
            phi_mix = params[sl["phi_mix"]]  # type: ignore[index]
            delta_occ = params[sl["delta_occ"]]  # type: ignore[index]
            delta_vir = params[sl["delta_vir"]]  # type: ignore[index]

            # Pre-phase
            for k in self.occ_end:
                qml.RZ(phi=delta_occ / 2.0, wires=self.alpha(k))
                qml.RZ(phi=delta_occ / 2.0, wires=self.beta(k))
            for k in self.vir_end:
                qml.RZ(phi=delta_vir / 2.0, wires=self.alpha(k))
                qml.RZ(phi=delta_vir / 2.0, wires=self.beta(k))
            # Pre-Jastrow
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=zeta_mix, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=zeta_mix, wires=[self.beta(p), self.beta(q)])
            # Mixer TXY for each edge
            for e_idx, (p, q) in enumerate(self.mixer_edges):
                a = alpha_e[e_idx] if e_idx < len(alpha_e) else 0.0
                # U_TXY with (a, phi_mix)
                c = qml.numpy.cos(phi_mix)
                s = qml.numpy.sin(phi_mix)
                qml.IsingXX(phi=a * c, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingYY(phi=a * s, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingXX(phi=a * c, wires=[self.beta(p), self.beta(q)])
                qml.IsingYY(phi=a * s, wires=[self.beta(p), self.beta(q)])
            # Post-Jastrow
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta_mix, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=-zeta_mix, wires=[self.beta(p), self.beta(q)])
            # Post-phase
            for k in self.vir_end:
                qml.RZ(phi=-delta_vir / 2.0, wires=self.alpha(k))
                qml.RZ(phi=-delta_vir / 2.0, wires=self.beta(k))
            for k in self.occ_end:
                qml.RZ(phi=-delta_occ / 2.0, wires=self.alpha(k))
                qml.RZ(phi=-delta_occ / 2.0, wires=self.beta(k))

            # Echoed VIC (decoupled zeta_vic)
            if self.use_vic and self.n_vir > 0:
                psi_r = _slice_vals(sl, "psi")
                zeta_vic = params[sl["zeta_vic"]]  # type: ignore[index]
                for idx_p, p in enumerate(self.occ_list):
                    q1 = self.q1_map[idx_p]
                    q2 = self.q2_map[idx_p]
                    if self.n_vir > 1:
                        r = self.vir_bucket_of.get(q1, 0)
                    else:
                        r = 0
                    psi = psi_r[r] if r < len(psi_r) else 0.0
                    # alpha
                    qml.IsingZZ(phi=zeta_vic, wires=[self.alpha(q1), self.alpha(q2)])
                    qml.IsingXX(phi=psi, wires=[self.alpha(q1), self.alpha(q2)])
                    qml.IsingYY(phi=psi, wires=[self.alpha(q1), self.alpha(q2)])
                    qml.IsingZZ(phi=-zeta_vic, wires=[self.alpha(q1), self.alpha(q2)])
                    # beta
                    qml.IsingZZ(phi=zeta_vic, wires=[self.beta(q1), self.beta(q2)])
                    qml.IsingXX(phi=psi, wires=[self.beta(q1), self.beta(q2)])
                    qml.IsingYY(phi=psi, wires=[self.beta(q1), self.beta(q2)])
                    qml.IsingZZ(phi=-zeta_vic, wires=[self.beta(q1), self.beta(q2)])

            # Backbone M^(2)
            for idx_p, p in enumerate(self.occ_list):
                q = self.q2_map[idx_p]
                chi = chi_p[idx_p] if idx_p < len(chi_p) else 0.0
                phi_b = phi_even if (p % 2 == 0) else phi_odd
                # EPD twist
                self._apply_RZZ_singlet(phi=chi, p=p)
                self._apply_RZZ_singlet(phi=chi, p=q)
                self._apply_TXY_pair(theta=theta_c, phi=phi_b, p=p, q=q)
                self._apply_RZZ_singlet(phi=-chi, p=p)
                self._apply_RZZ_singlet(phi=-chi, p=q)
                # Per-occupied singles
                theta_p = th_p[idx_p] if idx_p < len(th_p) else 0.0
                self._apply_TXY_pair(theta=theta_p, phi=phi_b, p=p, q=q)

        # end of circuit
