from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import warnings

# Suppress NumPy 2.0 FutureWarnings about __array_wrap__ signature
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar.*",
    category=FutureWarning,
)


class EPDDBTXYMixPfRelDecVICSV(BaseVQEAnsatz):
    """EPD-DB-TXYMix-pfRel+DecVIC-SV: Same-Core with Selective VIC and TXY Mixer.

    Layer structure (per layer):
        - Two-color pair-fSim relaxations on occupied and virtual spaces
        - Backbone M^(1): twisted EPD + per-p TXY singles
        - Echoed TXY mixer with micro-Jastrow and phase echo
        - Selective echoed VIC using top-scored q1–q2 pairs per virtual bucket
        - Backbone M^(2): same parameters as M^(1) with q2 partners

    Hyperparameters keep O(N) parameters and gates; the ansatz is number-of-qubits agnostic.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): Hamiltonian (use only allowed getters)
        n_layers (int, optional): number of layers. Defaults to 2.
        rho_mix (float, optional): mixer edge density K ≈ rho_mix*|occ|. Defaults to 2.0.
        rho_vic (float, optional): VIC selection density per bucket. Defaults to 0.6.
        use_vic (bool, optional): enable VIC block. Defaults to True.
        vic_stretched (bool, optional): initialize ζ_vic >0 for stretched cases. Defaults to False.
        n_vir_irreps (int, optional): number of virtual buckets (proxy for irreps). Defaults to 1.
        enable_cross_irrep_vic (bool, optional): allow VIC when q1 and q2 fall in different buckets.
            Defaults to False (skip cross-irrep VIC by default).
        seed (int, optional): seed for recommended parameter initialization. Defaults to 123.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        rho_mix: float = 2.0,
        rho_vic: float = 0.6,
        use_vic: bool = True,
        vic_stretched: bool = False,
        n_vir_irreps: int = 1,
        enable_cross_irrep_vic: bool = False,
        seed: int = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (allowed API only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)

        # Closed-shell defaults
        self.n_occ: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_vir: int = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.rho_mix: float = float(rho_mix)
        self.rho_vic: float = max(0.0, float(rho_vic))
        self.use_vic: bool = bool(use_vic) and (self.n_vir >= 2)
        self.vic_stretched: bool = bool(vic_stretched)
        self.n_vir_irreps: int = max(1, int(n_vir_irreps))
        self.enable_cross_irrep_vic: bool = bool(enable_cross_irrep_vic)
        self.seed: int = int(seed)

        # Wire helpers: assume [pα, pβ] ordering
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Spatial sets
        self.occ_list: List[int] = list(range(self.n_occ))
        self.vir_list: List[int] = list(range(self.n_occ, self.n_spatial))

        # Two-color matchings within occ/vir
        self.M_occ_c1, self.M_occ_c2 = self._build_two_color_matching(self.occ_list)
        self.M_vir_c1, self.M_vir_c2 = self._build_two_color_matching(self.vir_list)

        # Backbone partners q1(p), q2(p)
        if self.n_vir > 0:
            self.q1_map: List[int] = [self._vir_for_p(p, shift=0) for p in self.occ_list]
            self.q2_map: List[int] = [self._vir_for_p(p, shift=1) for p in self.occ_list]
        else:
            self.q1_map = []
            self.q2_map = []

        # Mixer edges E_ov
        self.mixer_edges: List[Tuple[int, int]] = self._build_mixer_edges()

        # Endpoints for echoed phases
        self.occ_end: List[int] = sorted(set(self.occ_list) | {p for (p, _) in self.mixer_edges})
        self.vir_end: List[int] = (
            sorted({q for (_, q) in self.mixer_edges} | set(self.q1_map) | set(self.q2_map)) if self.n_vir > 0 else []
        )

        # Virtual buckets (proxy irreps)
        self.vir_bucket_of: Dict[int, int] = (
            {v: (v - self.n_occ) % self.n_vir_irreps for v in self.vir_list} if self.n_vir > 0 else {}
        )
        self.vic_buckets: List[int] = (sorted(set(self.vir_bucket_of.values())) if (self.use_vic and self.n_vir > 0) else [])

        # VIC selection: top K_vic per bucket among eligible p
        self.vic_selected_ps_by_bucket: Dict[int, List[int]] = self._select_vic_pairs()

        # Parameter indexing per layer
        self.layer_slices: List[Dict[str, object]] = []
        pos = 0
        Km = len(self.mixer_edges)
        B = len(self.vic_buckets)
        for _ in range(self.n_layers):
            sl: Dict[str, object] = {}
            # Intra-space: 8 scalars
            sl["gam_occ1"] = pos; pos += 1
            sl["lam_occ1"] = pos; pos += 1
            sl["gam_occ2"] = pos; pos += 1
            sl["lam_occ2"] = pos; pos += 1
            sl["gam_vir1"] = pos; pos += 1
            sl["lam_vir1"] = pos; pos += 1
            sl["gam_vir2"] = pos; pos += 1
            sl["lam_vir2"] = pos; pos += 1
            # Backbones per occupied
            sl["chi_p_start"] = pos; sl["chi_p_len"] = self.n_occ; pos += self.n_occ
            sl["theta_p_start"] = pos; sl["theta_p_len"] = self.n_occ; pos += self.n_occ
            sl["kappa_c"] = pos; pos += 1
            sl["phi_even"] = pos; pos += 1
            sl["phi_odd"] = pos; pos += 1
            # Mixer
            sl["alpha_start"] = pos; sl["alpha_len"] = Km; pos += Km
            sl["zeta_mix"] = pos; pos += 1
            sl["phi_mix"] = pos; pos += 1
            sl["delta_occ"] = pos; pos += 1
            sl["delta_vir"] = pos; pos += 1
            # VIC
            sl["psi_start"] = pos; sl["psi_len"] = B; pos += B
            sl["zeta_vic"] = pos; pos += 1
            self.layer_slices.append(sl)

        self.n_params = pos

        # Recommended initialization
        self._default_params = self._build_initial_params()

    # ---------- builders and helpers ----------
    def _build_two_color_matching(self, spatial_list: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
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
        idx = (p + shift) % max(1, self.n_vir)
        return self.vir_list[idx]

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_occ == 0 or self.n_vir == 0:
            return edges
        K_target = max(0, int(round(self.rho_mix * self.n_occ)))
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

    def _score_vv(self, q1: int, q2: int) -> float:
        # Heuristic virtual-virtual score: larger for closer virtual indices
        d = abs((q2 - self.n_occ) - (q1 - self.n_occ))
        return 1.0 / (1.0 + float(d))

    def _select_vic_pairs(self) -> Dict[int, List[int]]:
        selected: Dict[int, List[int]] = {}
        if not self.use_vic or self.n_vir < 2 or len(self.occ_list) == 0:
            return selected
        # Build candidates grouped by bucket of q1 (and optionally require q2 in same bucket)
        by_bucket: Dict[int, List[Tuple[int, float]]] = {}
        for idx_p, p in enumerate(self.occ_list):
            if idx_p >= len(self.q1_map) or idx_p >= len(self.q2_map):
                continue
            q1 = self.q1_map[idx_p]
            q2 = self.q2_map[idx_p]
            b1 = self.vir_bucket_of.get(q1, 0)
            b2 = self.vir_bucket_of.get(q2, 0)
            if self.enable_cross_irrep_vic or (b1 == b2):
                w = self._score_vv(q1, q2)
                by_bucket.setdefault(b1, []).append((p, w))
        K_vic = max(0, int(qml.numpy.ceil(self.rho_vic * max(1, self.n_occ))))
        for b, lst in by_bucket.items():
            lst_sorted = sorted(lst, key=lambda t: t[1], reverse=True)
            selected[b] = [p for (p, _) in lst_sorted[:K_vic]]
        return selected

    def _apply_TXY_pair(self, theta: qml.numpy.ndarray, phi: qml.numpy.ndarray, p: int, q: int) -> None:
        c = qml.numpy.cos(phi)
        s = qml.numpy.sin(phi)
        # alpha
        qml.IsingXX(phi=theta * c, wires=[self.alpha(p), self.alpha(q)])
        qml.IsingYY(phi=theta * s, wires=[self.alpha(p), self.alpha(q)])
        # beta
        qml.IsingXX(phi=theta * c, wires=[self.beta(p), self.beta(q)])
        qml.IsingYY(phi=theta * s, wires=[self.beta(p), self.beta(q)])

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

    def _apply_RZZ_singlet(self, phi: qml.numpy.ndarray, p: int) -> None:
        qml.IsingZZ(phi=phi, wires=[self.alpha(p), self.beta(p)])

    def _build_initial_params(self) -> qml.numpy.ndarray:
        rs = np.random.RandomState(self.seed)
        total = self.n_params
        init = qml.numpy.zeros((total,), dtype=float)
        pos = 0
        K = len(self.mixer_edges)
        B = len(self.vic_buckets)
        for _ in range(self.n_layers):
            # Relaxations
            vals = [
                rs.uniform(0.0, 0.1), rs.uniform(0.0, 0.08),
                rs.uniform(0.0, 0.1), rs.uniform(0.0, 0.08),
                rs.uniform(0.0, 0.1), rs.uniform(0.0, 0.08),
                rs.uniform(0.0, 0.1), rs.uniform(0.0, 0.08),
            ]
            init[pos : pos + 8] = qml.numpy.array(vals); pos += 8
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
            # mixer alphas (MP2-like heuristic weights)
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
            # VIC psi_r per bucket and zeta_vic
            if B > 0:
                init[pos : pos + B] = rs.uniform(0.0, 0.06, size=(B,))
            pos += B
            init[pos] = (rs.uniform(0.0, 0.03) if self.vic_stretched else 0.0); pos += 1
        return init

    def get_recommended_initial_params(self) -> qml.numpy.ndarray:
        return self._default_params.copy()

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the EPD-DB-TXYMix-pfRel+DecVIC-SV ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        # Prepare RHF reference: occupy first n_elec spin-orbitals
        for w in range(min(self.n_elec, self.n_qubits)):
            qml.X(wires=w)

        if self.n_spatial <= 0:
            return

        # Helper for slices
        def _slice_vals(sl: Dict[str, object], key: str) -> qml.numpy.ndarray:
            start = sl[f"{key}_start"]  # type: ignore[index]
            ln = sl[f"{key}_len"]  # type: ignore[index]
            return params[start : start + ln]

        for ell in range(self.n_layers):
            sl = self.layer_slices[ell]

            # Intra-space pair-fSim (two-color)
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

            # Backbones require virtuals
            if self.n_vir > 0:
                chi_p = _slice_vals(sl, "chi_p")
                th_p = _slice_vals(sl, "theta_p")
                kappa_c = params[sl["kappa_c"]]  # type: ignore[index]
                phi_even = params[sl["phi_even"]]  # type: ignore[index]
                phi_odd = params[sl["phi_odd"]]  # type: ignore[index]
                theta_c = qml.numpy.pi / 4.0 + kappa_c

                # Backbone M^(1)
                for idx_p, p in enumerate(self.occ_list):
                    if idx_p >= len(self.q1_map):
                        break
                    q = self.q1_map[idx_p]
                    chi = chi_p[idx_p] if idx_p < len(chi_p) else 0.0
                    phi_b = phi_even if (p % 2 == 0) else phi_odd
                    self._apply_RZZ_singlet(phi=chi, p=p)
                    self._apply_RZZ_singlet(phi=chi, p=q)
                    self._apply_TXY_pair(theta=theta_c, phi=phi_b, p=p, q=q)
                    self._apply_RZZ_singlet(phi=-chi, p=p)
                    self._apply_RZZ_singlet(phi=-chi, p=q)
                    theta_p = th_p[idx_p] if idx_p < len(th_p) else 0.0
                    self._apply_TXY_pair(theta=theta_p, phi=phi_b, p=p, q=q)

            # Echoed mixer (also requires virtuals for edges)
            alpha_e = _slice_vals(sl, "alpha") if len(self.mixer_edges) > 0 else qml.numpy.array([])
            zeta_mix = params[sl["zeta_mix"]]  # type: ignore[index]
            phi_mix = params[sl["phi_mix"]]  # type: ignore[index]
            delta_occ = params[sl["delta_occ"]]  # type: ignore[index]
            delta_vir = params[sl["delta_vir"]]  # type: ignore[index]

            # Phase pre-echo
            for k in self.occ_end:
                qml.RZ(phi=delta_occ / 2.0, wires=self.alpha(k))
                qml.RZ(phi=delta_occ / 2.0, wires=self.beta(k))
            for k in self.vir_end:
                qml.RZ(phi=delta_vir / 2.0, wires=self.alpha(k))
                qml.RZ(phi=delta_vir / 2.0, wires=self.beta(k))
            # Micro-Jastrow pre-echo
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=zeta_mix, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=zeta_mix, wires=[self.beta(p), self.beta(q)])
            # Mixer TXY
            for e_idx, (p, q) in enumerate(self.mixer_edges):
                a = alpha_e[e_idx] if e_idx < len(alpha_e) else 0.0
                c = qml.numpy.cos(phi_mix)
                s = qml.numpy.sin(phi_mix)
                qml.IsingXX(phi=a * c, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingYY(phi=a * s, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingXX(phi=a * c, wires=[self.beta(p), self.beta(q)])
                qml.IsingYY(phi=a * s, wires=[self.beta(p), self.beta(q)])
            # Micro-Jastrow post-echo
            for (p, q) in self.mixer_edges:
                qml.IsingZZ(phi=-zeta_mix, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=-zeta_mix, wires=[self.beta(p), self.beta(q)])
            # Phase post-echo
            for k in self.vir_end:
                qml.RZ(phi=-delta_vir / 2.0, wires=self.alpha(k))
                qml.RZ(phi=-delta_vir / 2.0, wires=self.beta(k))
            for k in self.occ_end:
                qml.RZ(phi=-delta_occ / 2.0, wires=self.alpha(k))
                qml.RZ(phi=-delta_occ / 2.0, wires=self.beta(k))

            # Selective VIC echo
            if self.use_vic and self.n_vir >= 2:
                psi_r = _slice_vals(sl, "psi") if len(self.vic_buckets) > 0 else qml.numpy.array([])
                zeta_vic = params[sl["zeta_vic"]]  # type: ignore[index]
                for b in self.vic_buckets:
                    psi = psi_r[b] if b < len(psi_r) else 0.0
                    for p in self.vic_selected_ps_by_bucket.get(b, []):
                        idx_p = p  # p is an occupied spatial index
                        if idx_p >= len(self.q1_map) or idx_p >= len(self.q2_map):
                            continue
                        q1 = self.q1_map[idx_p]
                        q2 = self.q2_map[idx_p]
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
            if self.n_vir > 0:
                chi_p = _slice_vals(sl, "chi_p")
                th_p = _slice_vals(sl, "theta_p")
                kappa_c = params[sl["kappa_c"]]  # type: ignore[index]
                phi_even = params[sl["phi_even"]]  # type: ignore[index]
                phi_odd = params[sl["phi_odd"]]  # type: ignore[index]
                theta_c = qml.numpy.pi / 4.0 + kappa_c
                for idx_p, p in enumerate(self.occ_list):
                    if idx_p >= len(self.q2_map):
                        break
                    q = self.q2_map[idx_p]
                    chi = chi_p[idx_p] if idx_p < len(chi_p) else 0.0
                    phi_b = phi_even if (p % 2 == 0) else phi_odd
                    self._apply_RZZ_singlet(phi=chi, p=p)
                    self._apply_RZZ_singlet(phi=chi, p=q)
                    self._apply_TXY_pair(theta=theta_c, phi=phi_b, p=p, q=q)
                    self._apply_RZZ_singlet(phi=-chi, p=p)
                    self._apply_RZZ_singlet(phi=-chi, p=q)
                    theta_p = th_p[idx_p] if idx_p < len(th_p) else 0.0
                    self._apply_TXY_pair(theta=theta_p, phi=phi_b, p=p, q=q)
        # end circuit
