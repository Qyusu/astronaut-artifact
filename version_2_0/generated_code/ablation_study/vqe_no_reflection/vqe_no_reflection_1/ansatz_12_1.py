from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVBrickMEIRsplitLR2Ansatz(BaseVQEAnsatz):
    """OV‑BrickME+IRsplit‑LR2 ansatz (irrep‑aware constant OV brickwork echo with block‑local geminals, split LR pair‑doubles).

    Fallback implementation without explicit symmetry/integral info: single global irrep, structure built from electron/orbital counts only.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (methods used: get_* only)
        n_blocks (int, optional): number of repeated blocks L. Default: 2 (LR2)
        hf_prep (bool, optional): prepare Hartree–Fock reference state. Default: True
        interleaved_spin (bool, optional): assume interleaved JW ordering [a0,b0,a1,b1,...]. Default: True
        s_frac_r (Optional[List[float]], optional): micro‑echo scaling for brick geminals per block. If None, set to ~0.22. Default: None
        s_frac_s (Optional[List[float]], optional): micro‑echo scaling for star micro‑echo per block. If None, set to ~0.20. Default: None
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        hf_prep: bool = True,
        interleaved_spin: bool = True,
        s_frac_r: Optional[List[float]] = None,
        s_frac_s: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin: int = self.hamiltonian.get_spin_orbitals()
        # Ensure the spatial orbital count is consistent with the qubits actually used by this ansatz
        self.M: int = max(1, min(self.n_qubits, n_spin) // 2)  # number of spatial orbitals
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_occ_spatial: int = max(0, min(self.M, self.n_elec // 2))
        self.n_virt_spatial: int = max(0, self.M - self.n_occ_spatial)

        # Hyperparameters
        self.n_blocks: int = max(1, int(n_blocks))
        self.hf_prep: bool = bool(hf_prep)
        self.interleaved_spin: bool = bool(interleaved_spin)

        # Micro‑echo scale fractions (frozen per block)
        if s_frac_r is None:
            self.s_frac_r: List[float] = [0.22 for _ in range(self.n_blocks)]
        else:
            self.s_frac_r = list(s_frac_r) if len(s_frac_r) == self.n_blocks else [float(s_frac_r[0])] * self.n_blocks
        if s_frac_s is None:
            self.s_frac_s: List[float] = [0.20 for _ in range(self.n_blocks)]
        else:
            self.s_frac_s = list(s_frac_s) if len(s_frac_s) == self.n_blocks else [float(s_frac_s[0])] * self.n_blocks

        # Precompute register structure (frozen across a scan).
        self._build_register_structure()

        # Parameter bookkeeping
        self.n_near_edges: int = len(self.edges_near)  # |M_A ∪ M_B|
        # Per‑block parameters count (φ: M; λ:2; χ:1; γ per near edge; γ2e:1; γ2o:1; γF:1; β_ring:1; α_O:1; α_V:1; δ:1; θ:1; θ_3:1; θ_>=4:1; κ_near:1; κ_cross:1)
        self.params_per_block: int = self.M + 2 + 1 + self.n_near_edges + 2 + 1 + 1 + 1 + 2 + 1 + 3 + 2
        self.n_params: int = self.n_blocks * self.params_per_block

    # -----------------------------
    # Building frozen structures
    # -----------------------------
    def _build_register_structure(self) -> None:
        """Construct frozen edge sets and binning using only counts (single global irrep fallback)."""
        M = self.M
        O = list(range(self.n_occ_spatial))
        V = list(range(self.n_occ_spatial, self.n_occ_spatial + self.n_virt_spatial))

        # Helper: distance on spatial index line
        def dist(p: int, q: int) -> int:
            return abs(p - q)

        # Brickwork matchings (global R): M_A: (i->i), M_B: (i->i+1)
        min_pairs = max(0, min(self.n_occ_spatial, self.n_virt_spatial))
        MA: List[Tuple[int, int]] = [(i, self.n_occ_spatial + i) for i in range(min_pairs)]
        MB: List[Tuple[int, int]] = [(i, self.n_occ_spatial + i + 1) for i in range(max(0, min_pairs - 1))]

        # Skip‑brick sets: connect i -> i+2 by parity
        S_skip_e: List[Tuple[int, int]] = []
        S_skip_o: List[Tuple[int, int]] = []
        for i in range(max(0, min_pairs - 2)):
            edge = (i, self.n_occ_spatial + i + 2)
            if i % 2 == 0:
                S_skip_e.append(edge)
            else:
                S_skip_o.append(edge)

        # Far‑skip: large centroid separation (top quartile approx)
        all_pairs: List[Tuple[int, int]] = [(o, v) for o in O for v in V]
        max_d = max([dist(o, v) for (o, v) in all_pairs], default=0)
        thr = max(3, int(0.75 * max_d)) if max_d > 0 else 0
        far_candidates = [(o, v) for (o, v) in all_pairs if dist(o, v) >= thr]
        # degree cap 1
        used_o = set()
        used_v = set()
        FAR: List[Tuple[int, int]] = []
        for (o, v) in far_candidates:
            if o in used_o or v in used_v:
                continue
            FAR.append((o, v))
            used_o.add(o)
            used_v.add(v)

        # Auxiliary OV ring path: residual simple ring from O to V shifted by 1
        RING: List[Tuple[int, int]] = []
        if self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
            for i in range(min_pairs):
                RING.append((i, self.n_occ_spatial + ((i + 1) % self.n_virt_spatial)))

        # Star hubs (global irrep): choose mid occupied and mid virtual
        hub_O = O[len(O) // 2] if len(O) > 0 else None
        hub_V = V[len(V) // 2] if len(V) > 0 else None
        STAR_O: List[Tuple[int, int]] = []  # hub_O -> all V
        STAR_V: List[Tuple[int, int]] = []  # all O -> hub_V
        if hub_O is not None:
            STAR_O = [(hub_O, v) for v in V]
        if hub_V is not None:
            STAR_V = [(o, hub_V) for o in O]

        # Cross‑OV booster (lean, degree‑capped, ~0.25*|R| edges)
        used_o = set()
        used_v = set()
        CROSS: List[Tuple[int, int]] = []
        target = max(0, (self.M // 4))
        for (o, v) in all_pairs:
            if (o, v) in MA or (o, v) in MB:
                continue
            if o in used_o or v in used_v:
                continue
            CROSS.append((o, v))
            used_o.add(o)
            used_v.add(v)
            if len(CROSS) >= target:
                break

        # Pair‑doubles LR split by distance
        PAIR3: List[Tuple[int, int]] = []
        PAIR4P: List[Tuple[int, int]] = []
        used_o3 = set()
        used_v3 = set()
        used_o4 = set()
        used_v4 = set()
        for (o, v) in all_pairs:
            if (o, v) in MA or (o, v) in MB:
                continue
            d = dist(o, v)
            if d == 3 and o not in used_o3 and v not in used_v3:
                PAIR3.append((o, v))
                used_o3.add(o)
                used_v3.add(v)
            elif d >= 4 and o not in used_o4 and v not in used_v4:
                PAIR4P.append((o, v))
                used_o4.add(o)
                used_v4.add(v)

        # Jastrow bins over spatial orbitals: short (adjacent), long (others)
        SHORT_ZZ: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, M - 1))]
        LONG_ZZ: List[Tuple[int, int]] = []
        for i in range(M):
            for j in range(i + 2, M):
                LONG_ZZ.append((i, j))

        # Store
        self.edges_MA: List[Tuple[int, int]] = MA
        self.edges_MB: List[Tuple[int, int]] = MB
        self.edges_near: List[Tuple[int, int]] = MA + MB
        self.edges_skip_e: List[Tuple[int, int]] = S_skip_e
        self.edges_skip_o: List[Tuple[int, int]] = S_skip_o
        self.edges_far: List[Tuple[int, int]] = FAR
        self.edges_ring: List[Tuple[int, int]] = RING
        self.edges_star_O: List[Tuple[int, int]] = STAR_O
        self.edges_star_V: List[Tuple[int, int]] = STAR_V
        self.edges_cross: List[Tuple[int, int]] = CROSS
        self.edges_pair3: List[Tuple[int, int]] = PAIR3
        self.edges_pair4p: List[Tuple[int, int]] = PAIR4P
        self.zz_short_pairs: List[Tuple[int, int]] = SHORT_ZZ
        self.zz_long_pairs: List[Tuple[int, int]] = LONG_ZZ

    # -----------------------------
    # Wire helpers
    # -----------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p if self.interleaved_spin else p

    def _beta(self, p: int) -> int:
        return 2 * p + 1 if self.interleaved_spin else (p + self.M)

    def _wires_spatial_pair(self, p: int, q: int) -> Tuple[List[int], List[int]]:
        return [self._alpha(p), self._beta(p)], [self._alpha(q), self._beta(q)]

    # -----------------------------
    # Primitive gates
    # -----------------------------
    def _apply_pair_double(self, theta: float, p: int, q: int) -> None:
        w1, w2 = self._wires_spatial_pair(p, q)
        if len(w1) == 2 and len(w2) == 2:
            qml.FermionicDoubleExcitation(weight=theta, wires1=w1, wires2=w2)

    def _apply_pair_single_xy(self, theta: float, p: int, q: int) -> None:
        # Apply spin‑paired SingleExcitation (alpha and beta) to preserve seniority
        qml.SingleExcitation(phi=theta, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(phi=theta, wires=[self._beta(p), self._beta(q)])

    def _apply_local_J_for_pair(self, lam_eff: float, p: int, q: int) -> None:
        # Spin‑summed ZZ on the two spatial orbitals (alpha‑alpha and beta‑beta)
        qml.IsingZZ(phi=lam_eff, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingZZ(phi=lam_eff, wires=[self._beta(p), self._beta(q)])

    def _micro_echo_geminal(self, gamma: float, lam_eff: float, p: int, q: int) -> None:
        # U(γ/2)·J(λr/2)·U(−γ)·J(λr/2)·U(γ/2) with U = pair‑double
        self._apply_pair_double(theta=0.5 * gamma, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_double(theta=-gamma, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_double(theta=0.5 * gamma, p=p, q=q)

    def _micro_echo_star_xy(self, alpha: float, lam_eff: float, p: int, q: int) -> None:
        # U(α/2)·J(λs/2)·U(−α)·J(λs/2)·U(α/2) with U = spin‑paired single XY
        self._apply_pair_single_xy(theta=0.5 * alpha, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_single_xy(theta=-alpha, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_single_xy(theta=0.5 * alpha, p=p, q=q)

    def _apply_jastrow_bins(self, lam_short: float, lam_long: float, scale: float) -> None:
        # Apply ZZ Jastrow split into short/long bins; spin‑summed (αα and ββ)
        ls = lam_short * scale
        ll = lam_long * scale
        for (i, j) in self.zz_short_pairs:
            qml.IsingZZ(phi=ls, wires=[self._alpha(i), self._alpha(j)])
            qml.IsingZZ(phi=ls, wires=[self._beta(i), self._beta(j)])
        for (i, j) in self.zz_long_pairs:
            qml.IsingZZ(phi=ll, wires=[self._alpha(i), self._alpha(j)])
            qml.IsingZZ(phi=ll, wires=[self._beta(i), self._beta(j)])

    def _apply_fourZ_tail(self, chi: float) -> None:
        # Four‑Z Jastrow on adjacent spatial orbital pairs
        for i in range(max(0, self.M - 1)):
            wires = [self._alpha(i), self._beta(i), self._alpha(i + 1), self._beta(i + 1)]
            qml.MultiRZ(theta=chi, wires=wires)

    # -----------------------------
    # Parameter slicing per block
    # -----------------------------
    def _parse_block_params(self, params: qml.numpy.ndarray, block: int) -> Dict[str, object]:
        base = block * self.params_per_block
        i = base
        M = self.M
        n_near = self.n_near_edges

        phi = params[i : i + M]
        i += M
        lam_short = params[i]
        lam_long = params[i + 1]
        i += 2
        chi = params[i]
        i += 1
        gammas = params[i : i + n_near]
        i += n_near
        g2e = params[i]
        g2o = params[i + 1]
        i += 2
        gF = params[i]
        i += 1
        beta_ring = params[i]
        i += 1
        alpha_O = params[i]
        alpha_V = params[i + 1]
        i += 2
        delta = params[i]
        i += 1
        theta_near = params[i]
        i += 1
        theta_3 = params[i]
        i += 1
        theta_ge4 = params[i]
        i += 1
        kappa_near = params[i]
        kappa_cross = params[i + 1]
        # i += 2  # not needed further

        return {
            "phi": phi,
            "lam_short": lam_short,
            "lam_long": lam_long,
            "chi": chi,
            "gammas": gammas,
            "g2e": g2e,
            "g2o": g2o,
            "gF": gF,
            "beta_ring": beta_ring,
            "alpha_O": alpha_O,
            "alpha_V": alpha_V,
            "delta": delta,
            "theta_near": theta_near,
            "theta_3": theta_3,
            "theta_ge4": theta_ge4,
            "kappa_near": kappa_near,
            "kappa_cross": kappa_cross,
        }

    # -----------------------------
    # Circuit
    # -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV‑BrickME+IRsplit‑LR2 ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; index into it.
        """
        # Hartree–Fock reference (|11..100..0>) if requested
        if self.hf_prep:
            occ_vec = qml.numpy.zeros(self.n_qubits, dtype=int)
            n_fill = min(self.n_qubits, self.n_elec)
            if n_fill > 0:
                occ_vec[:n_fill] = 1
            qml.BasisState(state=occ_vec, wires=range(self.n_qubits))

        # Loop over blocks
        for b in range(self.n_blocks):
            pblk = self._parse_block_params(params=params, block=b)
            lam_short = pblk["lam_short"]
            lam_long = pblk["lam_long"]

            # D_z(φ^(ℓ)) per spatial orbital (spin‑tied)
            phi = pblk["phi"]
            for s in range(self.M):
                ang = phi[s]
                qml.RZ(phi=ang, wires=self._alpha(s))
                qml.RZ(phi=ang, wires=self._beta(s))

            # J(λ^(ℓ)/4)
            self._apply_jastrow_bins(lam_short=lam_short, lam_long=lam_long, scale=0.25)

            # First half bracket
            # ½ U_pair2^near(θ)
            th_near = pblk["theta_near"] * 0.5
            for (o, v) in self.edges_near:
                self._apply_pair_double(theta=th_near, p=o, q=v)

            # ½ ∏ U_gem^{brick, ME}(γ; λ_r)
            lam_eff_r = self.s_frac_r[b] * (lam_short + lam_long)
            gam = pblk["gammas"]
            for idx, (o, v) in enumerate(self.edges_near):
                self._micro_echo_geminal(gamma=gam[idx] * 0.5, lam_eff=lam_eff_r, p=o, q=v)

            # ½ U_ch^OV(κ_near, κ_cross)
            k_near = pblk["kappa_near"] * 0.5
            k_cross = pblk["kappa_cross"] * 0.5
            for (o, v) in self.edges_near:
                self._apply_pair_single_xy(theta=k_near, p=o, q=v)
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=k_cross, p=o, q=v)

            # ½ U_skip^brick(γ2_e, γ2_o)
            g2e = pblk["g2e"] * 0.5
            g2o = pblk["g2o"] * 0.5
            for (o, v) in self.edges_skip_e:
                self._apply_pair_single_xy(theta=g2e, p=o, q=v)
            for (o, v) in self.edges_skip_o:
                self._apply_pair_single_xy(theta=g2o, p=o, q=v)

            # ½ U_far^OV(γF)
            gF = pblk["gF"] * 0.5
            for (o, v) in self.edges_far:
                self._apply_pair_single_xy(theta=gF, p=o, q=v)

            # ½ U_ring_aux^OV(β_ring)
            b_ring = pblk["beta_ring"] * 0.5
            for (o, v) in self.edges_ring:
                self._apply_pair_single_xy(theta=b_ring, p=o, q=v)

            # ½ ∏ U_starME(α_O, α_V; λ_s)
            lam_eff_s = self.s_frac_s[b] * (lam_short + lam_long)
            aO = pblk["alpha_O"] * 0.5
            aV = pblk["alpha_V"] * 0.5
            for (o, v) in self.edges_star_O:
                self._micro_echo_star_xy(alpha=aO, lam_eff=lam_eff_s, p=o, q=v)
            for (o, v) in self.edges_star_V:
                self._micro_echo_star_xy(alpha=aV, lam_eff=lam_eff_s, p=o, q=v)

            # ½ ∏ U_cross(δ)
            delt = pblk["delta"] * 0.5
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=delt, p=o, q=v)

            # ½ U_pair2^{LR}(θ_3, θ_>=4)
            th3 = pblk["theta_3"] * 0.5
            th4p = pblk["theta_ge4"] * 0.5
            for (o, v) in self.edges_pair3:
                self._apply_pair_double(theta=th3, p=o, q=v)
            for (o, v) in self.edges_pair4p:
                self._apply_pair_double(theta=th4p, p=o, q=v)

            # J(λ^(ℓ)/2)
            self._apply_jastrow_bins(lam_short=lam_short, lam_long=lam_long, scale=0.5)

            # Second half bracket (reverse order)
            # ½ U_pair2^{LR}
            for (o, v) in self.edges_pair3:
                self._apply_pair_double(theta=th3, p=o, q=v)
            for (o, v) in self.edges_pair4p:
                self._apply_pair_double(theta=th4p, p=o, q=v)

            # ½ ∏ U_cross(δ)
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=delt, p=o, q=v)

            # ½ ∏ U_starME(α_O, α_V; λ_s)
            for (o, v) in self.edges_star_O:
                self._micro_echo_star_xy(alpha=aO, lam_eff=lam_eff_s, p=o, q=v)
            for (o, v) in self.edges_star_V:
                self._micro_echo_star_xy(alpha=aV, lam_eff=lam_eff_s, p=o, q=v)

            # ½ U_ring_aux^OV(β_ring)
            for (o, v) in self.edges_ring:
                self._apply_pair_single_xy(theta=b_ring, p=o, q=v)

            # ½ U_far^OV(γF)
            for (o, v) in self.edges_far:
                self._apply_pair_single_xy(theta=gF, p=o, q=v)

            # ½ U_skip^brick(γ2_e, γ2_o)
            for (o, v) in self.edges_skip_e:
                self._apply_pair_single_xy(theta=g2e, p=o, q=v)
            for (o, v) in self.edges_skip_o:
                self._apply_pair_single_xy(theta=g2o, p=o, q=v)

            # ½ U_ch^OV(κ_near, κ_cross)
            for (o, v) in self.edges_near:
                self._apply_pair_single_xy(theta=k_near, p=o, q=v)
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=k_cross, p=o, q=v)

            # ½ ∏ U_gem^{brick, ME}(γ; λ_r)
            for idx, (o, v) in enumerate(self.edges_near):
                self._micro_echo_geminal(gamma=gam[idx] * 0.5, lam_eff=lam_eff_r, p=o, q=v)

            # ½ U_pair2^near(θ)
            for (o, v) in self.edges_near:
                self._apply_pair_double(theta=th_near, p=o, q=v)

            # J(λ^(ℓ)/4) · J_pair(χ)
            self._apply_jastrow_bins(lam_short=lam_short, lam_long=lam_long, scale=0.25)
            self._apply_fourZ_tail(chi=pblk["chi"]) 
