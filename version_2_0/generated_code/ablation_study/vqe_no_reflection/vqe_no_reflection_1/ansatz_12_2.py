from typing import List, Tuple, Dict, Optional, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVBrickMEAuxRing2LR2Ansatz(BaseVQEAnsatz):
    """OV‑BrickME+AuxRing2‑LR2 ansatz.

    Constant OV brickwork echo with block‑local geminals, adaptive micro‑echo scales, dual‑angle
    auxiliary OV ring, split long‑range pair‑doubles, guarded far‑skip, star micro‑echo, lean cross‑OV,
    split J and tail four‑Z. Single‑irrep fallback (no symmetry data required).

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only get_* methods)
        n_blocks (int, optional): number of echoed blocks. Default: 2
        hf_prep (bool, optional): prepare HF reference state. Default: True
        interleaved_spin (bool, optional): wire layout is [a0,b0,a1,b1,...]. Default: True
        s_frac_r (Optional[List[float]], optional): micro‑echo scale fraction for brick geminals per block. Default: None -> 0.22
        s_frac_s (Optional[List[float]], optional): micro‑echo scale fraction for star micro‑echo per block. Default: None -> 0.20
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

        # Determine device wire count if available
        dev_n_wires: Optional[int] = None
        try:
            if hasattr(self.device, "num_wires"):
                dev_n_wires = int(getattr(self.device, "num_wires"))
            elif hasattr(self.device, "wires"):
                dev_n_wires = len(getattr(self.device, "wires"))
        except Exception:
            dev_n_wires = None

        # Sizes from Hamiltonian (constrained by device wires if provided)
        h_n_qubits = self.hamiltonian.get_n_qubits()
        h_n_spin = self.hamiltonian.get_spin_orbitals()
        if dev_n_wires is not None:
            self.n_qubits: int = min(h_n_qubits, dev_n_wires)
            n_spin: int = min(h_n_spin, self.n_qubits)
        else:
            self.n_qubits = h_n_qubits
            n_spin = h_n_spin
        self.M: int = max(1, n_spin // 2)  # spatial orbitals
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_occ_spatial: int = max(0, min(self.M, self.n_elec // 2))
        self.n_virt_spatial: int = max(0, self.M - self.n_occ_spatial)

        # Hyperparameters
        self.n_blocks: int = max(1, int(n_blocks))
        self.hf_prep: bool = bool(hf_prep)
        self.interleaved_spin: bool = bool(interleaved_spin)

        # Frozen micro‑echo scale fractions per block
        if s_frac_r is None:
            self.s_frac_r: List[float] = [0.22 for _ in range(self.n_blocks)]
        else:
            self.s_frac_r = list(s_frac_r) if len(s_frac_r) == self.n_blocks else [float(s_frac_r[0])] * self.n_blocks
        if s_frac_s is None:
            self.s_frac_s: List[float] = [0.20 for _ in range(self.n_blocks)]
        else:
            self.s_frac_s = list(s_frac_s) if len(s_frac_s) == self.n_blocks else [float(s_frac_s[0])] * self.n_blocks

        # Build frozen edge sets (single global irrep fallback)
        self._build_register_structure()

        # Parameter counting per block
        self.n_near_edges: int = len(self.edges_near)  # |M_A| + |M_B|
        # per block: φ:M; λ:2; χ:1; γ:n_near; γ2:2; γF:1; β_e:1; β_o:1; α_O/V:2; δ:1; θ:1; θ3:1; θ>=4:1; κ_near:1; κ_cross:1
        self.params_per_block: int = self.M + 16 + self.n_near_edges
        self.n_params: int = self.n_blocks * self.params_per_block

    # -----------------------------
    # Frozen construction
    # -----------------------------
    def _build_register_structure(self) -> None:
        M = self.M
        O = list(range(self.n_occ_spatial))
        V = list(range(self.n_occ_spatial, self.n_occ_spatial + self.n_virt_spatial))

        def dist(p: int, q: int) -> int:
            return abs(p - q)

        # Brickwork matchings (global): M_A(i->i), M_B(i->i+1)
        min_pairs = max(0, min(self.n_occ_spatial, self.n_virt_spatial))
        MA: List[Tuple[int, int]] = [(i, self.n_occ_spatial + i) for i in range(min_pairs)]
        MB: List[Tuple[int, int]] = [(i, self.n_occ_spatial + i + 1) for i in range(max(0, min_pairs - 1))]

        # Skip‑brick (even/odd)
        S_skip_e: List[Tuple[int, int]] = []
        S_skip_o: List[Tuple[int, int]] = []
        for i in range(max(0, min_pairs - 2)):
            edge = (i, self.n_occ_spatial + i + 2)
            if i % 2 == 0:
                S_skip_e.append(edge)
            else:
                S_skip_o.append(edge)

        # Far‑skip candidates with large distance, degree‑capped, split into two disjoint buckets
        all_pairs: List[Tuple[int, int]] = [(o, v) for o in O for v in V]
        max_d = max([dist(o, v) for (o, v) in all_pairs], default=0)
        thr = max(3, int(0.75 * max_d)) if max_d > 0 else 0
        used_o_f = set()
        used_v_f = set()
        FAR_e: List[Tuple[int, int]] = []
        FAR_o: List[Tuple[int, int]] = []
        toggle = 0
        for (o, v) in all_pairs:
            if dist(o, v) < thr:
                continue
            if o in used_o_f or v in used_v_f:
                continue
            if toggle % 2 == 0:
                FAR_e.append((o, v))
            else:
                FAR_o.append((o, v))
            used_o_f.add(o)
            used_v_f.add(v)
            toggle += 1

        # Auxiliary OV ring: residual edges ordered, split into two disjoint matchings P_e, P_o
        used_initial = set(MA) | set(MB) | set(S_skip_e) | set(S_skip_o) | set(FAR_e) | set(FAR_o)
        residual = [e for e in all_pairs if e not in used_initial]
        # sort by simple centroid heuristic
        residual.sort(key=lambda x: (x[0] + x[1], x[0]))
        R_e: List[Tuple[int, int]] = []
        R_o: List[Tuple[int, int]] = []
        used_o_ring: set = set()
        used_v_ring: set = set()
        for idx, (o, v) in enumerate(residual):
            if o in used_o_ring or v in used_v_ring:
                continue
            if idx % 2 == 0:
                R_e.append((o, v))
            else:
                R_o.append((o, v))
            used_o_ring.add(o)
            used_v_ring.add(v)

        # Star hubs: middle occupied and middle virtual as fallback
        hub_O = O[len(O) // 2] if len(O) > 0 else None
        hub_V = V[len(V) // 2] if len(V) > 0 else None
        STAR_O: List[Tuple[int, int]] = []
        STAR_V: List[Tuple[int, int]] = []
        if hub_O is not None:
            STAR_O = [(hub_O, v) for v in V]
        if hub_V is not None:
            STAR_V = [(o, hub_V) for o in O]

        # Cross‑OV (lean, degree‑capped, exclude earlier and hub incidents)
        used_all = used_initial | set(R_e) | set(R_o)
        if hub_O is not None:
            used_all |= {(hub_O, v) for v in V}
        if hub_V is not None:
            used_all |= {(o, hub_V) for o in O}
        CROSS: List[Tuple[int, int]] = []
        used_o_c = set()
        used_v_c = set()
        target = max(0, self.M // 4)
        for (o, v) in all_pairs:
            if (o, v) in used_all:
                continue
            if o in used_o_c or v in used_v_c:
                continue
            CROSS.append((o, v))
            used_o_c.add(o)
            used_v_c.add(v)
            if len(CROSS) >= target:
                break

        # Pair‑doubles LR split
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

        # Jastrow bins: short (adjacent), long (others) over spatial indices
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
        self.edges_far_e: List[Tuple[int, int]] = FAR_e
        self.edges_far_o: List[Tuple[int, int]] = FAR_o
        self.edges_ring_e: List[Tuple[int, int]] = R_e
        self.edges_ring_o: List[Tuple[int, int]] = R_o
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
    # Primitive operations
    # -----------------------------
    def _apply_pair_double(self, theta: float, p: int, q: int) -> None:
        w1, w2 = self._wires_spatial_pair(p, q)
        if len(w1) == 2 and len(w2) == 2:
            qml.FermionicDoubleExcitation(theta, wires=w1 + w2)

    def _apply_pair_single_xy(self, theta: float, p: int, q: int) -> None:
        # spin‑paired XY (seniority‑preserving)
        qml.SingleExcitation(theta, [self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(theta, [self._beta(p), self._beta(q)])

    def _apply_local_J_for_pair(self, lam_eff: float, p: int, q: int) -> None:
        # spin‑summed ZZ between spatial orbitals p and q
        qml.IsingZZ(lam_eff, [self._alpha(p), self._alpha(q)])
        qml.IsingZZ(lam_eff, [self._beta(p), self._beta(q)])

    def _micro_echo_geminal(self, gamma: float, lam_eff: float, p: int, q: int) -> None:
        # U(γ/2)·J(λ/2)·U(−γ)·J(λ/2)·U(γ/2), U=pair‑double
        self._apply_pair_double(theta=0.5 * gamma, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_double(theta=-gamma, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_double(theta=0.5 * gamma, p=p, q=q)

    def _micro_echo_star_xy(self, alpha: float, lam_eff: float, p: int, q: int) -> None:
        # U(α/2)·J(λ/2)·U(−α)·J(λ/2)·U(α/2), U=spin‑paired single XY
        self._apply_pair_single_xy(theta=0.5 * alpha, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_single_xy(theta=-alpha, p=p, q=q)
        self._apply_local_J_for_pair(lam_eff=0.5 * lam_eff, p=p, q=q)
        self._apply_pair_single_xy(theta=0.5 * alpha, p=p, q=q)

    def _apply_jastrow_bins(self, lam_short: float, lam_long: float, scale: float) -> None:
        ls = lam_short * scale
        ll = lam_long * scale
        for (i, j) in self.zz_short_pairs:
            qml.IsingZZ(ls, [self._alpha(i), self._alpha(j)])
            qml.IsingZZ(ls, [self._beta(i), self._beta(j)])
        for (i, j) in self.zz_long_pairs:
            qml.IsingZZ(ll, [self._alpha(i), self._alpha(j)])
            qml.IsingZZ(ll, [self._beta(i), self._beta(j)])

    def _apply_fourZ_tail(self, chi: float) -> None:
        # four‑Z on adjacent spatial pairs
        for i in range(max(0, self.M - 1)):
            wires = [self._alpha(i), self._beta(i), self._alpha(i + 1), self._beta(i + 1)]
            qml.MultiRZ(chi, wires)

    # -----------------------------
    # Params per block slicing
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
        beta_e = params[i]
        beta_o = params[i + 1]
        i += 2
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

        return {
            "phi": phi,
            "lam_short": lam_short,
            "lam_long": lam_long,
            "chi": chi,
            "gammas": gammas,
            "g2e": g2e,
            "g2o": g2o,
            "gF": gF,
            "beta_e": beta_e,
            "beta_o": beta_o,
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
    # Circuit definition
    # -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the OV‑BrickME+AuxRing2‑LR2 ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # HF reference
        if self.hf_prep:
            occ_vec = np.zeros(self.n_qubits, dtype=int)
            n_fill = min(self.n_qubits, self.n_elec)
            if n_fill > 0:
                occ_vec[:n_fill] = 1
            qml.BasisState(occ_vec, range(self.n_qubits))

        for b in range(self.n_blocks):
            pblk = self._parse_block_params(params=params, block=b)
            lam_short = float(pblk["lam_short"])  # scalar
            lam_long = float(pblk["lam_long"])   # scalar

            # D_z(φ) per spatial orbital (spin‑tied)
            phi = pblk["phi"]
            for s in range(self.M):
                ang = float(phi[s])
                qml.RZ(ang, self._alpha(s))
                qml.RZ(ang, self._beta(s))

            # J(λ/4)
            self._apply_jastrow_bins(lam_short=lam_short, lam_long=lam_long, scale=0.25)

            # First half bracket
            # ½ U_pair2^near(θ)
            th_near = float(pblk["theta_near"]) * 0.5
            for (o, v) in self.edges_near:
                self._apply_pair_double(theta=th_near, p=o, q=v)

            # ½ U_gem^{brick,ME}(γ; λ_r)
            lam_eff_r = self.s_frac_r[b] * (lam_short + lam_long)
            gam = pblk["gammas"]
            for idx, (o, v) in enumerate(self.edges_near):
                self._micro_echo_geminal(gamma=float(gam[idx]) * 0.5, lam_eff=lam_eff_r, p=o, q=v)

            # ½ U_ring_aux^{OV}(β_e, β_o)
            be = float(pblk["beta_e"]) * 0.5
            bo = float(pblk["beta_o"]) * 0.5
            for (o, v) in self.edges_ring_e:
                self._apply_pair_single_xy(theta=be, p=o, q=v)
            for (o, v) in self.edges_ring_o:
                self._apply_pair_single_xy(theta=bo, p=o, q=v)

            # ½ U_ch^OV(κ_near, κ_cross)
            k_near = float(pblk["kappa_near"]) * 0.5
            k_cross = float(pblk["kappa_cross"]) * 0.5
            for (o, v) in self.edges_near:
                self._apply_pair_single_xy(theta=k_near, p=o, q=v)
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=k_cross, p=o, q=v)

            # ½ U_skip^{brick}(γ2_e, γ2_o)
            g2e = float(pblk["g2e"]) * 0.5
            g2o = float(pblk["g2o"]) * 0.5
            for (o, v) in self.edges_skip_e:
                self._apply_pair_single_xy(theta=g2e, p=o, q=v)
            for (o, v) in self.edges_skip_o:
                self._apply_pair_single_xy(theta=g2o, p=o, q=v)

            # ½ U_far^{OV}(γF) on both buckets
            gF = float(pblk["gF"]) * 0.5
            for (o, v) in self.edges_far_e:
                self._apply_pair_single_xy(theta=gF, p=o, q=v)
            for (o, v) in self.edges_far_o:
                self._apply_pair_single_xy(theta=gF, p=o, q=v)

            # ½ U_starME^{OV}(α_O, α_V; λ_s)
            lam_eff_s = self.s_frac_s[b] * (lam_short + lam_long)
            aO = float(pblk["alpha_O"]) * 0.5
            aV = float(pblk["alpha_V"]) * 0.5
            for (o, v) in self.edges_star_O:
                self._micro_echo_star_xy(alpha=aO, lam_eff=lam_eff_s, p=o, q=v)
            for (o, v) in self.edges_star_V:
                self._micro_echo_star_xy(alpha=aV, lam_eff=lam_eff_s, p=o, q=v)

            # ½ U_cross^{OV}(δ)
            delt = float(pblk["delta"]) * 0.5
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=delt, p=o, q=v)

            # ½ U_pair2^{LR}(θ_3, θ_>=4)
            th3 = float(pblk["theta_3"]) * 0.5
            th4p = float(pblk["theta_ge4"]) * 0.5
            for (o, v) in self.edges_pair3:
                self._apply_pair_double(theta=th3, p=o, q=v)
            for (o, v) in self.edges_pair4p:
                self._apply_pair_double(theta=th4p, p=o, q=v)

            # J(λ/2)
            self._apply_jastrow_bins(lam_short=lam_short, lam_long=lam_long, scale=0.5)

            # Second half bracket (reverse order)
            for (o, v) in self.edges_pair3:
                self._apply_pair_double(theta=th3, p=o, q=v)
            for (o, v) in self.edges_pair4p:
                self._apply_pair_double(theta=th4p, p=o, q=v)

            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=delt, p=o, q=v)

            for (o, v) in self.edges_star_O:
                self._micro_echo_star_xy(alpha=aO, lam_eff=lam_eff_s, p=o, q=v)
            for (o, v) in self.edges_star_V:
                self._micro_echo_star_xy(alpha=aV, lam_eff=lam_eff_s, p=o, q=v)

            for (o, v) in self.edges_far_e:
                self._apply_pair_single_xy(theta=gF, p=o, q=v)
            for (o, v) in self.edges_far_o:
                self._apply_pair_single_xy(theta=gF, p=o, q=v)

            for (o, v) in self.edges_skip_e:
                self._apply_pair_single_xy(theta=g2e, p=o, q=v)
            for (o, v) in self.edges_skip_o:
                self._apply_pair_single_xy(theta=g2o, p=o, q=v)

            for (o, v) in self.edges_near:
                self._apply_pair_single_xy(theta=k_near, p=o, q=v)
            for (o, v) in self.edges_cross:
                self._apply_pair_single_xy(theta=k_cross, p=o, q=v)

            for (o, v) in self.edges_ring_e:
                self._apply_pair_single_xy(theta=be, p=o, q=v)
            for (o, v) in self.edges_ring_o:
                self._apply_pair_single_xy(theta=bo, p=o, q=v)

            for idx, (o, v) in enumerate(self.edges_near):
                self._micro_echo_geminal(gamma=float(gam[idx]) * 0.5, lam_eff=lam_eff_r, p=o, q=v)

            for (o, v) in self.edges_near:
                self._apply_pair_double(theta=th_near, p=o, q=v)

            # J(λ/4) · J_pair(χ)
            self._apply_jastrow_bins(lam_short=lam_short, lam_long=lam_long, scale=0.25)
            self._apply_fourZ_tail(chi=float(pblk["chi"]))
