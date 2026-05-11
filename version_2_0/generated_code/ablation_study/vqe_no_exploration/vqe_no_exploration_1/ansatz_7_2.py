from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class LRCompact_PMF_IGX_SJdb_v12(BaseVQEAnsatz):
    """LR-Compact-PMF-IGX-SJdb v1.2

    Robust budgeted low-rank pair-mode Fourier (PMF) with spin-summed XY exchanges,
    compressed spin-Jastrow echoes (SJdb), interleaved geminal mixers (IGX),
    and PES-stable pruning heuristics. Size-agnostic and spin-scalar by construction.

    Block order (applied in circuit order):
      |HF> -> U_orb -> U_AB^{cond} -> U_F(in) -> U_FP^{(D_FP)} [-> U_FP^{lite,inv}] ->
      SA-FLR2(pass1, r1) -> Geminal G1 -> U_F(out)^† -> SA-FLR2(pass2, r2) ->
      EXJXdb^{lite}(C_EX) -> Geminal G2 -> U_XJX^{late} -> U_pair_loc^{pruned}

    All rotations are real angles. The ansatz preserves S^2 via spin-summed XY and ZZ.

    Args:
        device: Wrapped device
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        use_hf_reference: Prepare closed-shell HF reference if True
        n_orb_layers: Nearest-neighbor orbital Givens layers at start
        n_F_in_layers: Pre-Fourier orbital layers
        n_F_out_layers: Post-Fourier orbital layers (applied as adjoint later)
        use_AB_cond: Alternating-bond mixer; enabled by default for small chains
        use_FP: Enable pair-mode Fourier butterfly
        auto_enable_fp_lite_inv: Enable inverse-lite FP automatically for larger systems
        D_FP_auto: If True, FP depth is ceil(log2(S)); else use D_FP_manual
        D_FP_manual: Manual FP stages if D_FP_auto is False
        c_param_factor: SA+EX parameter budget factor c so N_param^{SA+EX} <= c * N_spatial
        r_frac_per_pass: Target fraction for low-rank SA channels per pass (capped by R_total_max)
        R_total_max: Absolute cap for total SA channels (sum across passes)
        ex_frac: Fraction of N_spatial used to cap EXJXdb lite channels C_EX
        pair_loc_max_range: Max spatial distance for local-pruned pairs
        pair_loc_cap_frac: Cap K_pairs <= pair_loc_cap_frac * N_spatial
        use_geminal_layers: Enable geminal mixers G1/G2
        use_XJX_late: Enable late XJX echo on neighbors
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_hf_reference: bool = True,
        n_orb_layers: int = 1,
        n_F_in_layers: int = 1,
        n_F_out_layers: int = 1,
        use_AB_cond: bool = True,
        use_FP: bool = True,
        auto_enable_fp_lite_inv: bool = True,
        D_FP_auto: bool = True,
        D_FP_manual: int = 2,
        c_param_factor: int = 10,
        r_frac_per_pass: float = 0.12,
        R_total_max: int = 12,
        ex_frac: float = 0.10,
        pair_loc_max_range: int = 2,
        pair_loc_cap_frac: float = 1.0,
        use_geminal_layers: bool = True,
        use_XJX_late: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes via allowed getters
        so = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals = so if so is not None else self.n_qubits
        self.n_spatial = max(1, self.n_spin_orbitals // 2)
        e_tot = self.hamiltonian.get_electrons()
        self.n_electrons = max(0, int(e_tot)) if e_tot is not None else 0

        # Hyperparameters
        self.use_hf_reference = bool(use_hf_reference)
        self.n_orb_layers = int(max(0, n_orb_layers))
        self.n_F_in_layers = int(max(0, n_F_in_layers))
        self.n_F_out_layers = int(max(0, n_F_out_layers))
        self.use_AB_cond = bool(use_AB_cond)
        self.use_FP = bool(use_FP)
        self.auto_enable_fp_lite_inv = bool(auto_enable_fp_lite_inv)
        self.D_FP_auto = bool(D_FP_auto)
        self.D_FP_manual = int(max(0, D_FP_manual))
        self.c_param_factor = int(max(0, c_param_factor))
        self.r_frac_per_pass = float(max(0.0, min(1.0, r_frac_per_pass)))
        self.R_total_max = int(max(1, R_total_max))
        self.ex_frac = float(max(0.0, min(1.0, ex_frac)))
        self.pair_loc_max_range = int(max(0, pair_loc_max_range))
        self.pair_loc_cap_frac = float(max(0.0, min(2.0, pair_loc_cap_frac)))
        self.use_geminal_layers = bool(use_geminal_layers)
        self.use_XJX_late = bool(use_XJX_late)

        # Derived sets (spatial indexing)
        self.occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.virt_spatial = max(0, self.n_spatial - self.occ_spatial)
        self.occ_indices = list(range(self.occ_spatial))
        self.virt_indices = list(range(self.occ_spatial, self.n_spatial))
        mcount = min(len(self.occ_indices), len(self.virt_indices))
        self.matched_pairs = [(self.occ_indices[i], self.virt_indices[i]) for i in range(mcount)]
        self.neighbor_pairs = [(s, s + 1) for s in range(self.n_spatial - 1)]
        self.even_pairs = [(s, s + 1) for s in range(0, self.n_spatial - 1, 2)]
        self.odd_pairs = [(s, s + 1) for s in range(1, self.n_spatial - 1, 2)]

        # Local-pruned candidates (exclude matched) within distance cap
        all_pairs = {(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)}
        near_pairs = {pq for pq in all_pairs if (pq[1] - pq[0]) <= self.pair_loc_max_range}
        matched_set = set(self.matched_pairs)
        local_all = sorted(list(near_pairs - matched_set))
        cap_pairs = int(max(0, math.floor(self.pair_loc_cap_frac * self.n_spatial)))
        self.local_pairs = local_all[:cap_pairs] if cap_pairs > 0 else []

        # Conditional defaults
        self.enable_AB = self.use_AB_cond and (self.n_spatial > 1) and (self.n_spatial <= 12)
        self.enable_fp_lite_inv = self.auto_enable_fp_lite_inv and (self.n_spatial >= 12)
        self.D_FP = (math.ceil(math.log2(self.n_spatial)) if self.D_FP_auto else self.D_FP_manual) if self.n_spatial > 1 else 0

        # SA + EX budget and selections (deterministic, measurement-aware proxy via geometry)
        saex_budget = self.c_param_factor * self.n_spatial
        r_target = int(math.ceil(self.r_frac_per_pass * self.n_spatial))
        r_cap = min(self.R_total_max, len(self.matched_pairs))
        self.r1 = min(r_target, r_cap)
        self.r2 = min(r_target, r_cap)
        total_sa = min(self.r1 + self.r2, 2 * r_cap)
        # EXJXdb lite channels (compressed)
        ex_cap_geo = int(math.ceil(self.ex_frac * self.n_spatial))
        # two params per channel (theta, gamma) but count managed in layout below
        self.ex_channels = max(0, min(ex_cap_geo, len(self.matched_pairs)))

        # Parameter layout in order of appearance
        self._layout = []  # (name, count)
        # U_orb (start)
        if self.n_orb_layers > 0 and self.n_spatial > 1:
            self._layout.append(("U_orb", (self.n_spatial - 1) * self.n_orb_layers))
        # U_AB^{cond}
        if self.enable_AB:
            self._layout.append(("U_AB_eta_e", 1))
            self._layout.append(("U_AB_eta_o", 1))
        # U_F(in)
        if self.n_F_in_layers > 0 and self.n_spatial > 1:
            self._layout.append(("U_F_in", (self.n_spatial - 1) * self.n_F_in_layers))
        # U_FP main (single omega)
        if self.use_FP and self.D_FP > 0:
            self._layout.append(("U_FP_omega", 1))
        # Optional U_FP^{lite,inv}
        if self.use_FP and self.enable_fp_lite_inv and self.D_FP > 0:
            self._layout.append(("U_FP_inv_omega", 1))
        # SA-FLR2 pass 1 (low-rank)
        if self.r1 > 0:
            self._layout.append(("U_SA_pass1", self.r1))
        # Geminal G1
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            self._layout.append(("U_gem_G1", len(self.matched_pairs)))
        # U_F(out)^† (apply adjoint later)
        if self.n_F_out_layers > 0 and self.n_spatial > 1:
            self._layout.append(("U_F_out", (self.n_spatial - 1) * self.n_F_out_layers))
        # SA-FLR2 pass 2
        if self.r2 > 0:
            self._layout.append(("U_SA_pass2", self.r2))
        # EXJXdb^{lite}
        if self.ex_channels > 0:
            self._layout.append(("U_EXJX_theta", self.ex_channels))
            self._layout.append(("U_EXJX_gamma", self.ex_channels))
        # Geminal G2
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            self._layout.append(("U_gem_G2", len(self.matched_pairs)))
        # U_XJX^{late} on neighbors
        if self.use_XJX_late and len(self.neighbor_pairs) > 0:
            self._layout.append(("U_XJX_late_theta", len(self.neighbor_pairs)))
            self._layout.append(("U_XJX_late_gamma", len(self.neighbor_pairs)))
        # U_pair_loc^{pruned}
        if len(self.local_pairs) > 0:
            self._layout.append(("U_pair_loc_pruned", len(self.local_pairs)))

        # Total number of trainable parameters (fallback to 1 if empty)
        self.n_params = sum(cnt for _, cnt in self._layout) if self._layout else 1

    # -------- helpers --------
    def _spin_wires(self, s: int):
        a = 2 * s
        b = a + 1
        return a, b

    def _xy_exchange(self, p: int, q: int, phi) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        if pa < self.n_qubits and qa < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[pa, qa])
        if pb < self.n_qubits and qb < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[pb, qb])

    def _jastrow_spatial(self, p: int, q: int, gamma) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        for w in [pa, pb, qa, qb]:
            if w < self.n_qubits:
                qml.RZ(phi=-gamma, wires=w)
        for u, v in [(pa, qa), (pa, qb), (pb, qa), (pb, qb)]:
            if u < self.n_qubits and v < self.n_qubits:
                qml.IsingZZ(phi=gamma / 2.0, wires=[u, v])

    def _orbital_layers(self, angles: qml.numpy.ndarray, n_layers: int) -> None:
        if n_layers <= 0 or self.n_spatial <= 1:
            return
        idx = 0
        for layer in range(n_layers):
            start = layer % 2
            for s in range(start, self.n_spatial - 1, 2):
                self._xy_exchange(s, s + 1, angles[idx])
                idx += 1

    def _U_F(self, angles: qml.numpy.ndarray, n_layers: int) -> None:
        self._orbital_layers(angles=angles, n_layers=n_layers)

    def _U_FP(self, omega) -> None:
        S = self.n_spatial
        if S <= 1 or self.D_FP <= 0:
            return
        # Butterfly-style ring with powers-of-two strides (deterministic, depth = D_FP)
        for l in range(self.D_FP):
            stride = min(1 << l, S - 1)
            used = set()
            for i in range(S):
                j = (i + stride) % S
                a, b = min(i, j), max(i, j)
                if a == b or (a, b) in used:
                    continue
                used.add((a, b))
                self._xy_exchange(a, b, omega)

    # -------- main circuit --------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # HF reference (closed-shell default)
        if self.use_hf_reference and self.n_qubits > 0:
            occ_so = min(self.n_qubits, max(0, 2 * self.occ_spatial))
            state = qml.numpy.zeros(self.n_qubits, dtype=int)
            if occ_so > 0:
                state[:occ_so] = 1
            if self.n_electrons % 2 == 1 and occ_so < self.n_qubits:
                state[occ_so] = 1
            qml.BasisState(state=state, wires=list(range(self.n_qubits)))

        idx = 0

        # U_orb
        if self.n_orb_layers > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_orb_layers
            ang = params[idx : idx + cnt]
            idx += cnt
            self._orbital_layers(angles=ang, n_layers=self.n_orb_layers)

        # U_AB^{cond}
        if self.enable_AB:
            eta_e = params[idx]; idx += 1
            eta_o = params[idx]; idx += 1
            for p, q in self.even_pairs:
                self._xy_exchange(p, q, eta_e)
            for p, q in self.odd_pairs:
                self._xy_exchange(p, q, eta_o)

        # U_F(in)
        if self.n_F_in_layers > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_F_in_layers
            fin = params[idx : idx + cnt]
            idx += cnt
            self._U_F(angles=fin, n_layers=self.n_F_in_layers)

        # U_FP
        if self.use_FP and self.D_FP > 0:
            omega = params[idx]; idx += 1
            self._U_FP(omega=omega)

        # U_FP^{lite,inv} (optional)
        if self.use_FP and self.enable_fp_lite_inv and self.D_FP > 0:
            omega_inv = params[idx]; idx += 1
            # Use exact inverse schedule via adjoint for stability
            def _fp_block(om_local):
                self._U_FP(omega=om_local)
            qml.adjoint(_fp_block)(omega_inv)

        # SA-FLR2 pass 1 (low-rank matched pairs)
        if self.r1 > 0:
            th1 = params[idx : idx + self.r1]
            idx += self.r1
            for t in range(self.r1):
                p, a = self.matched_pairs[t]
                self._xy_exchange(p, a, th1[t])

        # Geminal G1 (spin-summed exchanges on all matched pairs)
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            xi1 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                self._xy_exchange(p, a, xi1[t])

        # U_F(out)^†
        if self.n_F_out_layers > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_F_out_layers
            fout = params[idx : idx + cnt]
            idx += cnt
            def _U_F_out_block(angles_local):
                self._U_F(angles=angles_local, n_layers=self.n_F_out_layers)
            qml.adjoint(_U_F_out_block)(fout)

        # SA-FLR2 pass 2
        if self.r2 > 0:
            th2 = params[idx : idx + self.r2]
            idx += self.r2
            for t in range(self.r2):
                p, a = self.matched_pairs[t]
                self._xy_exchange(p, a, th2[t])

        # EXJXdb^{lite}: echo on top ex_channels matched pairs
        if self.ex_channels > 0:
            thetas = params[idx : idx + self.ex_channels]
            idx += self.ex_channels
            gammas = params[idx : idx + self.ex_channels]
            idx += self.ex_channels
            for k in range(self.ex_channels):
                p, a = self.matched_pairs[k]
                th = thetas[k]
                gm = gammas[k]
                def _E_half(theta_local):
                    self._xy_exchange(p, a, theta_local)
                _E_half(theta_local=-0.5 * th)
                self._jastrow_spatial(p, a, gm)
                _E_half(theta_local=+0.5 * th)

        # Geminal G2
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            xi2 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                self._xy_exchange(p, a, xi2[t])

        # U_XJX^{late} (neighbors)
        if self.use_XJX_late and len(self.neighbor_pairs) > 0:
            thetas = params[idx : idx + len(self.neighbor_pairs)]
            idx += len(self.neighbor_pairs)
            gammas = params[idx : idx + len(self.neighbor_pairs)]
            idx += len(self.neighbor_pairs)
            for k, (p, q) in enumerate(self.neighbor_pairs):
                th = thetas[k]
                gm = gammas[k]
                def _E_half(theta_local):
                    self._xy_exchange(p, q, theta_local)
                _E_half(theta_local=-0.5 * th)
                self._jastrow_spatial(p, q, gm)
                _E_half(theta_local=+0.5 * th)

        # U_pair_loc^{pruned}
        if len(self.local_pairs) > 0:
            loc = params[idx : idx + len(self.local_pairs)]
            idx += len(self.local_pairs)
            for t, (p, q) in enumerate(self.local_pairs):
                self._xy_exchange(p, q, loc[t])

        return
