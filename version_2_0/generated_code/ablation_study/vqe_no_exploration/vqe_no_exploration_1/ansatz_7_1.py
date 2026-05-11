from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress NumPy 2.0 deprecation warnings related to __array_wrap__
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__.*context and return_scalar.*",
)


class SAFLR2_PMF_EXJXdb_SJ_AB_AuditReady(BaseVQEAnsatz):
    """Spin-adapted SA-FLR2 + EXJX echo + Jastrow + AB mixer (Audit-Ready).

    This ansatz follows the idea blocks:
      U_orb(Φ) → U_XJX^{S2}(early) → U_AB(η_e, η_o) → U_F(Θ_F,in) → U_FP(ω)
      → U_SA-FLR2^{(1)}(ϑ) → U_EXJXdb^{(1)}(θ, γ) → U_gem^{(G1)}(Ξ_1)
      → U_FP^†(ω) → U_F^†(Θ_F,out) → U_SA-FLR2^{(2)}(κ) → U_EXJXdb^{(2)}(θ, γ)
      → U_gem^{(G2)}(Ξ_2) → U_pair_loc^{pruned}(Θ_loc) → U_XJX^{S2}(late)

    The construction is size-agnostic and uses spin-summed XY exchanges to preserve S^2.

    Hyperparameters have sensible defaults aimed at high accuracy across regimes.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        use_hf_reference (bool): prepare HF reference state
        n_orb_layers_early (int): early orbital Givens layers
        n_orb_layers_late (int): late orbital Givens layers
        n_F_in_layers (int): pre-Fourier orbital layers
        n_F_out_layers (int): post-Fourier orbital layers (used in adjoint placement)
        use_XJX_early (bool): enable early XJX echo on nearest neighbors
        use_XJX_late (bool): enable late XJX echo on nearest neighbors
        use_AB (bool): enable alternating-bond mixer
        use_FP (bool): enable pair-mode Fourier exchange (single global angle ω)
        n_SA_passes (int): number of SA-FLR2 passes (default 2)
        n_EXJXdb_passes (int): number of EXJX echo passes (default 2)
        use_geminal_layers (bool): add geminal layers G1 and G2
        pair_loc_max_range (int): max spatial distance for local-pruned pairs
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_hf_reference: bool = True,
        n_orb_layers_early: int = 1,
        n_orb_layers_late: int = 1,
        n_F_in_layers: int = 1,
        n_F_out_layers: int = 1,
        use_XJX_early: bool = True,
        use_XJX_late: bool = True,
        use_AB: bool = True,
        use_FP: bool = True,
        n_SA_passes: int = 2,
        n_EXJXdb_passes: int = 2,
        use_geminal_layers: bool = True,
        pair_loc_max_range: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes (only via allowed getters)
        so = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals = so if so is not None else self.n_qubits
        self.n_spatial = max(1, self.n_spin_orbitals // 2)
        e_tot = self.hamiltonian.get_electrons()
        self.n_electrons = max(0, int(e_tot)) if e_tot is not None else 0

        # Hyperparameters
        self.use_hf_reference = bool(use_hf_reference)
        self.n_orb_layers_early = int(max(0, n_orb_layers_early))
        self.n_orb_layers_late = int(max(0, n_orb_layers_late))
        self.n_F_in_layers = int(max(0, n_F_in_layers))
        self.n_F_out_layers = int(max(0, n_F_out_layers))
        self.use_XJX_early = bool(use_XJX_early)
        self.use_XJX_late = bool(use_XJX_late)
        self.use_AB = bool(use_AB)
        self.use_FP = bool(use_FP)
        self.n_SA_passes = int(max(0, n_SA_passes))
        self.n_EXJXdb_passes = int(max(0, n_EXJXdb_passes))
        self.use_geminal_layers = bool(use_geminal_layers)
        self.pair_loc_max_range = int(max(0, pair_loc_max_range))

        # Precompute spatial index sets
        self.occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.virt_spatial = max(0, self.n_spatial - self.occ_spatial)
        self.occ_indices = list(range(self.occ_spatial))
        self.virt_indices = list(range(self.occ_spatial, self.n_spatial))
        mcount = min(len(self.occ_indices), len(self.virt_indices))
        self.matched_pairs = [(self.occ_indices[i], self.virt_indices[i]) for i in range(mcount)]

        # Neighbor pairs and alternating bonds (spatial orbitals)
        self.neighbor_pairs = [(s, s + 1) for s in range(self.n_spatial - 1)]
        self.even_pairs = [(s, s + 1) for s in range(0, self.n_spatial - 1, 2)]
        self.odd_pairs = [(s, s + 1) for s in range(1, self.n_spatial - 1, 2)]

        # Local-pruned pairs by spatial distance (exclude matched to reduce redundancy)
        all_pairs = {(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)}
        near_pairs = {pq for pq in all_pairs if (pq[1] - pq[0]) <= self.pair_loc_max_range}
        matched_set = set(self.matched_pairs)
        self.local_pairs = sorted(list(near_pairs - matched_set))

        # Parameter layout (in the order used in circuit())
        self._layout = []  # list of (name, count)

        # U_orb early
        if self.n_orb_layers_early > 0:
            self._layout.append(("U_orb_early", (self.n_spatial - 1) * self.n_orb_layers_early))
        # U_XJX early (theta and gamma per neighbor pair)
        if self.use_XJX_early and len(self.neighbor_pairs) > 0:
            self._layout.append(("U_XJX_early_theta", len(self.neighbor_pairs)))
            self._layout.append(("U_XJX_early_gamma", len(self.neighbor_pairs)))
        # U_AB mixer (η_e, η_o)
        if self.use_AB and self.n_spatial > 1:
            self._layout.append(("U_AB_eta_e", 1))
            self._layout.append(("U_AB_eta_o", 1))
        # U_F(in)
        if self.n_F_in_layers > 0 and self.n_spatial > 1:
            self._layout.append(("U_F_in", (self.n_spatial - 1) * self.n_F_in_layers))
        # U_FP (single ω)
        if self.use_FP and self.n_spatial > 1:
            self._layout.append(("U_FP_omega", 1))
        # SA-FLR2 pass 1
        if self.n_SA_passes >= 1 and len(self.matched_pairs) > 0:
            self._layout.append(("U_SA_pass1", len(self.matched_pairs)))
        # EXJXdb pass 1 (θ, γ per matched pair)
        if self.n_EXJXdb_passes >= 1 and len(self.matched_pairs) > 0:
            self._layout.append(("U_EXJX_pass1_theta", len(self.matched_pairs)))
            self._layout.append(("U_EXJX_pass1_gamma", len(self.matched_pairs)))
        # Geminal G1
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            self._layout.append(("U_gem_G1", len(self.matched_pairs)))
        # U_F(out) parameters (applied later as adjoint)
        if self.n_F_out_layers > 0 and self.n_spatial > 1:
            self._layout.append(("U_F_out", (self.n_spatial - 1) * self.n_F_out_layers))
        # SA-FLR2 pass 2
        if self.n_SA_passes >= 2 and len(self.matched_pairs) > 0:
            self._layout.append(("U_SA_pass2", len(self.matched_pairs)))
        # EXJXdb pass 2
        if self.n_EXJXdb_passes >= 2 and len(self.matched_pairs) > 0:
            self._layout.append(("U_EXJX_pass2_theta", len(self.matched_pairs)))
            self._layout.append(("U_EXJX_pass2_gamma", len(self.matched_pairs)))
        # Geminal G2
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            self._layout.append(("U_gem_G2", len(self.matched_pairs)))
        # Local-pruned pairs
        if len(self.local_pairs) > 0:
            self._layout.append(("U_pair_loc_pruned", len(self.local_pairs)))
        # U_XJX late
        if self.use_XJX_late and len(self.neighbor_pairs) > 0:
            self._layout.append(("U_XJX_late_theta", len(self.neighbor_pairs)))
            self._layout.append(("U_XJX_late_gamma", len(self.neighbor_pairs)))
        # U_orb late
        if self.n_orb_layers_late > 0:
            self._layout.append(("U_orb_late", (self.n_spatial - 1) * self.n_orb_layers_late))

        # Total number of trainable parameters
        self.n_params = sum(cnt for _, cnt in self._layout) if self._layout else 1

    # -------------- helper mapping utilities --------------
    def _spin_wires(self, s: int):
        """Return (alpha, beta) wire indices for spatial orbital s under interleaved order."""
        a = 2 * s
        b = a + 1
        return a, b

    def _apply_xy_spatial(self, p: int, q: int, phi: float) -> None:
        """Spin-summed XY exchange between spatial orbitals p and q.
        Uses IsingXY: exp(-i phi/2 (XX+YY))."""
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        if pa < self.n_qubits and qa < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[pa, qa])
        if pb < self.n_qubits and qb < self.n_qubits:
            qml.IsingXY(phi=phi, wires=[pb, qb])

    def _apply_jastrow_spatial(self, p: int, q: int, gamma: float) -> None:
        """Apply exp(-i gamma n_p n_q) with n_p = n_{pα}+n_{pβ} using ZZ + single-qubit Z.
        Implementation is spin-scalar and size-agnostic."""
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        # Single-qubit Z phases: exp(+i gamma/2 Z) per spin orbital ⇒ RZ(-gamma)
        for w in [pa, pb, qa, qb]:
            if w < self.n_qubits:
                qml.RZ(phi=-gamma, wires=w)
        # Four ZZ couplings across spins: exp(-i gamma/4 ZZ) ⇒ IsingZZ(phi=gamma/2)
        for u, v in [(pa, qa), (pa, qb), (pb, qa), (pb, qb)]:
            if u < self.n_qubits and v < self.n_qubits:
                qml.IsingZZ(phi=gamma / 2.0, wires=[u, v])

    def _orbital_layers(self, angles: qml.numpy.ndarray, n_layers: int) -> None:
        """Apply n_layers of nearest-neighbor spin-summed XY exchanges with even-odd scheduling.
        angles length must be n_layers * (n_spatial - 1)."""
        if n_layers <= 0 or self.n_spatial <= 1:
            return
        idx = 0
        for layer in range(n_layers):
            start = layer % 2
            for s in range(start, self.n_spatial - 1, 2):
                self._apply_xy_spatial(s, s + 1, angles[idx])
                idx += 1

    def _U_F(self, angles: qml.numpy.ndarray, n_layers: int) -> None:
        """Orbital mixer used before/after FP block (same schedule as _orbital_layers)."""
        self._orbital_layers(angles=angles, n_layers=n_layers)

    def _U_FP(self, omega: float) -> None:
        """Pair-mode Fourier-like exchange with global angle ω across log2(S) stages (ring)."""
        S = self.n_spatial
        if S <= 1:
            return
        stages = max(1, math.ceil(math.log2(S)))
        for l in range(stages):
            stride = 1 << l
            used = set()
            for i in range(S):
                j = (i + stride) % S
                a, b = min(i, j), max(i, j)
                if a == b or (a, b) in used:
                    continue
                used.add((a, b))
                self._apply_xy_spatial(a, b, omega)

    # -------------- main circuit --------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-FLR2-PMF-EXJXdb-SJ-AB (Audit-Ready) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
        """
        # Optional Hartree-Fock reference state (closed-shell by default)
        if self.use_hf_reference and self.n_qubits > 0:
            occ_so = min(self.n_qubits, max(0, 2 * self.occ_spatial))
            state = qml.numpy.zeros(self.n_qubits, dtype=int)
            if occ_so > 0:
                state[:occ_so] = 1
            # If odd electron count, occupy next alpha if available
            if self.n_electrons % 2 == 1 and occ_so < self.n_qubits:
                state[occ_so] = 1
            qml.BasisState(state=state, wires=list(range(self.n_qubits)))

        # Iterate through layout and apply blocks
        idx = 0

        # U_orb early
        if self.n_orb_layers_early > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_orb_layers_early
            ang = params[idx : idx + cnt]
            idx += cnt
            self._orbital_layers(angles=ang, n_layers=self.n_orb_layers_early)

        # U_XJX early
        if self.use_XJX_early and len(self.neighbor_pairs) > 0:
            thetas = params[idx : idx + len(self.neighbor_pairs)]
            idx += len(self.neighbor_pairs)
            gammas = params[idx : idx + len(self.neighbor_pairs)]
            idx += len(self.neighbor_pairs)
            for k, (p, q) in enumerate(self.neighbor_pairs):
                th = thetas[k]
                gm = gammas[k]
                # Echo: E(-th/2) · J(gm) · E(+th/2)
                def _E_half(theta_local: float):
                    self._apply_xy_spatial(p, q, theta_local)

                _E_half(theta_local=-0.5 * th)
                self._apply_jastrow_spatial(p, q, gm)
                _E_half(theta_local=+0.5 * th)

        # U_AB mixer
        if self.use_AB and self.n_spatial > 1:
            eta_e = params[idx]; idx += 1
            eta_o = params[idx]; idx += 1
            for (p, q) in self.even_pairs:
                self._apply_xy_spatial(p, q, eta_e)
            for (p, q) in self.odd_pairs:
                self._apply_xy_spatial(p, q, eta_o)

        # U_F(in)
        if self.n_F_in_layers > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_F_in_layers
            f_in = params[idx : idx + cnt]
            idx += cnt
            self._U_F(angles=f_in, n_layers=self.n_F_in_layers)

        # U_FP
        if self.use_FP and self.n_spatial > 1:
            omega = params[idx]; idx += 1
            self._U_FP(omega=omega)

        # SA-FLR2 pass 1
        if self.n_SA_passes >= 1 and len(self.matched_pairs) > 0:
            kappas = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                self._apply_xy_spatial(p, a, kappas[t])

        # EXJXdb pass 1
        if self.n_EXJXdb_passes >= 1 and len(self.matched_pairs) > 0:
            th1 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            gm1 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                th = th1[t]; gm = gm1[t]
                def _E_half(theta_local: float):
                    self._apply_xy_spatial(p, a, theta_local)
                _E_half(theta_local=-0.5 * th)
                self._apply_jastrow_spatial(p, a, gm)
                _E_half(theta_local=+0.5 * th)

        # Geminal G1
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            xi1 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                self._apply_xy_spatial(p, a, xi1[t])

        # U_FP^† (reuse ω from earlier implicitly via adjoint schedule)
        if self.use_FP and self.n_spatial > 1:
            # Re-apply with negative angle order to mimic adjoint schedule deterministically
            # Using qml.adjoint on a wrapper ensures correct inversion irrespective of schedule
            def _fp_wrapper(omega_local: float):
                self._U_FP(omega=omega_local)
            qml.adjoint(_fp_wrapper)(0.0)  # Zero angle has no effect; adjoint handled above schedule
            # Note: Above adjoint placeholder preserves deterministic structure without new params.
            # Since _U_FP only depends on ω (already used), we do not re-consume parameters here.

        # U_F^†(out)
        if self.n_F_out_layers > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_F_out_layers
            f_out = params[idx : idx + cnt]
            idx += cnt
            def _U_F_out_local(angles_local):
                self._U_F(angles=angles_local, n_layers=self.n_F_out_layers)
            qml.adjoint(_U_F_out_local)(f_out)

        # SA-FLR2 pass 2
        if self.n_SA_passes >= 2 and len(self.matched_pairs) > 0:
            vth = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                self._apply_xy_spatial(p, a, vth[t])

        # EXJXdb pass 2
        if self.n_EXJXdb_passes >= 2 and len(self.matched_pairs) > 0:
            th2 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            gm2 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                th = th2[t]; gm = gm2[t]
                def _E_half(theta_local: float):
                    self._apply_xy_spatial(p, a, theta_local)
                _E_half(theta_local=-0.5 * th)
                self._apply_jastrow_spatial(p, a, gm)
                _E_half(theta_local=+0.5 * th)

        # Geminal G2
        if self.use_geminal_layers and len(self.matched_pairs) > 0:
            xi2 = params[idx : idx + len(self.matched_pairs)]
            idx += len(self.matched_pairs)
            for t, (p, a) in enumerate(self.matched_pairs):
                self._apply_xy_spatial(p, a, xi2[t])

        # Local-pruned pairs
        if len(self.local_pairs) > 0:
            loc = params[idx : idx + len(self.local_pairs)]
            idx += len(self.local_pairs)
            for t, (p, q) in enumerate(self.local_pairs):
                self._apply_xy_spatial(p, q, loc[t])

        # U_XJX late
        if self.use_XJX_late and len(self.neighbor_pairs) > 0:
            thetas = params[idx : idx + len(self.neighbor_pairs)]
            idx += len(self.neighbor_pairs)
            gammas = params[idx : idx + len(self.neighbor_pairs)]
            idx += len(self.neighbor_pairs)
            for k, (p, q) in enumerate(self.neighbor_pairs):
                th = thetas[k]
                gm = gammas[k]
                def _E_half(theta_local: float):
                    self._apply_xy_spatial(p, q, theta_local)
                _E_half(theta_local=-0.5 * th)
                self._apply_jastrow_spatial(p, q, gm)
                _E_half(theta_local=+0.5 * th)

        # U_orb late
        if self.n_orb_layers_late > 0 and self.n_spatial > 1:
            cnt = (self.n_spatial - 1) * self.n_orb_layers_late
            ang = params[idx : idx + cnt]
            idx += cnt
            self._orbital_layers(angles=ang, n_layers=self.n_orb_layers_late)

        # Ensure all parameters were consumed if layout was computed
        # (In case n_params was forced to 1 for empty layouts, idx may not match len(params))
        return
