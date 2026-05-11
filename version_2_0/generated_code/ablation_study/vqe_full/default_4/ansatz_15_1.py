from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from itertools import combinations
import numpy as np


class S2UG1J_MDSeed_Rank1UG2_VSym_SectorizedDepth(BaseVQEAnsatz):
    """S2-UG1-J + MD-Seed + Rank-1(staged) UG2 + V_sym(LR,auto-fallback) + Sectorized S2-safe Depth.

    Scalable, spin-summed, particle-number conserving ansatz.
    The design follows:
      - HF reference -> MD singlet seed (pairwise spin-summed singles + intra-orbital ZZ)
      - UG1: spin-tied universal Givens mesh (all spatial pairs, alpha/beta tied)
      - Jastrow: spin-summed ZZ with two distance bins (short |p-q|=1, long |p-q|>=2)
      - Rank-1 UG2 micro-layer on HOMO-LUMO with staged activation factor alpha_rank
      - V_sym (low-rank compressed, auto-fallback surrogate): Strang-like A/2, B, A/2 per bin
      - Sectorized S2-safe depth: even/odd nearest-neighbour spin-summed layers (optional)

    Notes:
      - Only trainable parameters are the entries of `params` in `circuit`.
      - All hyperparameters have defaults and can be adjusted in __init__.
      - The ansatz avoids any measurement ops; it only prepares the state.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        spin_order: str = "alpha_beta",  # "alpha_beta" (alpha first half, beta second) or "interleaved"
        enable_jastrow: bool = True,
        enable_rank1: bool = True,
        enable_vsym: bool = True,
        enable_sector_depth: bool = True,
        n_sectors: int = 1,
        low_rank_per_bin: int | None = None,  # number of LR pairs per bin in V_sym; None -> min(3, n_spatial-1)
        ramp_steps: int = 20,  # staged rank-1 ramp steps
        alpha_rank_target: float = 0.8,  # target multiplicative factor for rank-1 micro-layer
        current_ramp_step: int | None = None,  # None -> ramp_steps (fully ramped by default)
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (strictly via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orbs_active = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin_orbs_active, int) or n_spin_orbs_active <= 0:
            n_spin_orbs_active = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin_orbs_active, int) or n_spin_orbs_active <= 0:
            n_spin_orbs_active = self.n_qubits
        # Enforce consistency in practice
        self.n_qubits = int(self.n_qubits)
        n_spin = int(n_spin_orbs_active)
        if n_spin != self.n_qubits:
            # prefer the device-relevant wire count
            n_spin = self.n_qubits

        self.n_spatial: int = max(1, n_spin // 2)
        self.spin_order: str = spin_order if spin_order in ("alpha_beta", "interleaved") else "alpha_beta"

        # Electron counts
        n_e_act = self.hamiltonian.get_active_electrons()
        if not isinstance(n_e_act, int) or n_e_act <= 0:
            n_e_act = self.hamiltonian.get_electrons()
        if not isinstance(n_e_act, int) or n_e_act < 0:
            n_e_act = 0
        self.n_electrons: int = int(min(self.n_qubits, n_e_act))
        # closed-shell nominal occupancy
        self.n_occ_spatial: int = int(min(self.n_spatial, max(0, self.n_electrons // 2)))

        # Hyper-parameters and toggles
        self.enable_jastrow: bool = bool(enable_jastrow)
        self.enable_rank1: bool = bool(enable_rank1)
        self.enable_vsym: bool = bool(enable_vsym)
        self.enable_sector_depth: bool = bool(enable_sector_depth and self.n_spatial >= 2 and n_sectors > 0)
        self.n_sectors: int = int(max(0, n_sectors))

        # Rank-1 staged activation
        self.ramp_steps: int = int(max(1, ramp_steps))
        self.alpha_rank_target: float = float(max(0.0, min(1.0, alpha_rank_target)))
        if current_ramp_step is None:
            current_ramp_step = self.ramp_steps
        self.current_ramp_step: int = int(max(0, current_ramp_step))
        self.alpha_rank: float = (min(self.current_ramp_step, self.ramp_steps) / float(self.ramp_steps)) * self.alpha_rank_target

        # Distance bins
        self._pairs_all = self._build_all_pairs()
        self._pairs_short, self._pairs_long = self._bin_pairs_by_distance(self._pairs_all)

        # MD seed pairs (i -> a mapping across HOMO->LUMO corridor)
        self._seed_pairs = self._build_md_seed_pairs(self.n_occ_spatial, self.n_spatial)

        # Rank-1 pair: HOMO-LUMO if available
        self._rank1_pair = None
        if self.n_spatial >= 2 and self.n_occ_spatial >= 1 and self.n_occ_spatial < self.n_spatial:
            self._rank1_pair = (self.n_occ_spatial - 1, self.n_occ_spatial)

        # Low-rank selection per bin for V_sym
        if low_rank_per_bin is None:
            lr_default = max(0, min(3, self.n_spatial - 1))
        else:
            lr_default = max(0, int(low_rank_per_bin))
        self._lr_pairs_short = self._pairs_short[: min(lr_default, len(self._pairs_short))]
        self._lr_pairs_long = self._pairs_long[: min(lr_default, len(self._pairs_long))]

        # Sectorized nearest-neighbour pattern (even/odd)
        self._sector_even_pairs = [(2 * k, 2 * k + 1) for k in range(self.n_spatial // 2) if 2 * k + 1 < self.n_spatial]
        self._sector_odd_pairs = [(2 * k + 1, 2 * k + 2) for k in range((self.n_spatial - 1) // 2) if 2 * k + 2 < self.n_spatial]

        # Parameter counting
        n_seed = len(self._seed_pairs)
        seed_params = 2 * n_seed  # theta_seed and phi_seed per pair
        ug1_params = len(self._pairs_all)

        jastrow_bins = 0
        if self.enable_jastrow and self.n_spatial >= 2:
            if len(self._pairs_short) > 0:
                jastrow_bins += 1
            if len(self._pairs_long) > 0:
                jastrow_bins += 1
        jastrow_params = jastrow_bins  # one parameter per occupied bin

        rank1_params = 1 if (self.enable_rank1 and self._rank1_pair is not None) else 0

        vsym_params = 0
        if self.enable_vsym and self.n_spatial >= 2:
            # per existing bin: gamma (A/2) and beta (B)
            if len(self._lr_pairs_short) > 0:
                vsym_params += 2
            if len(self._lr_pairs_long) > 0:
                vsym_params += 2

        sector_params = 0
        if self.enable_sector_depth and self.n_spatial >= 2 and self.n_sectors > 0:
            sector_params = 2 * self.n_sectors  # even and odd per sector layer

        self.n_params = seed_params + ug1_params + jastrow_params + rank1_params + vsym_params + sector_params

    # ------------------------ helpers ------------------------
    def _alpha_wire(self, p: int) -> int:
        if self.spin_order == "alpha_beta":
            return p
        # interleaved
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        if self.spin_order == "alpha_beta":
            return p + self.n_spatial
        # interleaved
        return 2 * p + 1

    def _build_all_pairs(self):
        if self.n_spatial < 2:
            return []
        return [(p, q) for p, q in combinations(range(self.n_spatial), 2)]

    def _bin_pairs_by_distance(self, pairs):
        short = []
        long = []
        for p, q in pairs:
            if abs(p - q) == 1:
                short.append((p, q))
            else:
                long.append((p, q))
        # simple stable ordering
        return short, long

    def _build_md_seed_pairs(self, n_occ: int, n_spa: int):
        n_virt = max(0, n_spa - n_occ)
        n_pairs = min(n_occ, n_virt)
        pairs = []
        for k in range(n_pairs):
            i = k
            a = n_occ + k
            if i < a and a < n_spa:
                pairs.append((i, a))
        return pairs

    def _apply_spin_summed_single(self, angle: qml.numpy.ndarray | float, p: int, q: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        qml.SingleExcitation(phi=angle, wires=[wa, wb])
        wa = self._beta_wire(p)
        wb = self._beta_wire(q)
        qml.SingleExcitation(phi=angle, wires=[wa, wb])

    def _apply_same_spin_zz(self, phi: qml.numpy.ndarray | float, p: int, q: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._alpha_wire(q)
        qml.IsingZZ(phi=phi, wires=[wa, wb])
        wa = self._beta_wire(p)
        wb = self._beta_wire(q)
        qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _apply_intra_orbital_zz(self, phi: qml.numpy.ndarray | float, p: int) -> None:
        wa = self._alpha_wire(p)
        wb = self._beta_wire(p)
        qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _prepare_hf(self) -> None:
        # Build HF bitstring assuming closed-shell where possible
        bits = np.zeros((self.n_qubits,), dtype=int)
        n_fill_spatial = self.n_occ_spatial
        if self.spin_order == "alpha_beta":
            # fill alpha then beta
            for s in range(n_fill_spatial):
                bits[s] = 1
            for s in range(n_fill_spatial):
                idx = self.n_spatial + s
                if idx < self.n_qubits:
                    bits[idx] = 1
            # odd electron (if any) goes to next alpha
            remainder = self.n_electrons - 2 * n_fill_spatial
            if remainder == 1 and 2 * n_fill_spatial < self.n_qubits:
                bits[2 * n_fill_spatial] = 1
        else:
            # interleaved alpha/beta per spatial
            for s in range(n_fill_spatial):
                a = 2 * s
                b = 2 * s + 1
                if a < self.n_qubits:
                    bits[a] = 1
                if b < self.n_qubits:
                    bits[b] = 1
            remainder = self.n_electrons - 2 * n_fill_spatial
            if remainder == 1:
                idx = 2 * n_fill_spatial
                if idx < self.n_qubits:
                    bits[idx] = 1
        qml.BasisState(state=bits, wires=range(self.n_qubits))

    def set_rank_ramp_step(self, t: int) -> None:
        # Optional external hook to update the staged activation
        t = int(max(0, t))
        self.current_ramp_step = t
        self.alpha_rank = (min(self.current_ramp_step, self.ramp_steps) / float(self.ramp_steps)) * self.alpha_rank_target

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-safe ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
        """
        # 0) HF reference
        self._prepare_hf()

        pidx = 0

        # 1) MD singlet seed: for each (i,a): spin-summed SingleExcitation(theta) + intra-orbital ZZ(phi) on i and a
        for (i, a) in self._seed_pairs:
            theta_e = params[pidx]
            pidx += 1
            self._apply_spin_summed_single(angle=theta_e, p=i, q=a)
            phi_e = params[pidx]
            pidx += 1
            self._apply_intra_orbital_zz(phi=phi_e, p=i)
            self._apply_intra_orbital_zz(phi=phi_e, p=a)

        # 2) UG1: universal spin-summed mesh over all spatial pairs
        for (p, q) in self._pairs_all:
            ang = params[pidx]
            pidx += 1
            self._apply_spin_summed_single(angle=ang, p=p, q=q)

        # 3) Jastrow (spin-summed ZZ) with distance bins
        if self.enable_jastrow and self.n_spatial >= 2:
            if len(self._pairs_short) > 0:
                lam_sr = params[pidx]
                pidx += 1
                for (p, q) in self._pairs_short:
                    self._apply_same_spin_zz(phi=lam_sr, p=p, q=q)
            if len(self._pairs_long) > 0:
                lam_lr = params[pidx]
                pidx += 1
                for (p, q) in self._pairs_long:
                    self._apply_same_spin_zz(phi=lam_lr, p=p, q=q)

        # 4) Rank-1 micro-layer (staged): HOMO-LUMO spin-summed SingleExcitation with multiplicative alpha_rank
        if self.enable_rank1 and self._rank1_pair is not None:
            vartheta = params[pidx]
            pidx += 1
            eff = self.alpha_rank * vartheta
            self._apply_spin_summed_single(angle=eff, p=self._rank1_pair[0], q=self._rank1_pair[1])

        # 5) V_sym (LR, auto-fallback surrogate): Strang A/2 -> B -> A/2 per existing bin on low-rank pairs
        if self.enable_vsym and self.n_spatial >= 2:
            # short bin
            if len(self._lr_pairs_short) > 0:
                gamma_sr = params[pidx]
                pidx += 1
                beta_sr = params[pidx]
                pidx += 1
                half = 0.5 * gamma_sr
                for (p, q) in self._lr_pairs_short:
                    self._apply_spin_summed_single(angle=half, p=p, q=q)
                for (p, q) in self._pairs_short:
                    self._apply_same_spin_zz(phi=beta_sr, p=p, q=q)
                for (p, q) in self._lr_pairs_short:
                    self._apply_spin_summed_single(angle=half, p=p, q=q)
            # long bin
            if len(self._lr_pairs_long) > 0:
                gamma_lr = params[pidx]
                pidx += 1
                beta_lr = params[pidx]
                pidx += 1
                half = 0.5 * gamma_lr
                for (p, q) in self._lr_pairs_long:
                    self._apply_spin_summed_single(angle=half, p=p, q=q)
                for (p, q) in self._pairs_long:
                    self._apply_same_spin_zz(phi=beta_lr, p=p, q=q)
                for (p, q) in self._lr_pairs_long:
                    self._apply_spin_summed_single(angle=half, p=p, q=q)

        # 6) Sectorized S2-safe depth (optional): even and odd nearest-neighbour sublayers per sector
        if self.enable_sector_depth and self.n_spatial >= 2 and self.n_sectors > 0:
            for _ in range(self.n_sectors):
                if len(self._sector_even_pairs) > 0:
                    th_even = params[pidx]
                    pidx += 1
                    for (p, q) in self._sector_even_pairs:
                        self._apply_spin_summed_single(angle=th_even, p=p, q=q)
                if len(self._sector_odd_pairs) > 0:
                    th_odd = params[pidx]
                    pidx += 1
                    for (p, q) in self._sector_odd_pairs:
                        self._apply_spin_summed_single(angle=th_odd, p=p, q=q)

        # Ensure we've consumed the declared number of parameters in typical cases
        # (No measurement operations are included.)
        return
