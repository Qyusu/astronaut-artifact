from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
from math import ceil, log2, exp


class SPQE_GJ_FF2S_v3(BaseVQEAnsatz):
    """SPQE-GJ-FF2S-v3: Two-pass Fourier-embedded low-rank exchanges with localized corrections.

    Circuit structure (rightmost acts first on |HF>):
      U_XJX^(late) · U_gem · U_pair_loc^pruned · [ U_F^† · U_RZ^(2) · ∏_g exp(-i κ_g τ_g^(2)/2) · U_RZ^(2)^† · U_F ]
                                              · [ U_F^† · U_RZ^(1) · ∏_g exp(-i ϑ_g τ_g^(1)/2) · U_RZ^(1)^† · U_F ]
                                              · U_XJX^(early) · U_orb · |HF>

    Design highlights:
      - Spin-adapted exchanges (apply on α and β for each spatial pair).
      - Two-pass shared-Fourier embedding with optional independent pass-2 angles.
      - Localized per-pass RZ corrections around the HOMO–LUMO boundary.
      - Low-rank channel exchanges grouped by spatial distance r with per-edge scaling s = exp(-s_decay * r) and optional alternating sign.
      - Intra-space geminal mixing (occupied block and virtual block) and early/late exchange layers.

    All hyperparameters have robust defaults and the ansatz scales automatically with the Hamiltonian size.

    Args:
        device: execution device wrapper (not directly used here).
        hamiltonian: MolecularHamiltonian (accessed via allowed getters only).
        d_orb (int, optional): depth of spin-adapted nearest-neighbor orbital rotations. Default 1.
        use_fourier (bool, optional): include Fourier embedding U_F. Default True.
        fourier_share_spins (bool, optional): share angles across α/β in Fourier. Default True.
        fourier_share_passes (bool, optional): share Fourier angles between the two passes. Default True.
        r_cap (int, optional): maximum number of channel distances retained across both passes. Default 8.
        s_decay (float, optional): per-edge exponential scaling in channels by distance. Default 0.7.
        alt_sign (bool, optional): alternate sign by parity of (p+a) for channel edges. Default True.
        d_gem (int, optional): depth of intra-space geminal mixing bricks. Default 1.
        k_loc (int, optional): max number of nearest virtual partners per occupied for localized corrections. Default 3.
        prune_tau (float, optional): pruning threshold for localized edges (proxy on distance). Default 0.85.
        enable_local_rz (bool, optional): enable localized per-pass RZ corrections. Default True.
        loc_rz_fraction (float, optional): fraction of spatial orbitals to target with localized RZ (centered at HOMO–LUMO). Default 0.5.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_orb: int = 1,
        use_fourier: bool = True,
        fourier_share_spins: bool = True,
        fourier_share_passes: bool = True,
        r_cap: int = 8,
        s_decay: float = 0.7,
        alt_sign: bool = True,
        d_gem: int = 1,
        k_loc: int = 3,
        prune_tau: float = 0.85,
        enable_local_rz: bool = True,
        loc_rz_fraction: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System shape (strictly via allowed getters)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_active_spin_orbitals()
        n_elec = self.hamiltonian.get_active_electrons()
        if not n_spin_orb:
            n_spin_orb = self.n_qubits
        if not n_elec:
            n_elec = min(self.n_qubits, 0)

        # Spatial orbitals and occupancy (interleaved spins assumed)
        self.n_sigma = max(n_spin_orb // 2, 0)
        self.n_occ_per_spin = max(min(self.n_sigma, n_elec // 2), 0)
        self.virt_start = self.n_occ_per_spin

        # Hyperparameters
        self.d_orb = max(int(d_orb), 0)
        self.use_fourier = bool(use_fourier)
        self.fourier_share_spins = bool(fourier_share_spins)
        self.fourier_share_passes = bool(fourier_share_passes)
        self.r_cap = max(int(r_cap), 0)
        self.s_decay = float(s_decay)
        self.alt_sign = bool(alt_sign)
        self.d_gem = max(int(d_gem), 0)
        self.k_loc = max(int(k_loc), 0)
        self.prune_tau = float(prune_tau)
        self.enable_local_rz = bool(enable_local_rz)
        self.loc_rz_fraction = float(loc_rz_fraction)

        # Wire mappers (interleaved α/β)
        def a_wire(p: int) -> int:
            w = 2 * p
            return w if w < self.n_qubits else -1

        def b_wire(p: int) -> int:
            w = 2 * p + 1
            return w if w < self.n_qubits else -1

        self.a_wire = a_wire
        self.b_wire = b_wire

        # Precompute topology and selections
        self._build_pairs_and_channels()
        self._build_fourier_pattern()
        self._build_local_rz_sets()

        # Parameter bookkeeping
        self._build_param_slices()

    # ---------- topology builders ----------
    def _build_pairs_and_channels(self) -> None:
        # NN spatial pairs over the full chain (for exchange and orbital layers)
        self.nn_pairs_full = [(p, p + 1) for p in range(max(self.n_sigma - 1, 0))]

        # Intra-space NN pairs
        m = self.n_occ_per_spin
        self.occ_nn_pairs = [(p, p + 1) for p in range(max(m - 1, 0))]
        self.virt_nn_pairs = [(p, p + 1) for p in range(self.virt_start, max(self.n_sigma - 1, self.virt_start))]

        # Channel edges by spatial distance r (occ -> virt: a = p + r)
        self.channel_edges = {}
        self.available_r = []
        max_r = max(self.n_sigma - 1 - self.virt_start + 0, 0)
        for r in range(1, max_r + 1):
            edges_r = []
            for p in range(self.n_occ_per_spin):
                a = p + r
                if a >= self.virt_start and a < self.n_sigma:
                    edges_r.append((p, a))
            if edges_r:
                self.channel_edges[r] = edges_r
                self.available_r.append(r)

        # Select up to r_cap distances and split into two passes (round-robin)
        r_list = self.available_r[: self.r_cap] if self.r_cap > 0 else self.available_r
        self.pass1_r = r_list[::2]
        self.pass2_r = r_list[1::2]

        # Per-distance scaling (exp decay)
        self.scale_r = {r: float(exp(-self.s_decay * r)) for r in r_list}

        # Localized correction edges (occ -> nearest virt), pruned by proxy overlap
        self.loc_edges = []
        if self.k_loc > 0:
            for p in range(self.n_occ_per_spin):
                # candidate virtual partners up to k_loc ahead
                for d in range(1, self.k_loc + 1):
                    a = p + d
                    if a >= self.virt_start and a < self.n_sigma:
                        # proxy overlap via distance
                        proxy = float(exp(-d))
                        if proxy >= self.prune_tau:
                            self.loc_edges.append((p, a))

    def _build_fourier_pattern(self) -> None:
        # Butterfly-style long-range mixing levels across spatial orbitals
        self.fourier_levels = int(ceil(log2(self.n_sigma))) if self.n_sigma >= 2 else 0
        self.fourier_pairs_by_level = []  # list of lists of (p, q)
        for l in range(self.fourier_levels):
            stride = 2**l
            level_pairs = []
            for i in range(self.n_sigma):
                j = i + stride
                if j < self.n_sigma:
                    level_pairs.append((i, j))
            self.fourier_pairs_by_level.append(level_pairs)

    def _build_local_rz_sets(self) -> None:
        # Choose spatial indices centered at HOMO–LUMO boundary
        n_sel_spatial = max(int(round(self.loc_rz_fraction * self.n_sigma)), 0)
        half_left = n_sel_spatial // 2
        half_right = n_sel_spatial - half_left
        left_start = max(self.n_occ_per_spin - half_left, 0)
        left_end = self.n_occ_per_spin  # exclusive
        right_start = self.n_occ_per_spin
        right_end = min(self.n_occ_per_spin + half_right, self.n_sigma)
        spatial_set = list(range(left_start, left_end)) + list(range(right_start, right_end))

        # Map to actual wires (α and β for each spatial index)
        self.loc_rz_wires = []
        for p in spatial_set:
            aw, bw = self.a_wire(p), self.b_wire(p)
            if aw >= 0:
                self.loc_rz_wires.append(aw)
            if bw >= 0:
                self.loc_rz_wires.append(bw)
        # Use identical support for both passes (could be made pass-specific)
        self.loc_rz_wires_p1 = list(self.loc_rz_wires)
        self.loc_rz_wires_p2 = list(self.loc_rz_wires)

    # ---------- parameter layout ----------
    def _build_param_slices(self) -> None:
        idx = 0
        self.param_slices = {}

        # Orbital rotations (spin-adapted NN across spatial chain), depth d_orb
        orb_count = self.d_orb * max(self.n_sigma - 1, 0)
        self.param_slices["orbital"] = slice(idx, idx + orb_count)
        idx += orb_count

        # Early XJX exchange layer over NN spatial pairs
        x_early_count = max(self.n_sigma - 1, 0)
        self.param_slices["x_early"] = slice(idx, idx + x_early_count)
        idx += x_early_count

        # Fourier angles (shared across passes by default)
        if self.use_fourier and self.fourier_levels > 0:
            per_level = 1 if self.fourier_share_spins else 2
            fwd_count = self.fourier_levels * per_level
            self.param_slices["fourier_shared"] = slice(idx, idx + fwd_count)
            idx += fwd_count
            if not self.fourier_share_passes:
                self.param_slices["fourier_p2"] = slice(idx, idx + fwd_count)
                idx += fwd_count
        else:
            self.param_slices["fourier_shared"] = slice(idx, idx)
            self.param_slices["fourier_p2"] = slice(idx, idx)

        # Localized RZ per pass
        rz1_count = len(self.loc_rz_wires_p1) if self.enable_local_rz else 0
        rz2_count = len(self.loc_rz_wires_p2) if self.enable_local_rz else 0
        self.param_slices["rz_p1"] = slice(idx, idx + rz1_count)
        idx += rz1_count
        self.param_slices["rz_p2"] = slice(idx, idx + rz2_count)
        idx += rz2_count

        # Channel angles per pass
        ch1_count = len(self.pass1_r)
        ch2_count = len(self.pass2_r)
        self.param_slices["ch_p1"] = slice(idx, idx + ch1_count)
        idx += ch1_count
        self.param_slices["ch_p2"] = slice(idx, idx + ch2_count)
        idx += ch2_count

        # Localized correction edges (each has its own parameter)
        loc_count = len(self.loc_edges)
        self.param_slices["pair_loc"] = slice(idx, idx + loc_count)
        idx += loc_count

        # Intra-space geminal mixing
        gem_per_layer = max(self.n_occ_per_spin - 1, 0) + max((self.n_sigma - self.n_occ_per_spin) - 1, 0)
        gem_total = self.d_gem * gem_per_layer
        self.param_slices["gem"] = slice(idx, idx + gem_total)
        idx += gem_total

        # Late XJX layer
        x_late_count = max(self.n_sigma - 1, 0)
        self.param_slices["x_late"] = slice(idx, idx + x_late_count)
        idx += x_late_count

        self.n_params = idx

    # ---------- circuit helpers ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SPQE-GJ-FF2S-v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,), ordered per internal slices.
        """
        # Helper mappers
        def apply_spatial_single_exc(phi: float, p: int, q: int) -> None:
            ap, aq = self.a_wire(p), self.a_wire(q)
            bp, bq = self.b_wire(p), self.b_wire(q)
            if ap >= 0 and aq >= 0:
                qml.SingleExcitation(phi=phi, wires=[ap, aq])
            if bp >= 0 and bq >= 0:
                qml.SingleExcitation(phi=phi, wires=[bp, bq])

        def apply_fourier(level_angles, dagger: bool, use_p2: bool = False) -> None:
            # level_angles is a flat list/array of length = levels * (1 or 2)
            if self.fourier_levels == 0:
                return
            idx_f = 0
            for l in range(self.fourier_levels):
                if self.fourier_share_spins:
                    theta = level_angles[idx_f]
                    idx_f += 1
                    theta = -theta if dagger else theta
                    for (p, q) in self.fourier_pairs_by_level[l]:
                        apply_spatial_single_exc(theta, p, q)
                else:
                    theta_a = level_angles[idx_f]
                    theta_b = level_angles[idx_f + 1]
                    idx_f += 2
                    theta_a = -theta_a if dagger else theta_a
                    theta_b = -theta_b if dagger else theta_b
                    for (p, q) in self.fourier_pairs_by_level[l]:
                        ap, aq = self.a_wire(p), self.a_wire(q)
                        bp, bq = self.b_wire(p), self.b_wire(q)
                        if ap >= 0 and aq >= 0:
                            qml.SingleExcitation(phi=theta_a, wires=[ap, aq])
                        if bp >= 0 and bq >= 0:
                            qml.SingleExcitation(phi=theta_b, wires=[bp, bq])

        def get_slice(name: str):
            s = self.param_slices[name]
            return params[s]

        # 0) Prepare Hartree–Fock state (fill lowest n_elec spin-orbitals)
        n_elec = self.hamiltonian.get_active_electrons()
        if not n_elec:
            n_elec = 0
        bitstring = np.zeros(self.n_qubits, dtype=int)
        fill = min(n_elec, self.n_qubits)
        if fill > 0:
            bitstring[:fill] = 1
        qml.BasisState(state=bitstring, wires=range(self.n_qubits))

        # 1) U_orb: spin-adapted NN orbital rotations
        orb = get_slice("orbital")
        o = 0
        for _ in range(self.d_orb):
            for (p, q) in self.nn_pairs_full:
                if o < len(orb):
                    aw, bw = self.a_wire(p), self.b_wire(p)
                    aw2, bw2 = self.a_wire(q), self.b_wire(q)
                    if min(aw, bw, aw2, bw2) >= 0:
                        qml.OrbitalRotation(phi=orb[o], wires=[aw, bw, aw2, bw2])
                    o += 1

        # 2) Early XJX exchange layer (NN)
        x_early = get_slice("x_early")
        for k, (p, q) in enumerate(self.nn_pairs_full):
            if k < len(x_early):
                apply_spatial_single_exc(x_early[k], p, q)

        # Shared Fourier angles (and optional pass-2 independent angles)
        f_shared = get_slice("fourier_shared")
        f_p2 = get_slice("fourier_p2") if not self.fourier_share_passes else f_shared

        # -------- Pass 1 --------
        if self.use_fourier and self.fourier_levels > 0:
            apply_fourier(level_angles=f_shared, dagger=True)
        # Localized RZ (pass 1)
        rz1 = get_slice("rz_p1")
        if self.enable_local_rz and len(self.loc_rz_wires_p1) == len(rz1):
            for i, w in enumerate(self.loc_rz_wires_p1):
                qml.RZ(phi=rz1[i], wires=w)
        # Channel exchanges (pass 1)
        ch1 = get_slice("ch_p1")
        for idx_ch, r in enumerate(self.pass1_r):
            if idx_ch >= len(ch1):
                break
            theta_r = ch1[idx_ch]
            scale = self.scale_r.get(r, 1.0)
            for (p, a) in self.channel_edges.get(r, []):
                s_edge = scale
                if self.alt_sign and ((p + a) % 2):
                    s_edge *= -1.0
                ang = theta_r * s_edge
                ap, aa = self.a_wire(p), self.a_wire(a)
                bp, ba = self.b_wire(p), self.b_wire(a)
                if ap >= 0 and aa >= 0:
                    qml.SingleExcitation(phi=ang, wires=[ap, aa])
                if bp >= 0 and ba >= 0:
                    qml.SingleExcitation(phi=ang, wires=[bp, ba])
        # Undo localized RZ (pass 1)
        if self.enable_local_rz and len(self.loc_rz_wires_p1) == len(rz1):
            for i, w in enumerate(self.loc_rz_wires_p1):
                qml.RZ(phi=-rz1[i], wires=w)
        if self.use_fourier and self.fourier_levels > 0:
            apply_fourier(level_angles=f_shared, dagger=False)

        # -------- Pass 2 --------
        if self.use_fourier and self.fourier_levels > 0:
            apply_fourier(level_angles=f_p2, dagger=True, use_p2=(not self.fourier_share_passes))
        # Localized RZ (pass 2)
        rz2 = get_slice("rz_p2")
        if self.enable_local_rz and len(self.loc_rz_wires_p2) == len(rz2):
            for i, w in enumerate(self.loc_rz_wires_p2):
                qml.RZ(phi=rz2[i], wires=w)
        # Channel exchanges (pass 2)
        ch2 = get_slice("ch_p2")
        for idx_ch, r in enumerate(self.pass2_r):
            if idx_ch >= len(ch2):
                break
            theta_r = ch2[idx_ch]
            scale = self.scale_r.get(r, 1.0)
            for (p, a) in self.channel_edges.get(r, []):
                s_edge = scale
                if self.alt_sign and ((p + a) % 2):
                    s_edge *= -1.0
                ang = theta_r * s_edge
                ap, aa = self.a_wire(p), self.a_wire(a)
                bp, ba = self.b_wire(p), self.b_wire(a)
                if ap >= 0 and aa >= 0:
                    qml.SingleExcitation(phi=ang, wires=[ap, aa])
                if bp >= 0 and ba >= 0:
                    qml.SingleExcitation(phi=ang, wires=[bp, ba])
        # Undo localized RZ (pass 2)
        if self.enable_local_rz and len(self.loc_rz_wires_p2) == len(rz2):
            for i, w in enumerate(self.loc_rz_wires_p2):
                qml.RZ(phi=-rz2[i], wires=w)
        if self.use_fourier and self.fourier_levels > 0:
            apply_fourier(level_angles=f_p2, dagger=False, use_p2=(not self.fourier_share_passes))

        # 3) Localized pair corrections (pruned)
        pl = get_slice("pair_loc")
        for k, (p, a) in enumerate(self.loc_edges):
            if k < len(pl):
                ang = pl[k]
                ap, aa = self.a_wire(p), self.a_wire(a)
                bp, ba = self.b_wire(p), self.b_wire(a)
                if ap >= 0 and aa >= 0:
                    qml.SingleExcitation(phi=ang, wires=[ap, aa])
                if bp >= 0 and ba >= 0:
                    qml.SingleExcitation(phi=ang, wires=[bp, ba])

        # 4) Intra-space geminal mixing (occupied then virtual), depth d_gem
        gm = get_slice("gem")
        gi = 0
        for _ in range(self.d_gem):
            for (p, q) in self.occ_nn_pairs:
                if gi < len(gm):
                    apply_spatial_single_exc(gm[gi], p, q)
                    gi += 1
            for (p, q) in self.virt_nn_pairs:
                if gi < len(gm):
                    apply_spatial_single_exc(gm[gi], p, q)
                    gi += 1

        # 5) Late XJX exchange layer
        x_late = get_slice("x_late")
        for k, (p, q) in enumerate(self.nn_pairs_full):
            if k < len(x_late):
                apply_spatial_single_exc(x_late[k], p, q)
