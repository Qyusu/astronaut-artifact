from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, log2
import numpy as np


class NPGATE_FF_SAJ_v1_2(BaseVQEAnsatz):
    """NPGATE-FF-SAJ v1.2: Resource-Aware Signed Fourier-Filtered Exchanges with Scaled Geminals and Spin-Adapted Jastrow.

    This ansatz implements the layout:
        U_orb · U_F · U_SA-FLR2(ϑ,s) · U_F† · U_pair_loc · U_gem · U_XJX^{spin-adapted} |HF>

    Notes:
    - Uses interleaved-spin wire convention (alpha on even indices, beta on odd indices).
    - Particle-number preserving exchanges are realized via commuting IsingXX + IsingYY blocks.
    - Spin-adapted Jastrow implements exp(-i γ n_p n_q) exactly using ZZ and Z rotations.
    - Default hyperparameters choose compact yet accurate settings from v1.2 guidance.

    Args:
        device: target device (not used directly here).
        hamiltonian: MolecularHamiltonian. Only get_* methods are used.
        d_orb (int, optional): depth of nearest-neighbor orbital-rotation layers. Default: 1.
        use_fourier (bool, optional): include Fourier mixing blocks U_F / U_F†. Default: True.
        fourier_share_spins (bool, optional): share Θ_F across alpha/beta spins. Default: True.
        fourier_share_adjoint (bool, optional): share Θ_F between U_F and its adjoint. Default: True.
        r_channels (int, optional): number of SA-FLR2 distance channels (1..r). Default: 6.
        s_decay (float, optional): exponential decay rate for per-edge scaling s_pa = exp(-s_decay * distance). Default: 0.7.
        alt_sign (bool, optional): alternate signs for scaled edges by parity of (p+a). Default: True.
        d_pairmix (int, optional): depth of intra-occupied and intra-virtual pair-mixing. Default: 1.
        x_layers (int, optional): number of global exchange layers in the XJX sandwich (set to 2 to match design). Default: 2.
        k_zz (int, optional): number of spatial-neighbor radii per orbital for Jastrow n_p n_q. Default: 2.
        k_pair_edges (int, optional): number of nearest virt partners per occupied for fixed U_pair_loc. Default: 3.
        pair_loc_angle (float, optional): fixed angle (radians) for U_pair_loc exchanges. Default: 0.15.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_orb: int = 1,
        use_fourier: bool = True,
        fourier_share_spins: bool = True,
        fourier_share_adjoint: bool = True,
        r_channels: int = 6,
        s_decay: float = 0.7,
        alt_sign: bool = True,
        d_pairmix: int = 1,
        x_layers: int = 2,
        k_zz: int = 2,
        k_pair_edges: int = 3,
        pair_loc_angle: float = 0.15,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_active_electrons()
        self.n_spin_orb: int = self.hamiltonian.get_active_spin_orbitals()
        if self.n_spin_orb is None or self.n_spin_orb == 0:
            # Fallback if active spin orbitals not provided
            self.n_spin_orb = self.n_qubits

        # Wire partition (interleaved spins)
        self.n_sigma: int = max(self.n_spin_orb // 2, 0)  # spatial orbitals
        self.alpha_wires = [w for w in range(0, self.n_qubits, 2)]
        self.beta_wires = [w for w in range(1, self.n_qubits, 2)]
        # Occupation per spin (closed-shell default)
        self.n_occ_per_spin: int = max(min(self.n_sigma, self.n_elec // 2), 0)
        self.virt_start: int = self.n_occ_per_spin

        # Hyperparameters
        self.d_orb: int = max(int(d_orb), 0)
        self.use_fourier: bool = bool(use_fourier)
        self.fourier_share_spins: bool = bool(fourier_share_spins)
        self.fourier_share_adjoint: bool = bool(fourier_share_adjoint)
        self.r_channels: int = max(int(r_channels), 0)
        self.s_decay: float = float(s_decay)
        self.alt_sign: bool = bool(alt_sign)
        self.d_pairmix: int = max(int(d_pairmix), 0)
        self.x_layers: int = max(int(x_layers), 0)
        self.k_zz: int = max(int(k_zz), 0)
        self.k_pair_edges: int = max(int(k_pair_edges), 0)
        self.pair_loc_angle: float = float(pair_loc_angle)

        # Precompute index maps and pair lists
        self._build_topology()

        # Parameter bookkeeping and total count
        self._build_param_slices()

    def _build_topology(self) -> None:
        # Utility mappers
        def a_wire(p: int) -> int:
            idx = 2 * p
            return idx if idx < self.n_qubits else -1

        def b_wire(p: int) -> int:
            idx = 2 * p + 1
            return idx if idx < self.n_qubits else -1

        self.a_wire = a_wire
        self.b_wire = b_wire

        # Nearest-neighbor pairs across full spatial chain
        self.nn_pairs_full = [(p, p + 1) for p in range(max(self.n_sigma - 1, 0))]

        # Jastrow spatial pairs up to k_zz radii
        self.jastrow_pairs = []  # list of (p, q)
        for p in range(self.n_sigma):
            max_d = min(self.k_zz, self.n_sigma - 1 - p)
            for d in range(1, max_d + 1):
                q = p + d
                if q < self.n_sigma:
                    self.jastrow_pairs.append((p, q))

        # Intra occupied and intra virtual nearest-neighbor pairs per layer
        m = self.n_occ_per_spin
        self.occ_nn_pairs = [(p, p + 1) for p in range(max(m - 1, 0))]
        self.virt_nn_pairs = [
            (p, p + 1) for p in range(self.virt_start, max(self.n_sigma - 1, self.virt_start))
        ]

        # Fourier pairs by levels (butterfly on linear chain)
        self.fourier_levels = int(ceil(log2(self.n_sigma))) if self.n_sigma >= 2 else 0
        self.fourier_pairs_by_level = []  # list[level] -> list[(p, q)]
        for l in range(self.fourier_levels):
            stride = 2**l
            level_pairs = []
            # linear-chain pairing: (i, i+stride)
            for i in range(self.n_sigma):
                j = i + stride
                if j < self.n_sigma:
                    level_pairs.append((i, j))
            self.fourier_pairs_by_level.append(level_pairs)

        # Fixed pair-localization edges (occ -> virt) up to k_pair_edges
        self.pair_loc_edges = []  # list of (p, a)
        for p in range(m):
            for d in range(1, self.k_pair_edges + 1):
                a = p + d
                if a >= self.virt_start and a < self.n_sigma:
                    self.pair_loc_edges.append((p, a))

        # SA-FLR2 channels: channel r uses edges (p, p+r) if in virt
        self.channels = list(range(1, self.r_channels + 1))
        self.channel_edges = {r: [] for r in self.channels}
        for r in self.channels:
            for p in range(m):
                a = p + r
                if a >= self.virt_start and a < self.n_sigma:
                    self.channel_edges[r].append((p, a))

        # s_pa scaling (distance-based, optional alternating sign)
        self.s_scale = {}
        for r in self.channels:
            base = qml.numpy.exp(-self.s_decay * r)
            self.s_scale[r] = float(base)

    def _build_param_slices(self) -> None:
        idx = 0
        self.param_slices = {}

        # XJX sandwich: layer 1 (nearest-neighbor over spatial chain)
        x_per_layer = max(self.n_sigma - 1, 0)
        self.param_slices["x1"] = slice(idx, idx + x_per_layer)
        idx += x_per_layer

        # Jastrow | n_p n_q pairs
        j_count = len(self.jastrow_pairs)
        self.param_slices["jastrow"] = slice(idx, idx + j_count)
        idx += j_count

        # XJX sandwich: layer 2
        self.param_slices["x2"] = slice(idx, idx + x_per_layer)
        idx += x_per_layer

        # Intra-subspace geminal mixing (occ and virt NN), depth d_pairmix
        pm_per_layer = max(self.n_occ_per_spin - 1, 0) + max(
            (self.n_sigma - self.n_occ_per_spin) - 1, 0
        )
        pm_total = self.d_pairmix * pm_per_layer
        self.param_slices["pairmix"] = slice(idx, idx + pm_total)
        idx += pm_total

        # Fourier angles (shared or not across spins; adjoint may reuse)
        if self.use_fourier and self.fourier_levels > 0:
            f_mult_spins = 1 if self.fourier_share_spins else 2
            fwd_count = self.fourier_levels * f_mult_spins
            self.param_slices["fourier"] = slice(idx, idx + fwd_count)
            idx += fwd_count
            if not self.fourier_share_adjoint:
                self.param_slices["fourier_dag"] = slice(idx, idx + fwd_count)
                idx += fwd_count
        else:
            self.param_slices["fourier"] = slice(idx, idx)
            self.param_slices["fourier_dag"] = slice(idx, idx)

        # SA-FLR2 geminal channels (one angle per distance channel)
        gem_count = self.r_channels
        self.param_slices["geminal"] = slice(idx, idx + gem_count)
        idx += gem_count

        # Orbital rotation layers (NN over spatial chain), depth d_orb
        orb_total = self.d_orb * max(self.n_sigma - 1, 0)
        self.param_slices["orbital"] = slice(idx, idx + orb_total)
        idx += orb_total

        self.n_params = idx

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the NPGATE-FF-SAJ v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
        """
        # Short-hands
        def apply_exchange(theta: float, p: int, q: int) -> None:
            if p < 0 or q < 0:
                return
            qml.IsingXX(phi=theta, wires=[p, q])
            qml.IsingYY(phi=theta, wires=[p, q])

        def apply_spatial_exchange(theta: float, sp_i: int, sp_j: int) -> None:
            ai, aj = self.a_wire(sp_i), self.a_wire(sp_j)
            bi, bj = self.b_wire(sp_i), self.b_wire(sp_j)
            if ai >= 0 and aj >= 0:
                apply_exchange(theta, ai, aj)
            if bi >= 0 and bj >= 0:
                apply_exchange(theta, bi, bj)

        def apply_npnp_jastrow_gamma(gamma: float, p: int, q: int) -> None:
            # Exact exp(-i γ n_p n_q) = global phase × single-Z × ZZ (all commute)
            ap, bp = self.a_wire(p), self.b_wire(p)
            aq, bq = self.a_wire(q), self.b_wire(q)
            single_rz = -gamma  # because exp(-i (-γ/2) Z) = RZ(-γ)
            for w in [ap, bp, aq, bq]:
                if w >= 0:
                    qml.RZ(phi=single_rz, wires=w)
            zz_phi = gamma / 2.0  # IsingZZ(phi) = exp(-i phi/2 ZZ), need γ/4 in exponent
            for (u, v) in [(ap, aq), (ap, bq), (bp, aq), (bp, bq)]:
                if u >= 0 and v >= 0:
                    qml.IsingZZ(phi=zz_phi, wires=[u, v])

        # Helper to consume parameter slices
        def get_slice(name: str):
            sl = self.param_slices[name]
            return params[sl]

        # 0) Prepare Hartree-Fock |HF> (fill first n_elec spin-orbitals)
        bitstring = np.zeros(self.n_qubits, dtype=int)
        occ_fill = min(self.n_elec, self.n_qubits)
        if occ_fill > 0:
            bitstring[:occ_fill] = 1
        qml.BasisState(state=bitstring, wires=range(self.n_qubits))

        # 1) U_XJX^{spin-adapted} = X layer 1 -> Jastrow -> X layer 2
        x1 = get_slice("x1")
        for k, (p, q) in enumerate(self.nn_pairs_full):
            if k < len(x1):
                apply_spatial_exchange(x1[k], p, q)

        j_params = get_slice("jastrow")
        for k, (p, q) in enumerate(self.jastrow_pairs):
            if k < len(j_params):
                apply_npnp_jastrow_gamma(j_params[k], p, q)

        x2 = get_slice("x2")
        for k, (p, q) in enumerate(self.nn_pairs_full):
            if k < len(x2):
                apply_spatial_exchange(x2[k], p, q)

        # 2) U_gem (intra-occupied and intra-virtual mixing), depth d_pairmix
        pm = get_slice("pairmix")
        pm_idx = 0
        for _ in range(self.d_pairmix):
            # occupied block
            for (p, q) in self.occ_nn_pairs:
                if pm_idx < len(pm):
                    apply_spatial_exchange(pm[pm_idx], p, q)
                    pm_idx += 1
            # virtual block
            for (p, q) in self.virt_nn_pairs:
                if pm_idx < len(pm):
                    apply_spatial_exchange(pm[pm_idx], p, q)
                    pm_idx += 1

        # 3) U_pair_loc (fixed-angle localized occ->virt edges)
        if self.k_pair_edges > 0 and self.pair_loc_angle != 0.0:
            theta_pl = float(self.pair_loc_angle)
            for (p, a) in self.pair_loc_edges:
                # alpha and beta
                ap, aa = self.a_wire(p), self.a_wire(a)
                bp, ba = self.b_wire(p), self.b_wire(a)
                if ap >= 0 and aa >= 0:
                    apply_exchange(theta_pl, ap, aa)
                if bp >= 0 and ba >= 0:
                    apply_exchange(theta_pl, bp, ba)

        # 4) U_F† (if enabled)
        if self.use_fourier and self.fourier_levels > 0:
            fwd = get_slice("fourier")
            if self.fourier_share_adjoint:
                # Use negative of forward angles
                f_idx = 0
                for l in range(self.fourier_levels):
                    # spins either shared (one angle per level) or separate (alpha+beta)
                    if self.fourier_share_spins:
                        theta = -fwd[f_idx]
                        f_idx += 1
                        for (p, q) in self.fourier_pairs_by_level[l]:
                            apply_spatial_exchange(theta, p, q)
                    else:
                        theta_a = -fwd[f_idx]; theta_b = -fwd[f_idx + 1]
                        f_idx += 2
                        for (p, q) in self.fourier_pairs_by_level[l]:
                            # alpha
                            ap, aq = self.a_wire(p), self.a_wire(q)
                            if ap >= 0 and aq >= 0:
                                apply_exchange(theta_a, ap, aq)
                            # beta
                            bp, bq = self.b_wire(p), self.b_wire(q)
                            if bp >= 0 and bq >= 0:
                                apply_exchange(theta_b, bp, bq)
            else:
                # Dedicated adjoint angles
                bwd = get_slice("fourier_dag")
                f_idx = 0
                for l in range(self.fourier_levels):
                    if self.fourier_share_spins:
                        theta = bwd[f_idx]; f_idx += 1
                        for (p, q) in self.fourier_pairs_by_level[l]:
                            apply_spatial_exchange(theta, p, q)
                    else:
                        theta_a = bwd[f_idx]; theta_b = bwd[f_idx + 1]; f_idx += 2
                        for (p, q) in self.fourier_pairs_by_level[l]:
                            ap, aq = self.a_wire(p), self.a_wire(q)
                            if ap >= 0 and aq >= 0:
                                apply_exchange(theta_a, ap, aq)
                            bp, bq = self.b_wire(p), self.b_wire(q)
                            if bp >= 0 and bq >= 0:
                                apply_exchange(theta_b, bp, bq)

        # 5) U_SA-FLR2(ϑ, s): channel-parameterized occ->virt excitations with per-edge scaling
        gem = get_slice("geminal")
        for idx_ch, r in enumerate(self.channels):
            theta_r = gem[idx_ch] if idx_ch < len(gem) else 0.0
            scale_r = self.s_scale.get(r, 1.0)
            for (p, a) in self.channel_edges[r]:
                s_edge = scale_r
                if self.alt_sign:
                    s_edge *= -1.0 if ((p + a) % 2) else 1.0
                angle = theta_r * s_edge
                ap, aa = self.a_wire(p), self.a_wire(a)
                bp, ba = self.b_wire(p), self.b_wire(a)
                if ap >= 0 and aa >= 0:
                    apply_exchange(angle, ap, aa)
                if bp >= 0 and ba >= 0:
                    apply_exchange(angle, bp, ba)

        # 6) U_F (forward)
        if self.use_fourier and self.fourier_levels > 0:
            fwd = get_slice("fourier")
            f_idx = 0
            for l in range(self.fourier_levels):
                if self.fourier_share_spins:
                    theta = fwd[f_idx]; f_idx += 1
                    for (p, q) in self.fourier_pairs_by_level[l]:
                        apply_spatial_exchange(theta, p, q)
                else:
                    theta_a = fwd[f_idx]; theta_b = fwd[f_idx + 1]; f_idx += 2
                    for (p, q) in self.fourier_pairs_by_level[l]:
                        ap, aq = self.a_wire(p), self.a_wire(q)
                        if ap >= 0 and aq >= 0:
                            apply_exchange(theta_a, ap, aq)
                        bp, bq = self.b_wire(p), self.b_wire(q)
                        if bp >= 0 and bq >= 0:
                            apply_exchange(theta_b, bp, bq)

        # 7) U_orb (spin-adapted NN rotations), depth d_orb
        orb = get_slice("orbital")
        o_idx = 0
        for _ in range(self.d_orb):
            for (p, q) in self.nn_pairs_full:
                if o_idx < len(orb):
                    apply_spatial_exchange(orb[o_idx], p, q)
                    o_idx += 1
