from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class S2CASUGJResMicroTiedABrho(BaseVQEAnsatz):
    """S2-CAS-UG-J + ResMicro with Tied-Scale ABρ (Symmetry‑Aware, Gauge‑Fixed, Adaptive).

    This ansatz prepares a spin-symmetric, number-conserving circuit composed of:
      - Reference seed exciters (optional),
      - Layer-1: spin-adapted UG Givens mesh over all spatial-orbital pairs, Jastrow ZZ by distance bins,
                 plus a resonance micro-layer (XY) by bins,
      - Deeper layers (ℓ = 2..L): tied ABρ motif with per-layer scalars {α_ℓ, β_ℓ, γ_ℓ, ρ_ℓ} applied to
                 normalized base directions for XY (UG-like) and ZZ (Jastrow) generators.

    Parameters are arranged as a flat vector in the following order:
      [ seed_thetas (K_ref), seed_phis (K_ref), UG_thetas (N_pairs), lambda1 (n_bins), zeta (n_bins),
        {α_2, β_2, γ_2, ρ_2, ..., α_L, β_L, γ_L, ρ_L} ]

    Notes:
      - Canonical Jordan–Wigner ordering is assumed as interleaved spin within spatial orbitals:
        wires: [0: p↑, 1: p↓, 2: q↑, 3: q↓, ...].
      - Number of parameters (n_params) is computed in __init__ and independent of device wires.
      - The Hartree–Fock reference state is initialized from the provided Hamiltonian.
      - This implementation avoids direct Hamiltonian attribute access and only uses allowed get_* methods.

    Args:
        device (BaseDevice): target device wrapper.
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper.
        L (int, optional): number of macro-layers. L >= 1. Defaults to 3.
        dist_bins (int | None, optional): number of distance bins (1..dist_bins). If None, set to min(3, n_spatial-1).
            Distances > dist_bins are grouped into the last bin. Defaults to None.
        K_ref (int | None, optional): number of reference seed exciter pairs (occupied→virtual). If None, set to
            min(2, min(n_occ_spatial, n_virt_spatial)). Defaults to None.
        compile_template (str, optional): one of {"STRICT","HYBRID","RELAXED"}. Stored for metadata; not used by circuit.
            Defaults to "HYBRID".
        enable_res_micro (bool, optional): enable resonance micro-layer after layer-1 Jastrow. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        dist_bins: int | None = None,
        K_ref: int | None = None,
        compile_template: str = "HYBRID",
        enable_res_micro: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core system sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        self.n_spatial: int = self.n_qubits // 2
        self.L: int = max(1, int(L))

        # Canonical JW layout helpers (p: spatial index)
        self._up = lambda p: 2 * p
        self._dn = lambda p: 2 * p + 1

        # Occupied/virtual count from electron number (generic filling in JW order)
        # RHF-like estimate used for seed selection; circuit itself is general.
        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Distance bins
        max_dist = max(0, self.n_spatial - 1)
        if dist_bins is None:
            self.n_bins: int = int(min(3, max_dist))
        else:
            self.n_bins = int(max(0, min(dist_bins, max_dist)))

        # Reference seeds (occupied → virtual pairs)
        if K_ref is None:
            self.K_ref: int = int(min(2, max(0, min(self.n_occ_spatial, self.n_virt_spatial))))
        else:
            self.K_ref = int(max(0, min(K_ref, max(0, min(self.n_occ_spatial, self.n_virt_spatial)))))

        self.compile_template: str = compile_template.upper() if isinstance(compile_template, str) else "HYBRID"
        if self.compile_template not in {"STRICT", "HYBRID", "RELAXED"}:
            self.compile_template = "HYBRID"
        self.enable_res_micro: bool = bool(enable_res_micro)

        # Build pair lists, binning, and normalized base-direction scales
        self.pairs: list[tuple[int, int]] = []  # all spatial pairs (p<q)
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                self.pairs.append((p, q))
        self.N_pairs: int = len(self.pairs)

        # Bin mapping and normalized weights
        # - bin index d in [1..n_bins]; distances > n_bins mapped to bin n_bins
        self.bin_pairs: dict[int, list[tuple[int, int]]] = {d: [] for d in range(1, self.n_bins + 1)}
        self.bin_of_pair: dict[tuple[int, int], int] = {}
        for (p, q) in self.pairs:
            d = abs(p - q)
            if self.n_bins == 0:
                continue
            b = d if d <= self.n_bins else self.n_bins
            self.bin_pairs[b].append((p, q))
            self.bin_of_pair[(p, q)] = b

        # XY base scale per bin: theta_tilde_d = 1/sqrt(#pairs in bin)
        self.xy_scale: dict[int, float] = {}
        for d in range(1, self.n_bins + 1):
            cnt = len(self.bin_pairs[d])
            self.xy_scale[d] = 1.0 / float(np.sqrt(cnt)) if cnt > 0 else 1.0

        # ZZ Jastrow weights per pair: w_{PQ} ~ 1/|P-Q|^2, normalized within each bin to unit 2-norm
        self.zz_w_pair: dict[tuple[int, int], float] = {}
        for d in range(1, self.n_bins + 1):
            pairs_d = self.bin_pairs[d]
            if len(pairs_d) == 0:
                continue
            raw = np.array([1.0 / float((abs(p - q)) ** 2) for (p, q) in pairs_d], dtype=float)
            norm = float(np.linalg.norm(raw)) if float(np.linalg.norm(raw)) > 0 else 1.0
            for idx, (p, q) in enumerate(pairs_d):
                self.zz_w_pair[(p, q)] = float(raw[idx] / norm)

        # Distance-summed density weight per bin (uniform per pair), normalized like XY
        self.dist_scale: dict[int, float] = {}
        for d in range(1, self.n_bins + 1):
            cnt = len(self.bin_pairs[d])
            self.dist_scale[d] = 1.0 / float(np.sqrt(cnt)) if cnt > 0 else 1.0

        # Seed pairs selection (occupied → virtual frontiers)
        self.seed_pairs: list[tuple[int, int]] = []
        if self.K_ref > 0 and self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
            max_k = self.K_ref
            for k in range(max_k):
                i = max(0, self.n_occ_spatial - 1 - (k % max(1, self.n_occ_spatial)))
                a = min(self.n_spatial - 1, self.n_occ_spatial + (k % max(1, self.n_virt_spatial)))
                if i < a:
                    self.seed_pairs.append((i, a))
            self.K_ref = len(self.seed_pairs)

        # Parameter layout and total count
        # seeds: theta (K_ref) + phi (K_ref)
        # UG layer-1: mesh over all spatial pairs (N_pairs)
        # Jastrow layer-1: lambda per bin (n_bins)
        # ResMicro layer-1: zeta per bin (n_bins)
        # Deeper layers ℓ=2..L: 4 scalars per layer (α, β, γ, ρ)
        idx = 0
        self.slice_seed_theta = (idx, idx + self.K_ref)
        idx = self.slice_seed_theta[1]
        self.slice_seed_phi = (idx, idx + self.K_ref)
        idx = self.slice_seed_phi[1]
        self.slice_ug_theta = (idx, idx + self.N_pairs)
        idx = self.slice_ug_theta[1]
        self.slice_lambda1 = (idx, idx + self.n_bins)
        idx = self.slice_lambda1[1]
        self.slice_zeta = (idx, idx + (self.n_bins if self.enable_res_micro else 0))
        idx = self.slice_zeta[1]
        n_deep = max(0, self.L - 1)
        self.slice_deep = (idx, idx + 4 * n_deep)
        idx = self.slice_deep[1]
        self.n_params: int = int(idx)

        # Store minimal metadata for reproducibility (no measurements here)
        self.compile_report: dict = {
            "mode_selected": self.compile_template,
            "n_qubits": self.n_qubits,
            "n_spatial": self.n_spatial,
            "L": self.L,
            "n_bins": self.n_bins,
            "K_ref": self.K_ref,
            "N_pairs": self.N_pairs,
        }

    def _apply_xy_spin_summed(self, angle: qml.numpy.ndarray | float, p: int, q: int) -> None:
        """Apply exp(-i angle/2 sum_sigma (X_p X_q + Y_p Y_q)) via spin-parallel SingleExcitation.
        We use qml.SingleExcitation which implements exp(-i theta/2 (X X + Y Y)) on two wires.
        """
        # up spin
        qml.SingleExcitation(phi=angle, wires=[self._up(p), self._up(q)])
        # down spin
        qml.SingleExcitation(phi=angle, wires=[self._dn(p), self._dn(q)])

    def _apply_zz_spinsummed_pair(self, phi: qml.numpy.ndarray | float, p: int, q: int) -> None:
        """Approximate exp(-i phi * \bar n_P \bar n_Q) using spin-summed ZZ couplings.
        Implemented as four ZZ couplings across (Pσ, Qτ) with shared angle 'phi'.
        """
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._dn(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._dn(q)])

    def _hf_state_bits(self) -> np.ndarray:
        """Build Hartree–Fock bitstring in canonical JW order (fill first N electrons)."""
        bits = np.zeros(self.n_qubits, dtype=int)
        e = int(self.n_electrons)
        fill = min(e, self.n_qubits)
        if fill > 0:
            bits[:fill] = 1
        return bits

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-CAS-UG-J + ResMicro with tied ABρ ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
                Order:
                  [ seed_theta[K_ref], seed_phi[K_ref], UG_thetas[N_pairs], lambda1[n_bins],
                    zeta[n_bins (if enabled)], {α_2, β_2, γ_2, ρ_2, ..., α_L, β_L, γ_L, ρ_L} ]
        """
        # Initialize HF reference state
        hf = self._hf_state_bits()
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Unpack parameter views (do not reassign 'params')
        s0, s1 = self.slice_seed_theta
        seed_theta = params[s0:s1]
        p0, p1 = self.slice_seed_phi
        seed_phi = params[p0:p1]
        u0, u1 = self.slice_ug_theta
        ug_theta = params[u0:u1]
        l0, l1 = self.slice_lambda1
        lambda1 = params[l0:l1]
        z0, z1 = self.slice_zeta
        zeta = params[z0:z1] if (z1 - z0) > 0 else qml.numpy.array([])
        d0, d1 = self.slice_deep
        deep = params[d0:d1]

        # Reference seed blocks
        for k, (i, a) in enumerate(self.seed_pairs):
            # Exchange: exp(-i theta/2 sum_sigma (XX+YY)) via spin-parallel excitations
            self._apply_xy_spin_summed(angle=seed_theta[k], p=i, q=a)
            # On-site Jastrow on i and a: exp(-i phi/2 Z_up Z_dn)
            qml.IsingZZ(phi=seed_phi[k], wires=[self._up(i), self._dn(i)])
            qml.IsingZZ(phi=seed_phi[k], wires=[self._up(a), self._dn(a)])

        # Layer-1 UG Givens mesh across all spatial pairs
        for idx_pair, (p, q) in enumerate(self.pairs):
            self._apply_xy_spin_summed(angle=ug_theta[idx_pair], p=p, q=q)

        # Layer-1 spin-summed Jastrow ZZ by distance bins (normalized per bin)
        for d in range(1, self.n_bins + 1):
            if len(self.bin_pairs[d]) == 0:
                continue
            lam = lambda1[d - 1]
            for (p, q) in self.bin_pairs[d]:
                w = self.zz_w_pair.get((p, q), 1.0)
                self._apply_zz_spinsummed_pair(phi=lam * w, p=p, q=q)

        # Resonance micro-layer (optional): XY per distance bin (normalized)
        if self.enable_res_micro and self.n_bins > 0 and zeta.size > 0:
            for d in range(1, self.n_bins + 1):
                if len(self.bin_pairs[d]) == 0:
                    continue
                z = zeta[d - 1]
                scale = self.xy_scale.get(d, 1.0)
                for (p, q) in self.bin_pairs[d]:
                    self._apply_xy_spin_summed(angle=z * scale, p=p, q=q)

        # Deeper layers ℓ = 2..L: tied ABρ with normalized bases
        if self.L >= 2:
            # deep packed as [α_2, β_2, γ_2, ρ_2, ..., α_L, β_L, γ_L, ρ_L]
            ptr = 0
            for _layer in range(2, self.L + 1):
                alpha_l = deep[ptr]; ptr += 1
                beta_l = deep[ptr]; ptr += 1
                gamma_l = deep[ptr]; ptr += 1
                rho_l = deep[ptr]; ptr += 1

                # For each distance bin, apply the motif
                for d in range(1, self.n_bins + 1):
                    pairs_d = self.bin_pairs[d]
                    if len(pairs_d) == 0:
                        continue

                    theta_scale = self.xy_scale.get(d, 1.0)
                    dist_scale = self.dist_scale.get(d, 1.0)

                    # Pre-XY: -alpha_l/4 on normalized base
                    xy_angle_pre = (-0.25) * alpha_l * theta_scale
                    for (p, q) in pairs_d:
                        self._apply_xy_spin_summed(angle=xy_angle_pre, p=p, q=q)

                    # Jastrow ZZ: beta_l on normalized w_{PQ}
                    for (p, q) in pairs_d:
                        w = self.zz_w_pair.get((p, q), 1.0)
                        self._apply_zz_spinsummed_pair(phi=beta_l * w, p=p, q=q)

                    # Distance-summed density-density: gamma_l on uniform normalized base
                    for (p, q) in pairs_d:
                        self._apply_zz_spinsummed_pair(phi=gamma_l * dist_scale, p=p, q=q)

                    # Post-XY echo: +rho_l * alpha_l /4 on the same base
                    xy_angle_post = (0.25) * rho_l * alpha_l * theta_scale
                    for (p, q) in pairs_d:
                        self._apply_xy_spin_summed(angle=xy_angle_post, p=p, q=q)
        return
