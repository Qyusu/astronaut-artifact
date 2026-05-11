from typing import Dict, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*__array_wrap__ must accept context and return_scalar.*")


class SU2XR_OVB_RVB_V12(BaseVQEAnsatz):
    """SU2-XR-OVB-RVB v1.2 ansatz (Adjoint Limits, Symmetry-Safe Factorization, Continuity Guards).

    Design goals implemented:
    - SU(2) and particle-number preserving layers by construction (spin tied by default).
    - OV-butterfly with scalar-only low-rank factorization of angles.
    - RVB-style pair-exchange layers via DoubleExcitation gates (seniority-zero conserving).
    - Benes-style shuffle (even-odd SWAP network) for mixing between graph layers.
    - Early/Late fFFT-like fixed mixers around diagonal phase blocks.

    Hyperparameters use conservative defaults and scale with the problem size automatically.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers (int, optional): number of IG-edge + Benes blocks L. Defaults to 2.
        rank (Optional[int], optional): low-rank R for OV angles. If None, set adaptively
            to min(4, max(1, min(n_occ, n_virt))). Defaults to None.
        allow_spin_break (bool, optional): if True, instantiate an independent OV low-rank
            factorization for beta spin (breaks S^2). Defaults to False.
        use_early_ffft (bool, optional): enable early fixed fermionic-FFT-like mixer. Defaults to True.
        use_late_ffft (bool, optional): enable late fixed fermionic-FFT-like mixer. Defaults to True.
        use_boundary_phases (bool, optional): enable diagonal boundary phase blocks. Defaults to True.
        topk_untie (int, optional): number of OV pairs to untie as independent scalars on top of low-rank.
            Defaults to 0.
        share_ba_angles (bool, optional): if True, use one BA angle for occupied and one for virtual bands;
            else allocate per-edge. Defaults to True.
        seed (int, optional): internal deterministic ordering for untie selection. Defaults to 123.

    Notes:
        - The number of trainable parameters (self.n_params) is computed in __init__.
        - The "params" input of circuit() is provided externally by the optimizer; do not reassign it.
        - No measurements are performed inside the circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank: Optional[int] = None,
        allow_spin_break: bool = False,
        use_early_ffft: bool = True,
        use_late_ffft: bool = True,
        use_boundary_phases: bool = True,
        topk_untie: int = 0,
        share_ba_angles: bool = True,
        seed: int = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes strictly via allowed accessors
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so_active: int = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_so_active, int) or n_so_active <= 0:
            n_so_active = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = int(n_so_active)
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        ne_active: int = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_active, int) or ne_active <= 0:
            ne_active = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(ne_active)

        # Closed-shell default (seniority-zero sector)
        self.n_occ_spatial: int = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial_orbitals - self.n_occ_spatial)

        # Hyperparameters
        self.layers: int = max(0, int(layers))
        # Low-rank rank selection
        if rank is None:
            self.rank: int = max(1, min(4, max(1, min(self.n_occ_spatial, self.n_virt_spatial))))
        else:
            self.rank = max(1, int(rank))
        self.allow_spin_break: bool = bool(allow_spin_break)
        self.use_early_ffft: bool = bool(use_early_ffft)
        self.use_late_ffft: bool = bool(use_late_ffft)
        self.use_boundary_phases: bool = bool(use_boundary_phases)
        self.topk_untie: int = max(0, int(topk_untie))
        self.share_ba_angles: bool = bool(share_ba_angles)
        self.seed: int = int(seed)

        # Precompute wire layout (JW ordering assumed: (k,alpha)=2k, (k,beta)=2k+1)
        self.alpha_wires: List[int] = [2 * k for k in range(self.n_spatial_orbitals)]
        self.beta_wires: List[int] = [2 * k + 1 for k in range(self.n_spatial_orbitals)]

        # Build canonical edge sets
        self.nn_edges_all: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(self.n_spatial_orbitals - 1)
        ]  # linear chain edges by default
        # PE layers M1 (even edges) and M2 (odd edges)
        self.M1_pairs: List[Tuple[int, int]] = [e for e in self.nn_edges_all if e[0] % 2 == 0]
        self.M2_pairs: List[Tuple[int, int]] = [e for e in self.nn_edges_all if e[0] % 2 == 1]

        # OV occupied/virtual index sets (spatial orbital indices)
        self.occ_idx: List[int] = list(range(self.n_occ_spatial))
        self.virt_idx: List[int] = list(range(self.n_occ_spatial, self.n_spatial_orbitals))

        # Select OV pairs for optional untying (deterministic order)
        self.ov_pairs: List[Tuple[int, int]] = [
            (o, v) for o in self.occ_idx for v in self.virt_idx
        ]
        if self.topk_untie > 0:
            rng = qml.numpy.random.RandomState(self.seed)
            # Deterministic but diverse: use lexicographic then slight RNG-based stable shuffle
            scores = qml.numpy.asarray([o * self.n_spatial_orbitals + v for (o, v) in self.ov_pairs])
            jitter_np = rng.uniform(low=0.0, high=1e-9, size=len(scores))
            jitter = qml.numpy.asarray(jitter_np)
            order = qml.numpy.argsort(scores + jitter)
            ov_sorted = [self.ov_pairs[int(i)] for i in order]
            self.untie_pairs: List[Tuple[int, int]] = ov_sorted[: min(self.topk_untie, len(ov_sorted))]
        else:
            self.untie_pairs = []

        # Parameter bookkeeping: compute sizes and build slices
        self.param_slices: Dict[str, slice] = {}
        p = 0

        # RZ^{bdry} (tied alpha/beta per spatial orbital)
        self.len_rz_bdry = self.n_spatial_orbitals
        self.param_slices["rz_bdry"] = slice(p, p + self.len_rz_bdry)
        p += self.len_rz_bdry

        # Early diagonal phases around fFFT: {phi_k ZZ_ab, psi_k (Za+Zb)}
        if self.use_boundary_phases:
            self.len_early_phi = self.n_spatial_orbitals
            self.param_slices["early_phi"] = slice(p, p + self.len_early_phi)
            p += self.len_early_phi
            self.len_early_psi = self.n_spatial_orbitals
            self.param_slices["early_psi"] = slice(p, p + self.len_early_psi)
            p += self.len_early_psi
        else:
            self.len_early_phi = 0
            self.len_early_psi = 0

        # OV low-rank a_{o,r} and b_{v,r}; optional spin-break duplication for beta
        self.len_a_occ = self.n_occ_spatial * self.rank
        self.param_slices["a_occ_alpha"] = slice(p, p + self.len_a_occ)
        p += self.len_a_occ
        self.len_b_virt = self.n_virt_spatial * self.rank
        self.param_slices["b_virt_alpha"] = slice(p, p + self.len_b_virt)
        p += self.len_b_virt
        if self.allow_spin_break:
            self.param_slices["a_occ_beta"] = slice(p, p + self.len_a_occ)
            p += self.len_a_occ
            self.param_slices["b_virt_beta"] = slice(p, p + self.len_b_virt)
            p += self.len_b_virt
        # Selective untying (shared across spins by default)
        self.len_untie = len(self.untie_pairs)
        if self.len_untie > 0:
            self.param_slices["untie_shared"] = slice(p, p + self.len_untie)
            p += self.len_untie
        # If spin breaking, allow independent beta-only shifts (optional but useful). Keep it 0 by default.
        if self.allow_spin_break and self.len_untie > 0:
            self.param_slices["untie_beta_extra"] = slice(p, p + self.len_untie)
            p += self.len_untie

        # BA mixer angles
        if self.share_ba_angles:
            self.len_ba = 2  # one for occupied band, one for virtual band
        else:
            occ_edges = max(0, self.n_occ_spatial - 1)
            virt_edges = max(0, self.n_virt_spatial - 1)
            self.len_ba = occ_edges + virt_edges
        self.param_slices["ba_angles"] = slice(p, p + self.len_ba)
        p += self.len_ba

        # RVB Pair-Exchange layers: gamma^(1) over M1, gamma^(2) over M2
        self.len_gamma1 = len(self.M1_pairs)
        self.param_slices["gamma1"] = slice(p, p + self.len_gamma1)
        p += self.len_gamma1
        self.len_gamma2 = len(self.M2_pairs)
        self.param_slices["gamma2"] = slice(p, p + self.len_gamma2)
        p += self.len_gamma2

        # L IG edge layers: theta over neighbor edges + phi on-site alpha-beta ZZ per layer
        self.edges_per_layer = len(self.nn_edges_all)
        self.len_theta_edges_total = self.layers * self.edges_per_layer
        self.param_slices["ig_theta_edges"] = slice(p, p + self.len_theta_edges_total)
        p += self.len_theta_edges_total
        self.len_phi_site_total = self.layers * self.n_spatial_orbitals
        self.param_slices["ig_phi_site"] = slice(p, p + self.len_phi_site_total)
        p += self.len_phi_site_total

        # Late diagonal phases around fFFT
        if self.use_boundary_phases:
            self.len_late_phi = self.n_spatial_orbitals
            self.param_slices["late_phi"] = slice(p, p + self.len_late_phi)
            p += self.len_late_phi
            self.len_late_psi = self.n_spatial_orbitals
            self.param_slices["late_psi"] = slice(p, p + self.len_late_psi)
            p += self.len_late_psi
        else:
            self.len_late_phi = 0
            self.len_late_psi = 0

        # RZ^{end}
        self.len_rz_end = self.n_spatial_orbitals
        self.param_slices["rz_end"] = slice(p, p + self.len_rz_end)
        p += self.len_rz_end

        self.n_params: int = int(p)

    # -------------------------
    # Circuit helper subroutines
    # -------------------------
    def _prepare_hf(self) -> None:
        """Prepare closed-shell HF state |HF> with first n_electrons spin-orbitals occupied."""
        n_fill = max(0, min(self.n_electrons, self.n_spin_orbitals))
        for w in range(n_fill):
            qml.PauliX(wires=w)

    def _ffft(self) -> None:
        """Parameter-free, number-conserving fermionic-FFT-style mixer via staggered Givens rotations.
        Applies identical pattern to alpha and beta wires.
        """
        import math

        for offset in (0, 1):
            # alpha channel
            for i in range(offset, self.n_spatial_orbitals - 1, 2):
                qml.SingleExcitation(phi=math.pi / 4, wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
            # beta channel
            for i in range(offset, self.n_spatial_orbitals - 1, 2):
                qml.SingleExcitation(phi=math.pi / 4, wires=[self.beta_wires[i], self.beta_wires[i + 1]])

    def _apply_on_site_phases(self, phi_vec: Sequence[float], psi_vec: Sequence[float]) -> None:
        """Apply e^{-i sum_k (phi_k Z_a Z_b + psi_k (Z_a + Z_b))} for each spatial orbital k."""
        for k in range(self.n_spatial_orbitals):
            a = self.alpha_wires[k]
            b = self.beta_wires[k]
            # IsingZZ(phi): exp(-i phi/2 Z.Z); need angle=2*phi to realize exp(-i phi Z.Z)
            qml.IsingZZ(phi=2.0 * phi_vec[k], wires=[a, b])
            qml.RZ(phi=2.0 * psi_vec[k], wires=a)
            qml.RZ(phi=2.0 * psi_vec[k], wires=b)

    def _benes_shuffle(self) -> None:
        """Even-odd SWAP network (Benes-style stage) applied identically to alpha and beta."""
        for offset in (0, 1):
            for i in range(offset, self.n_spatial_orbitals - 1, 2):
                qml.SWAP(wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
            for i in range(offset, self.n_spatial_orbitals - 1, 2):
                qml.SWAP(wires=[self.beta_wires[i], self.beta_wires[i + 1]])

    # -------------------------
    # Main circuit definition
    # -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SU2-XR-OVB-RVB v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameter vector of shape (n_params,).
                Note: do not reassign 'params'. Use by indexing only.
        """
        # 1) Prepare |HF>
        self._prepare_hf()

        # Fetch slices for readability
        s = self.param_slices

        # Unpack boundary RZ^{bdry}
        rz_bdry = params[s["rz_bdry"]]
        # Apply tied per-site RZ on alpha/beta to preserve SU(2) by default
        for k in range(self.n_spatial_orbitals):
            a = self.alpha_wires[k]
            b = self.beta_wires[k]
            ang = 2.0 * rz_bdry[k]
            qml.RZ(phi=ang, wires=a)
            qml.RZ(phi=ang, wires=b)

        # Early fFFT and phases
        if self.use_boundary_phases:
            early_phi = params[s["early_phi"]]
            early_psi = params[s["early_psi"]]
        else:
            early_phi = []
            early_psi = []
        if self.use_early_ffft:
            self._ffft()
        if self.use_boundary_phases:
            self._apply_on_site_phases(phi_vec=early_phi, psi_vec=early_psi)
        if self.use_early_ffft:
            qml.adjoint(self._ffft)()

        # 2) OV-butterfly (low-rank factorization, scalar-only)
        # alpha channel factors
        a_occ_alpha = params[s["a_occ_alpha"]] if self.len_a_occ > 0 else []
        b_virt_alpha = params[s["b_virt_alpha"]] if self.len_b_virt > 0 else []
        a_alpha = qml.numpy.reshape(a_occ_alpha, (self.n_occ_spatial, self.rank)) if self.len_a_occ > 0 else qml.numpy.zeros((0, self.rank))
        b_alpha = qml.numpy.reshape(b_virt_alpha, (self.n_virt_spatial, self.rank)) if self.len_b_virt > 0 else qml.numpy.zeros((0, self.rank))

        if self.allow_spin_break:
            a_occ_beta = params[s["a_occ_beta"]] if self.len_a_occ > 0 else []
            b_virt_beta = params[s["b_virt_beta"]] if self.len_b_virt > 0 else []
            a_beta = qml.numpy.reshape(a_occ_beta, (self.n_occ_spatial, self.rank)) if self.len_a_occ > 0 else qml.numpy.zeros((0, self.rank))
            b_beta = qml.numpy.reshape(b_virt_beta, (self.n_virt_spatial, self.rank)) if self.len_b_virt > 0 else qml.numpy.zeros((0, self.rank))
        else:
            a_beta = a_alpha
            b_beta = b_alpha

        # Optional selective untying
        if self.len_untie > 0:
            untie_shared = params[s["untie_shared"]]
        else:
            untie_shared = []
        if self.allow_spin_break and self.len_untie > 0 and "untie_beta_extra" in s:
            untie_beta_extra = params[s["untie_beta_extra"]]
        else:
            untie_beta_extra = []

        # Apply OV single-excitation mixers with angles theta_ov = sum_r a_o,r * b_v,r (+ untying if any)
        if self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
            # Build maps for quick look-up of untie indices
            untie_map: Dict[Tuple[int, int], int] = {}
            for idx, pr in enumerate(self.untie_pairs):
                untie_map[pr] = idx
            for o_rel, o in enumerate(self.occ_idx):
                for v_rel, v in enumerate(self.virt_idx):
                    theta_alpha = qml.numpy.dot(a_alpha[o_rel], b_alpha[v_rel]) if self.rank > 0 else 0.0
                    theta_beta = qml.numpy.dot(a_beta[o_rel], b_beta[v_rel]) if self.rank > 0 else 0.0
                    if (o, v) in untie_map:
                        ui = untie_map[(o, v)]
                        theta_alpha = theta_alpha + untie_shared[ui]
                        if self.allow_spin_break and len(untie_beta_extra) == len(untie_shared):
                            theta_beta = theta_beta + untie_shared[ui] + untie_beta_extra[ui]
                        else:
                            theta_beta = theta_beta + untie_shared[ui]
                    # Apply spin-tied (by default) SingleExcitation on alpha and beta channels
                    qml.SingleExcitation(phi=theta_alpha, wires=[self.alpha_wires[o], self.alpha_wires[v]])
                    qml.SingleExcitation(phi=theta_beta, wires=[self.beta_wires[o], self.beta_wires[v]])

        # 3) BA mixer (intra-band orbital transport, spin-tied)
        ba_angles = params[s["ba_angles"]] if self.len_ba > 0 else []
        if self.share_ba_angles:
            theta_occ = ba_angles[0] if self.n_occ_spatial > 1 else 0.0
            theta_virt = ba_angles[1] if self.n_virt_spatial > 1 else 0.0
            # Occupied band
            for i in range(self.n_occ_spatial - 1):
                qml.SingleExcitation(phi=theta_occ, wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
                qml.SingleExcitation(phi=theta_occ, wires=[self.beta_wires[i], self.beta_wires[i + 1]])
            # Virtual band
            base = self.n_occ_spatial
            for i in range(base, base + max(0, self.n_virt_spatial - 1)):
                qml.SingleExcitation(phi=theta_virt, wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
                qml.SingleExcitation(phi=theta_virt, wires=[self.beta_wires[i], self.beta_wires[i + 1]])
        else:
            # Per-edge angles: first occupied edges, then virtual edges
            idx = 0
            for i in range(self.n_occ_spatial - 1):
                ang = ba_angles[idx]; idx += 1
                qml.SingleExcitation(phi=ang, wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
                qml.SingleExcitation(phi=ang, wires=[self.beta_wires[i], self.beta_wires[i + 1]])
            base = self.n_occ_spatial
            for i in range(base, base + max(0, self.n_virt_spatial - 1)):
                ang = ba_angles[idx]; idx += 1
                qml.SingleExcitation(phi=ang, wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
                qml.SingleExcitation(phi=ang, wires=[self.beta_wires[i], self.beta_wires[i + 1]])

        # 4) Pair-Exchange (RVB) layers via DoubleExcitation (seniority-zero conserving)
        gamma1 = params[s["gamma1"]] if self.len_gamma1 > 0 else []
        gamma2 = params[s["gamma2"]] if self.len_gamma2 > 0 else []
        # Layer 1
        for idx, (i, j) in enumerate(self.M1_pairs):
            if idx < len(gamma1):
                qml.DoubleExcitation(phi=gamma1[idx], wires=[self.alpha_wires[i], self.beta_wires[i], self.alpha_wires[j], self.beta_wires[j]])
        # Layer 2
        for idx, (i, j) in enumerate(self.M2_pairs):
            if idx < len(gamma2):
                qml.DoubleExcitation(phi=gamma2[idx], wires=[self.alpha_wires[i], self.beta_wires[i], self.alpha_wires[j], self.beta_wires[j]])

        # 5) L IG-edge blocks with Benes shuffles
        if self.layers > 0:
            thetas_all = params[s["ig_theta_edges"]] if self.len_theta_edges_total > 0 else []
            phis_all = params[s["ig_phi_site"]] if self.len_phi_site_total > 0 else []
            # iterate layers
            for Lidx in range(self.layers):
                # a) edge SingleExcitations (alpha/beta), nearest-neighbor chain
                if self.edges_per_layer > 0:
                    t0 = Lidx * self.edges_per_layer
                    for eidx, (i, j) in enumerate(self.nn_edges_all):
                        th = thetas_all[t0 + eidx]
                        qml.SingleExcitation(phi=th, wires=[self.alpha_wires[i], self.alpha_wires[j]])
                        qml.SingleExcitation(phi=th, wires=[self.beta_wires[i], self.beta_wires[j]])
                # b) on-site ZZ phases
                if self.n_spatial_orbitals > 0:
                    p0 = Lidx * self.n_spatial_orbitals
                    for k in range(self.n_spatial_orbitals):
                        qml.IsingZZ(phi=2.0 * phis_all[p0 + k], wires=[self.alpha_wires[k], self.beta_wires[k]])
                # c) Benes permutation
                self._benes_shuffle()

        # Late fFFT and phases
        if self.use_boundary_phases:
            late_phi = params[s["late_phi"]]
            late_psi = params[s["late_psi"]]
        else:
            late_phi = []
            late_psi = []
        if self.use_late_ffft:
            self._ffft()
        if self.use_boundary_phases:
            self._apply_on_site_phases(phi_vec=late_phi, psi_vec=late_psi)
        if self.use_late_ffft:
            qml.adjoint(self._ffft)()

        # Final RZ^{end}
        rz_end = params[s["rz_end"]]
        for k in range(self.n_spatial_orbitals):
            ang = 2.0 * rz_end[k]
            qml.RZ(phi=ang, wires=self.alpha_wires[k])
            qml.RZ(phi=ang, wires=self.beta_wires[k])

        # End of ansatz (no measurements)
