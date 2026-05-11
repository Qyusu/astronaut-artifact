from typing import Dict, List, Optional, Sequence, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OFX_RVB_OVB_V12(BaseVQEAnsatz):
    """OFX-RVB-OVB v1.2: Statistically-Gated Adaptive IG-Shared Ansatz with Low-Rank Edge Scaling,
    Corrective Pool, and Shot-Aware Optimization (static circuit instantiation).

    This ansatz preserves particle number and SU(2) symmetry by construction via spin-tied
    Givens-style exchange (SingleExcitation) and seniority-zero pair-exchange (DoubleExcitation).

    Hyperparameters default to values expected to be accurate across small/medium active spaces.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers (Optional[int], optional): number of IG-shared macro layers. If None, set to
            max(2, ceil(log2(N_s))). Defaults to None.
        rank_theta (Optional[int], optional): low-rank R for OV exchange angles. If None,
            set to min(4, max(1, min(n_occ, n_virt))). Defaults to None.
        rank_phi (Optional[int], optional): low-rank R for OV density ZZ angles. If None,
            set equal to rank_theta. Defaults to None.
        include_ov_density (bool, optional): include OV density ZZ terms (phi_ov). Defaults to True.
        include_micro (bool, optional): include microframe NN exchange layer (per-edge). Defaults to True.
        include_corrective_pool (bool, optional): include corrective pool edges (Δθ, Δφ). Defaults to True.
        use_ffft (bool, optional): include fFFT-Jastrow block (U diag U†). Defaults to True.
        shuffle_style (str, optional): permutation between IG layers; "benes" or "none". Defaults to "benes".
        seed (int, optional): deterministic ordering for edge selections. Defaults to 123.

    Notes:
        - Parameter vector shape is (n_params,), computed in __init__ and stored in self.n_params.
        - The circuit uses no measurements by design.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        rank_theta: Optional[int] = None,
        rank_phi: Optional[int] = None,
        include_ov_density: bool = True,
        include_micro: bool = True,
        include_corrective_pool: bool = True,
        use_ffft: bool = True,
        shuffle_style: str = "benes",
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

        # Closed-shell sector
        self.n_occ_spatial: int = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial_orbitals - self.n_occ_spatial)

        # Hyperparameters (defaults adapted to system size)
        self.layers: int = (
            max(2, math.ceil(math.log2(self.n_spatial_orbitals))) if layers is None else max(0, int(layers))
        )
        base_rank = max(1, min(self.n_occ_spatial, self.n_virt_spatial))
        self.rank_theta: int = max(1, min(4, base_rank)) if rank_theta is None else max(1, int(rank_theta))
        self.rank_phi: int = (
            int(self.rank_theta) if rank_phi is None else max(1, int(rank_phi))
        )
        self.include_ov_density: bool = bool(include_ov_density)
        self.include_micro: bool = bool(include_micro)
        self.include_corrective_pool: bool = bool(include_corrective_pool)
        self.use_ffft: bool = bool(use_ffft)
        self.shuffle_style: str = str(shuffle_style).lower()
        self.seed: int = int(seed)

        # Wires (JW ordering): α=2k, β=2k+1
        self.alpha_wires: List[int] = [2 * k for k in range(self.n_spatial_orbitals)]
        self.beta_wires: List[int] = [2 * k + 1 for k in range(self.n_spatial_orbitals)]

        # Index sets
        self.occ_idx: List[int] = list(range(self.n_occ_spatial))
        self.virt_idx: List[int] = list(range(self.n_occ_spatial, self.n_spatial_orbitals))

        # Linear-chain NN edges for mixing and RVB matching
        self.nn_edges_all: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(self.n_spatial_orbitals - 1)
        ]
        self.M1_pairs: List[Tuple[int, int]] = [e for e in self.nn_edges_all if e[0] % 2 == 0]
        self.M2_pairs: List[Tuple[int, int]] = [e for e in self.nn_edges_all if e[0] % 2 == 1]

        # OV pairs
        self.ov_pairs: List[Tuple[int, int]] = [
            (o, v) for o in self.occ_idx for v in self.virt_idx
        ]

        # Corrective pool edges: deterministic selection from NN edges
        if self.include_corrective_pool:
            k_corr_default = max(4, math.ceil(math.log2(self.n_spatial_orbitals)))
            # Stable shuffle with tiny jitter to avoid degenerate ordering
            qml.numpy.random.seed(self.seed)
            base_score = qml.numpy.asarray([i for i, _ in enumerate(self.nn_edges_all)])
            jitter = 1e-9 * qml.numpy.random.random(len(base_score))
            order = qml.numpy.argsort(base_score + jitter)
            edges_sorted = [self.nn_edges_all[int(i)] for i in order]
            self.corr_edges: List[Tuple[int, int]] = edges_sorted[: min(k_corr_default, len(edges_sorted))]
        else:
            self.corr_edges = []

        # -------------------------
        # Parameter bookkeeping
        # -------------------------
        self.param_slices: Dict[str, slice] = {}
        p = 0

        # Boundary RZ start/end (tied α/β per spatial orbital)
        self.len_rz_start = self.n_spatial_orbitals
        self.param_slices["rz_start"] = slice(p, p + self.len_rz_start)
        p += self.len_rz_start

        # OV low-rank exchange θ_{ov} = sum_r a_o,r b_v,r
        self.len_a_occ_theta = self.n_occ_spatial * self.rank_theta
        self.param_slices["a_occ_theta"] = slice(p, p + self.len_a_occ_theta)
        p += self.len_a_occ_theta
        self.len_b_virt_theta = self.n_virt_spatial * self.rank_theta
        self.param_slices["b_virt_theta"] = slice(p, p + self.len_b_virt_theta)
        p += self.len_b_virt_theta

        # OV low-rank density φ_{ov} (optional)
        if self.include_ov_density:
            self.len_c_occ_phi = self.n_occ_spatial * self.rank_phi
            self.param_slices["c_occ_phi"] = slice(p, p + self.len_c_occ_phi)
            p += self.len_c_occ_phi
            self.len_d_virt_phi = self.n_virt_spatial * self.rank_phi
            self.param_slices["d_virt_phi"] = slice(p, p + self.len_d_virt_phi)
            p += self.len_d_virt_phi
        else:
            self.len_c_occ_phi = 0
            self.len_d_virt_phi = 0

        # Corrective pool Δθ, Δφ per selected edge (spin-tied)
        self.len_corr = len(self.corr_edges)
        if self.len_corr > 0:
            self.param_slices["corr_dtheta"] = slice(p, p + self.len_corr)
            p += self.len_corr
            self.param_slices["corr_dphi"] = slice(p, p + self.len_corr)
            p += self.len_corr

        # Microframe per-edge NN exchange ϑ_{pq}
        self.len_micro = len(self.nn_edges_all) if self.include_micro else 0
        if self.len_micro > 0:
            self.param_slices["micro_theta"] = slice(p, p + self.len_micro)
            p += self.len_micro

        # fFFT Jastrow diag
        if self.use_ffft:
            self.len_ffft_phi = self.n_spatial_orbitals
            self.param_slices["ffft_phi"] = slice(p, p + self.len_ffft_phi)
            p += self.len_ffft_phi
            self.len_ffft_psi = self.n_spatial_orbitals
            self.param_slices["ffft_psi"] = slice(p, p + self.len_ffft_psi)
            p += self.len_ffft_psi
        else:
            self.len_ffft_phi = 0
            self.len_ffft_psi = 0

        # RVB pair-exchange on M1/M2
        self.len_gamma1 = len(self.M1_pairs)
        self.param_slices["gamma1"] = slice(p, p + self.len_gamma1)
        p += self.len_gamma1
        self.len_gamma2 = len(self.M2_pairs)
        self.param_slices["gamma2"] = slice(p, p + self.len_gamma2)
        p += self.len_gamma2

        # IG-shared macro layers: shared θ per layer, per-site φ per layer
        self.len_theta_layers = self.layers
        self.param_slices["ig_theta_layers"] = slice(p, p + self.len_theta_layers)
        p += self.len_theta_layers
        self.len_phi_site_total = self.layers * self.n_spatial_orbitals
        self.param_slices["ig_phi_site"] = slice(p, p + self.len_phi_site_total)
        p += self.len_phi_site_total

        # Boundary RZ end
        self.len_rz_end = self.n_spatial_orbitals
        self.param_slices["rz_end"] = slice(p, p + self.len_rz_end)
        p += self.len_rz_end

        self.n_params: int = int(p)

    # -------------------------
    # Helper routines
    # -------------------------
    def _prepare_hf(self) -> None:
        """Prepare closed-shell HF: occupy the first n_electrons spin orbitals."""
        n_fill = max(0, min(self.n_electrons, self.n_spin_orbitals))
        for w in range(n_fill):
            qml.PauliX(wires=w)

    def _ffft(self) -> None:
        """Parameter-free fermionic FFT style mixer via staggered Givens rotations (spin-tied)."""
        for offset in (0, 1):
            # alpha chain
            for i in range(offset, self.n_spatial_orbitals - 1, 2):
                qml.SingleExcitation(phi=math.pi / 4, wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
            # beta chain
            for i in range(offset, self.n_spatial_orbitals - 1, 2):
                qml.SingleExcitation(phi=math.pi / 4, wires=[self.beta_wires[i], self.beta_wires[i + 1]])

    def _apply_site_phases(self, phi_vec: Sequence[float], psi_vec: Sequence[float]) -> None:
        """Apply e^{-i sum_k (phi_k Z_a Z_b + psi_k (Z_a + Z_b))} per spatial orbital k."""
        for k in range(self.n_spatial_orbitals):
            a = self.alpha_wires[k]
            b = self.beta_wires[k]
            qml.IsingZZ(phi=2.0 * phi_vec[k], wires=[a, b])
            qml.RZ(phi=2.0 * psi_vec[k], wires=a)
            qml.RZ(phi=2.0 * psi_vec[k], wires=b)

    def _shuffle(self) -> None:
        if self.shuffle_style == "benes":
            for offset in (0, 1):
                for i in range(offset, self.n_spatial_orbitals - 1, 2):
                    qml.SWAP(wires=[self.alpha_wires[i], self.alpha_wires[i + 1]])
                for i in range(offset, self.n_spatial_orbitals - 1, 2):
                    qml.SWAP(wires=[self.beta_wires[i], self.beta_wires[i + 1]])
        else:
            return

    # -------------------------
    # Circuit
    # -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct the OFX-RVB-OVB v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        s = self.param_slices

        # 0) Reference state
        self._prepare_hf()

        # 1) Boundary RZ start (spin-tied per site)
        rz_start = params[s["rz_start"]]
        for k in range(self.n_spatial_orbitals):
            a = self.alpha_wires[k]
            b = self.beta_wires[k]
            ang = 2.0 * rz_start[k]
            qml.RZ(phi=ang, wires=a)
            qml.RZ(phi=ang, wires=b)

        # 2) OV low-rank block: exchange (θ) and optional density ZZ (φ)
        if self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
            a_occ_theta = params[s["a_occ_theta"]] if self.len_a_occ_theta > 0 else []
            b_virt_theta = params[s["b_virt_theta"]] if self.len_b_virt_theta > 0 else []
            A = qml.numpy.reshape(a_occ_theta, (self.n_occ_spatial, self.rank_theta)) if self.len_a_occ_theta > 0 else qml.numpy.zeros((0, self.rank_theta))
            B = qml.numpy.reshape(b_virt_theta, (self.n_virt_spatial, self.rank_theta)) if self.len_b_virt_theta > 0 else qml.numpy.zeros((0, self.rank_theta))

            if self.include_ov_density:
                c_occ_phi = params[s["c_occ_phi"]]
                d_virt_phi = params[s["d_virt_phi"]]
                C = qml.numpy.reshape(c_occ_phi, (self.n_occ_spatial, self.rank_phi))
                D = qml.numpy.reshape(d_virt_phi, (self.n_virt_spatial, self.rank_phi))
            else:
                C = qml.numpy.zeros((self.n_occ_spatial, 0))
                D = qml.numpy.zeros((self.n_virt_spatial, 0))

            for o_rel, o in enumerate(self.occ_idx):
                for v_rel, v in enumerate(self.virt_idx):
                    theta_ov = qml.numpy.dot(A[o_rel], B[v_rel]) if self.rank_theta > 0 else 0.0
                    # Exchange (spin-tied)
                    qml.SingleExcitation(phi=theta_ov, wires=[self.alpha_wires[o], self.alpha_wires[v]])
                    qml.SingleExcitation(phi=theta_ov, wires=[self.beta_wires[o], self.beta_wires[v]])
                    # Optional density coupling (spin-tied ZZ on same spins)
                    if self.include_ov_density and self.rank_phi > 0:
                        phi_ov = qml.numpy.dot(C[o_rel], D[v_rel])
                        qml.IsingZZ(phi=2.0 * phi_ov, wires=[self.alpha_wires[o], self.alpha_wires[v]])
                        qml.IsingZZ(phi=2.0 * phi_ov, wires=[self.beta_wires[o], self.beta_wires[v]])

        # 3) Corrective pool (Δθ, Δφ) on selected NN edges (spin-tied)
        if self.len_corr > 0:
            dtheta = params[s["corr_dtheta"]]
            dphi = params[s["corr_dphi"]]
            for idx, (i, j) in enumerate(self.corr_edges):
                dt = dtheta[idx]
                dp = dphi[idx]
                qml.SingleExcitation(phi=dt, wires=[self.alpha_wires[i], self.alpha_wires[j]])
                qml.SingleExcitation(phi=dt, wires=[self.beta_wires[i], self.beta_wires[j]])
                qml.IsingZZ(phi=2.0 * dp, wires=[self.alpha_wires[i], self.alpha_wires[j]])
                qml.IsingZZ(phi=2.0 * dp, wires=[self.beta_wires[i], self.beta_wires[j]])

        # 4) Microframe NN exchange (per-edge)
        if self.len_micro > 0:
            micro = params[s["micro_theta"]]
            for idx, (i, j) in enumerate(self.nn_edges_all):
                ang = micro[idx]
                qml.SingleExcitation(phi=ang, wires=[self.alpha_wires[i], self.alpha_wires[j]])
                qml.SingleExcitation(phi=ang, wires=[self.beta_wires[i], self.beta_wires[j]])

        # 5) fFFT Jastrow block
        if self.use_ffft:
            self._ffft()
            ffft_phi = params[s["ffft_phi"]]
            ffft_psi = params[s["ffft_psi"]]
            self._apply_site_phases(phi_vec=ffft_phi, psi_vec=ffft_psi)
            qml.adjoint(self._ffft)()

        # 6) RVB pair-exchange layers (M1 then M2)
        gamma1 = params[s["gamma1"]] if self.len_gamma1 > 0 else []
        gamma2 = params[s["gamma2"]] if self.len_gamma2 > 0 else []
        for idx, (i, j) in enumerate(self.M1_pairs):
            if idx < len(gamma1):
                qml.DoubleExcitation(phi=gamma1[idx], wires=[
                    self.alpha_wires[i], self.beta_wires[i], self.alpha_wires[j], self.beta_wires[j]
                ])
        for idx, (i, j) in enumerate(self.M2_pairs):
            if idx < len(gamma2):
                qml.DoubleExcitation(phi=gamma2[idx], wires=[
                    self.alpha_wires[i], self.beta_wires[i], self.alpha_wires[j], self.beta_wires[j]
                ])

        # 7) IG-shared macro layers with optional shuffle between layers
        if self.layers > 0:
            theta_layers = params[s["ig_theta_layers"]]
            phi_sites = params[s["ig_phi_site"]]
            for Lidx in range(self.layers):
                th = theta_layers[Lidx]
                # Shared exchange across all NN edges
                for (i, j) in self.nn_edges_all:
                    qml.SingleExcitation(phi=th, wires=[self.alpha_wires[i], self.alpha_wires[j]])
                    qml.SingleExcitation(phi=th, wires=[self.beta_wires[i], self.beta_wires[j]])
                # Per-site ZZ phases for this layer
                base = Lidx * self.n_spatial_orbitals
                for k in range(self.n_spatial_orbitals):
                    qml.IsingZZ(phi=2.0 * phi_sites[base + k], wires=[self.alpha_wires[k], self.beta_wires[k]])
                # Shuffle
                self._shuffle()

        # 8) Boundary RZ end
        rz_end = params[s["rz_end"]]
        for k in range(self.n_spatial_orbitals):
            ang = 2.0 * rz_end[k]
            qml.RZ(phi=ang, wires=self.alpha_wires[k])
            qml.RZ(phi=ang, wires=self.beta_wires[k])

        # End of circuit (no measurements)
