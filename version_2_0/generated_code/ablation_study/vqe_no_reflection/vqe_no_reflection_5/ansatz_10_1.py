from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
import warnings as _warnings

# Suppress specific NumPy 2.0 deprecation warnings originating from autograd wrappers
_warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class T2COMM2SGJAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Gated Commutator Sandwich, Two-Scale Irrep-Bias for XY_A, and Global Low-Rank Jastrow (T2-COMM-2S-GJ).

    Automatically configures ranks and feature bases from system size (spin orbitals),
    preserves particle number and spin symmetries, and prepares the HF reference state.

    Hyperparameters are auto-set to robust defaults; all can be overridden.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: Optional[int] = None,
        homo_lumo_gap: Optional[float] = None,
        use_commutator_gate: Optional[bool] = None,
        rank_geminal: Optional[int] = None,
        rank_xyA: Optional[int] = None,
        bins_B: Optional[int] = None,
        modes_M: Optional[int] = None,
        num_irreps: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Basic system sizes
        try:
            self.n_spin_orb = self.hamiltonian.get_spin_orbitals()
        except Exception:
            self.n_spin_orb = self.n_qubits
        self.n_spin_orb = int(self.n_spin_orb)
        self.n_spatial = max(1, self.n_spin_orb // 2)

        # Electrons: prefer active if available
        ne_act = 0
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne_act = 0
        if ne_act and ne_act > 0:
            self.n_electrons = ne_act
        else:
            try:
                self.n_electrons = int(self.hamiltonian.get_electrons())
            except Exception:
                # fallback: closed shell estimate
                self.n_electrons = min(self.n_spin_orb, 2 * max(1, self.n_spatial // 2))

        # Irrep partition: simple even/odd spatial orbitals mapping by default
        if num_irreps is None:
            self.n_irreps = 2 if self.n_spatial >= 4 else 1
        else:
            self.n_irreps = max(1, int(num_irreps))
        self.irrep_of_spatial = [p % self.n_irreps for p in range(self.n_spatial)]

        # Pair features: distances on spatial index grid
        self._dist_mat = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                self._dist_mat[p, q] = abs(p - q)
        self._dist_scale = max(1.0, _np.max(self._dist_mat))

        # Low-rank modes for geminal and Jastrow: eigenvectors of kernel 1/(1+|p-q|)
        K = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                K[p, q] = 1.0 / (1.0 + abs(p - q))
        evals, evecs = _np.linalg.eigh(K)
        order = _np.argsort(evals)[::-1]
        evecs = evecs[:, order]

        # Default ranks based on N_spatial
        if self.n_spatial >= 10:
            cap_g = 6
            cap_r = 6
        else:
            cap_g = 4
            cap_r = 4
        default_Rg = min(cap_g, max(2, 3 if self.n_spatial >= 6 else 2))
        default_R = min(cap_r, max(2, 3 if self.n_spatial >= 6 else 2))
        self.R_g = max(1, int(rank_geminal)) if rank_geminal is not None else default_Rg
        self.R = max(2, int(rank_xyA)) if rank_xyA is not None else default_R

        # Select top modes for geminal
        self.u_modes = evecs[:, : self.R_g]  # shape (n_spatial, R_g)
        # Top mode for global Jastrow
        self.u1 = evecs[:, 0]

        # Bins and XY_B modes
        default_B = min(6, int(math.ceil(math.sqrt(self.n_spatial))) + 1)
        if self.n_spatial >= 8:
            default_B = max(4, default_B)
        self.B = max(1, int(bins_B)) if bins_B is not None else default_B
        default_M = min(6, max(1, int(math.ceil(math.log2(max(2, self.n_spatial))))))
        self.M = max(1, int(modes_M)) if modes_M is not None else default_M

        # HOMO-LUMO gap and commutator gate
        self.homo_lumo_gap = homo_lumo_gap
        cond_flat = (self.homo_lumo_gap is not None and self.homo_lumo_gap <= 0.25) or (self.R_g > 2)
        if use_commutator_gate is None:
            self.use_comm = bool(cond_flat)
        else:
            self.use_comm = bool(use_commutator_gate)

        # Depth L default
        if depth is not None:
            self.L = int(depth)
        else:
            self.L = 3 if cond_flat else 2
        self.L = max(1, self.L)

        # Build spatial pairs and irrep block-pairs
        self.spatial_pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        # Map block pair index (I<=J)
        self.block_pairs: List[Tuple[int, int]] = []
        for I in range(self.n_irreps):
            for J in range(I, self.n_irreps):
                self.block_pairs.append((I, J))
        self.block_pair_to_index: Dict[Tuple[int, int], int] = {ij: k for k, ij in enumerate(self.block_pairs)}

        # d* thresholds (median distance) per irrep block pair
        self.dstar: List[float] = [0.0 for _ in self.block_pairs]
        for k, (I, J) in enumerate(self.block_pairs):
            dists = []
            for (p, q) in self.spatial_pairs:
                bi = self.irrep_of_spatial[p]
                bj = self.irrep_of_spatial[q]
                ii, jj = (bi, bj) if bi <= bj else (bj, bi)
                if (ii, jj) == (I, J):
                    dists.append(self._dist_mat[p, q])
            if len(dists) == 0:
                self.dstar[k] = 1.0
            else:
                self.dstar[k] = float(_np.median(_np.array(dists)))

        # XY_A basis matrices W_k(u,v) using Gaussian kernels with multiple length scales
        # Precompute symmetric matrices on spatial pairs
        self.W_xyA: List[_np.ndarray] = []
        # choose R length scales between short and long range
        if self.n_spatial > 1:
            maxd = float(self._dist_scale)
        else:
            maxd = 1.0
        # Spread length-scales
        ell_list = [max(0.5, (maxd / 3.0) * (0.7 ** k)) for k in range(self.R)]
        for r in range(self.R):
            W = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
            ell = ell_list[r]
            if ell <= 0:
                ell = 1.0
            for p, q in self.spatial_pairs:
                d = self._dist_mat[p, q]
                val = math.exp(-(d * d) / (2.0 * ell * ell))
                W[p, q] = val
                W[q, p] = val
            self.W_xyA.append(W)

        # Feature bins centers and widths for ZZ (Phi_b) and XY_B (Psi_m)
        # Use simple Gaussian bumps over distance; widths scale with system size
        self.Phi_centers = _np.linspace(0.0, maxd, num=self.B)
        self.Phi_width = 0.75 + 0.25 * maxd
        self.Psi_centers = _np.linspace(0.0, maxd, num=self.M)
        self.Psi_width = 0.75 + 0.25 * maxd

        # Perfect matching for commutator: greedy pairs (0,1),(2,3),...
        self.comm_pairs: List[Tuple[int, int]] = []
        for p in range(0, self.n_spatial - 1, 2):
            self.comm_pairs.append((p, p + 1))
        # If odd spatial orbitals, last one left unmatched -> ignored

        # Parameter bookkeeping per layer
        self.layer_slices: List[Dict[str, Tuple[int, int]]] = []
        offset = 0
        nb_block_pairs = len(self.block_pairs)
        for _ in range(self.L):
            sl: Dict[str, Tuple[int, int]] = {}
            # Geminal s_k and t_k
            sl["pair_s"] = (offset, offset + self.R_g)
            offset += self.R_g
            sl["pair_t"] = (offset, offset + self.R_g)
            offset += self.R_g
            # ZZ Jastrow: gammas for each block pair and bin + one global
            sl["zz_bins"] = (offset, offset + self.B * nb_block_pairs)
            offset += self.B * nb_block_pairs
            sl["zz_glob"] = (offset, offset + 1)
            offset += 1
            # Commutator a,b if used
            if self.use_comm and len(self.comm_pairs) > 0:
                sl["comm_ab"] = (offset, offset + 2)
                offset += 2
            else:
                sl["comm_ab"] = (offset, offset)
            # XY_A: R coefficients + 2 per block pair (short/long)
            sl["xyA_beta"] = (offset, offset + self.R)
            offset += self.R
            sl["xyA_bias"] = (offset, offset + 2 * nb_block_pairs)
            offset += 2 * nb_block_pairs
            # XY_B: M coefficients
            sl["xyB_beta"] = (offset, offset + self.M)
            offset += self.M
            self.layer_slices.append(sl)

        self.n_params = offset

    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _block_pair_index(self, p: int, q: int) -> int:
        bi = self.irrep_of_spatial[p]
        bj = self.irrep_of_spatial[q]
        I, J = (bi, bj) if bi <= bj else (bj, bi)
        return self.block_pair_to_index[(I, J)]

    def _phi_bins_value(self, d: float, centers: _np.ndarray, width: float) -> List[float]:
        # Gaussian radial basis over distance only
        vals = []
        inv = 1.0 / max(1e-8, width)
        for c in centers:
            z = (d - c) * inv
            vals.append(math.exp(-0.5 * z * z))
        return vals

    def _theta_xyB(self, p: int, q: int, betas: _np.ndarray) -> float:
        d = float(self._dist_mat[p, q])
        feats = self._phi_bins_value(d=d, centers=self.Psi_centers, width=self.Psi_width)
        acc = 0.0
        for m in range(self.M):
            acc += betas[m] * feats[m]
        return acc

    def _theta_xyA(self, p: int, q: int, betasA: _np.ndarray, biasA: _np.ndarray) -> float:
        # betasA length R, biasA length 2*nb_block_pairs [short, long per blockpair]
        d = float(self._dist_mat[p, q])
        # spectral part
        acc = 0.0
        for k in range(self.R):
            acc += betasA[k] * self.W_xyA[k][p, q]
        # two-scale bias per block pair
        ij = self._block_pair_index(p, q)
        dstar = self.dstar[ij]
        short = d < dstar
        bias_short = biasA[2 * ij]
        bias_long = biasA[2 * ij + 1]
        acc += bias_short if short else bias_long
        return acc

    def _phi_zz(self, p: int, q: int, gammasIJ: _np.ndarray, gamma_glob: float) -> float:
        # Build φ(u,v) = Σ_b γ_{b,IJ} Φ_b(dist) + γ_glob u1(p)u1(q)
        ij = self._block_pair_index(p, q)
        base_idx = ij * self.B
        d = float(self._dist_mat[p, q])
        feats = self._phi_bins_value(d=d, centers=self.Phi_centers, width=self.Phi_width)
        acc = 0.0
        for b in range(self.B):
            acc += gammasIJ[base_idx + b] * feats[b]
        acc += gamma_glob * self.u1[p] * self.u1[q]
        return acc

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-COMM-2S-GJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): 1D array of trainable parameters with shape (n_params,).
        """
        # Prepare HF reference |HF> by filling the lowest spin orbitals
        occ = int(min(self.n_electrons, self.n_spin_orb))
        for w in range(occ):
            qml.PauliX(wires=w)

        # Apply layers U^(ℓ) right-to-left as defined; here we code left-to-right per loop order
        for ell in range(self.L):
            sl = self.layer_slices[ell]
            # Extract parameters for this layer
            s_slice = slice(sl["pair_s"][0], sl["pair_s"][1])
            t_slice = slice(sl["pair_t"][0], sl["pair_t"][1])
            s_vec = params[s_slice]
            t_vec = params[t_slice]

            zz_slice = slice(sl["zz_bins"][0], sl["zz_bins"][1])
            gammasIJ = params[zz_slice]
            gamma_glob = params[sl["zz_glob"][0]] if sl["zz_glob"][1] > sl["zz_glob"][0] else 0.0

            comm_a = None
            comm_b = None
            if sl["comm_ab"][1] > sl["comm_ab"][0]:
                comm_a = params[sl["comm_ab"][0]]
                comm_b = params[sl["comm_ab"][0] + 1]

            xyA_beta = params[slice(sl["xyA_beta"][0], sl["xyA_beta"][1])]
            xyA_bias = params[slice(sl["xyA_bias"][0], sl["xyA_bias"][1])]
            xyB_beta = params[slice(sl["xyB_beta"][0], sl["xyB_beta"][1])]

            # 1) U_pair: geminal XY per spin and intra-pair ZZ combination
            # κ_{pq} = Σ_k s_k u_k(p)u_k(q); λ_{pq} analog with t_k
            for (p, q) in self.spatial_pairs:
                # Low-rank sums
                kappa = 0.0
                lam = 0.0
                for k in range(self.R_g):
                    up = float(self.u_modes[p, k])
                    uq = float(self.u_modes[q, k])
                    kappa += s_vec[k] * up * uq
                    lam += t_vec[k] * up * uq
                # Same-spin XY
                pa = self._alpha(p)
                qa = self._alpha(q)
                pb = self._beta(p)
                qb = self._beta(q)
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=2.0 * kappa, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=2.0 * kappa, wires=[pb, qb])
                # ZZ combination: +ZpαZpβ, +ZqαZqβ, -ZpαZqβ, -ZpβZqα, each with λ/4 in exponent
                # Map to qml.IsingZZ: exp(-i phi/2 Z.Z) = exp(i λ/4 Z.Z) -> phi = -λ/2 for + terms, +λ/2 for - terms
                if pa < self.n_qubits and pb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * lam, wires=[pa, pb])
                if qa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * lam, wires=[qa, qb])
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=+0.5 * lam, wires=[pa, qb])
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=+0.5 * lam, wires=[pb, qa])

            # 2) U_ZZ,glob: ZZ binned with one global low-rank mode
            # Apply to αα, ββ, and αβ with shared parameters
            for (p, q) in self.spatial_pairs:
                ph = self._phi_zz(p=p, q=q, gammasIJ=gammasIJ, gamma_glob=gamma_glob)
                pa = self._alpha(p)
                qa = self._alpha(q)
                pb = self._beta(p)
                qb = self._beta(q)
                # αα
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pa, qa])
                # ββ
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pb, qb])
                # αβ
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pa, qb])
                # βα (mirror not needed due to symmetry, but keep for connectivity completeness)
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pb, qa])

            # 3) U_comm: gated commutator sandwich between ZZ and XY_A
            if comm_a is not None and comm_b is not None and len(self.comm_pairs) > 0:
                a = comm_a
                b = comm_b

                def _apply_A() -> None:
                    for (p, q) in self.comm_pairs:
                        pa = self._alpha(p)
                        qa = self._alpha(q)
                        pb = self._beta(p)
                        qb = self._beta(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a, wires=[pa, qa])
                        if pa < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a, wires=[pa, qb])
                        if pb < self.n_qubits and qa < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a, wires=[pb, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a, wires=[pb, qb])

                def _apply_B() -> None:
                    for (p, q) in self.comm_pairs:
                        pa = self._alpha(p)
                        qa = self._alpha(q)
                        pb = self._beta(p)
                        qb = self._beta(q)
                        if pa < self.n_qubits and qa < self.n_qubits:
                            qml.IsingXY(phi=2.0 * b, wires=[pa, qa])
                        if pb < self.n_qubits and qb < self.n_qubits:
                            qml.IsingXY(phi=2.0 * b, wires=[pb, qb])

                _apply_A()
                _apply_B()
                qml.adjoint(_apply_A)()

            # 4) U_XY_A,2S: spectral Gaussian with two-scale irrep-bias, same-spin only
            # Alternate FSN orientation across layers
            order_xyA = self.spatial_pairs if (ell % 2 == 0) else list(reversed(self.spatial_pairs))
            for (p, q) in order_xyA:
                thetaA = self._theta_xyA(p=p, q=q, betasA=xyA_beta, biasA=xyA_bias)
                pa = self._alpha(p)
                qa = self._alpha(q)
                pb = self._beta(p)
                qb = self._beta(q)
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaA, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaA, wires=[pb, qb])

            # 5) U_XY_B: feature-binned Gaussian, same-spin only, alternate orientation opposite to XY_A
            order_xyB = list(reversed(self.spatial_pairs)) if (ell % 2 == 0) else self.spatial_pairs
            for (p, q) in order_xyB:
                thetaB = self._theta_xyB(p=p, q=q, betas=xyB_beta)
                pa = self._alpha(p)
                qa = self._alpha(q)
                pb = self._beta(p)
                qb = self._beta(q)
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaB, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaB, wires=[pb, qb])
