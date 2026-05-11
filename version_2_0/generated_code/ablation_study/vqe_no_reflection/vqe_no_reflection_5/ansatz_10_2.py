from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class T2RWCOMM2SAltAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Rotating Weighted Commutator, Two-Scale Irrep-Bias, and Alternating FSN (T2-RWCOMM-2S-Alt).

    Auto-configures ranks and feature bases from system size, preserves particle and spin symmetries,
    and prepares the HF reference state.

    Hyperparameters are set to robust defaults but can be overridden.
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
        lambda_dist: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # System sizes using allowed methods
        try:
            self.n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            self.n_spin_orb = int(self.n_qubits)
        self.n_spatial = max(1, self.n_spin_orb // 2)

        # Electrons: prefer active if available
        ne_act = 0
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne_act = 0
        if ne_act > 0:
            self.n_electrons = ne_act
        else:
            try:
                self.n_electrons = int(self.hamiltonian.get_electrons())
            except Exception:
                # fallback: closed shell estimate
                self.n_electrons = min(self.n_spin_orb, 2 * max(1, self.n_spatial // 2))

        # Irrep partition heuristic: even/odd spatial labels
        if num_irreps is None:
            self.n_irreps = 2 if self.n_spatial >= 4 else 1
        else:
            self.n_irreps = max(1, int(num_irreps))
        self.irrep_of_spatial = [p % self.n_irreps for p in range(self.n_spatial)]

        # Distance matrix on spatial grid (index distance proxy)
        self._dist_mat = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                self._dist_mat[p, q] = abs(p - q)
        self._dist_scale = max(1.0, float(_np.max(self._dist_mat)))

        # Build kernel for low-rank modes: K_{pq} = 1/(1+|p-q|)
        K = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                K[p, q] = 1.0 / (1.0 + abs(p - q))
        evals, evecs = _np.linalg.eigh(K)
        order = _np.argsort(evals)[::-1]
        evecs = evecs[:, order]

        # Default ranks based on floors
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

        # Select modes for geminal
        self.u_modes = evecs[:, : self.R_g]  # (n_spatial, R_g)

        # Bins and XY_B modes
        default_B = min(6, int(math.ceil(math.sqrt(self.n_spatial))) + 1)
        if self.n_spatial >= 8:
            default_B = max(4, default_B)
        self.B = max(1, int(bins_B)) if bins_B is not None else default_B
        default_M = min(6, max(1, int(math.ceil(math.log2(max(2, self.n_spatial))))))
        self.M = max(1, int(modes_M)) if modes_M is not None else default_M

        # Commutator usage condition and depth
        self.homo_lumo_gap = homo_lumo_gap
        cond_gate = (self.homo_lumo_gap is not None and self.homo_lumo_gap <= 0.25) or (self.R_g > 2)
        self.use_comm = bool(cond_gate) if use_commutator_gate is None else bool(use_commutator_gate)
        if depth is not None:
            self.L = max(1, int(depth))
        else:
            self.L = 3 if cond_gate else 2

        # Lambda for distance weights
        self.lambda_dist = float(lambda_dist)

        # Spatial pairs and irrep block bookkeeping
        self.spatial_pairs: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        self.block_pairs: List[Tuple[int, int]] = []
        for I in range(self.n_irreps):
            for J in range(I, self.n_irreps):
                self.block_pairs.append((I, J))
        self.block_pair_to_index: Dict[Tuple[int, int], int] = {ij: k for k, ij in enumerate(self.block_pairs)}

        # Median distance thresholds per block
        self.dstar: List[float] = [0.0 for _ in self.block_pairs]
        for k, (I, J) in enumerate(self.block_pairs):
            dists = []
            for (p, q) in self.spatial_pairs:
                bi = self.irrep_of_spatial[p]
                bj = self.irrep_of_spatial[q]
                ii, jj = (bi, bj) if bi <= bj else (bj, bi)
                if (ii, jj) == (I, J):
                    dists.append(self._dist_mat[p, q])
            self.dstar[k] = float(_np.median(_np.array(dists))) if len(dists) > 0 else 1.0

        # XY_A basis matrices W_k(u,v) using Gaussian kernels across multiple length-scales
        self.W_xyA: List[_np.ndarray] = []
        maxd = float(self._dist_scale) if self.n_spatial > 1 else 1.0
        # choose R length-scales spanning short to long range
        ell_list = [max(0.5, (maxd / 3.0) * (0.7 ** k)) for k in range(self.R)]
        for r in range(self.R):
            W = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
            ell = ell_list[r] if ell_list[r] > 0.0 else 1.0
            for p, q in self.spatial_pairs:
                d = self._dist_mat[p, q]
                val = math.exp(-(d * d) / (2.0 * ell * ell))
                W[p, q] = val
                W[q, p] = val
            self.W_xyA.append(W)

        # Feature centers and widths for ZZ and XY_B
        self.Phi_centers = _np.linspace(0.0, maxd, num=self.B)
        self.Phi_width = 0.75 + 0.25 * maxd
        self.Psi_centers = _np.linspace(0.0, maxd, num=self.M)
        self.Psi_width = 0.75 + 0.25 * maxd

        # Parameter layout per layer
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
            # ZZ Jastrow: gammas for each block pair and bin
            sl["zz_bins"] = (offset, offset + self.B * nb_block_pairs)
            offset += self.B * nb_block_pairs
            # Commutator a,b if enabled
            if self.use_comm:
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

    def _gauss_bins(self, d: float, centers: _np.ndarray, width: float) -> List[float]:
        inv = 1.0 / max(1e-8, width)
        return [math.exp(-0.5 * ((d - c) * inv) ** 2) for c in centers]

    def _theta_xyB(self, p: int, q: int, betas: qml.numpy.ndarray) -> qml.numpy.ndarray:
        d = float(self._dist_mat[p, q])
        feats = self._gauss_bins(d=d, centers=self.Psi_centers, width=self.Psi_width)
        acc = 0.0
        for m in range(self.M):
            acc = acc + betas[m] * feats[m]
        return acc

    def _theta_xyA(self, p: int, q: int, betasA: qml.numpy.ndarray, biasA: qml.numpy.ndarray) -> qml.numpy.ndarray:
        d = float(self._dist_mat[p, q])
        # spectral component
        acc = 0.0
        for k in range(self.R):
            acc = acc + betasA[k] * self.W_xyA[k][p, q]
        # two-scale bias per block
        ij = self._block_pair_index(p, q)
        dstar = self.dstar[ij]
        is_short = d < dstar
        bias_short = biasA[2 * ij]
        bias_long = biasA[2 * ij + 1]
        acc = acc + (bias_short if is_short else bias_long)
        return acc

    def _phi_zz(self, p: int, q: int, gammasIJ: qml.numpy.ndarray) -> qml.numpy.ndarray:
        ij = self._block_pair_index(p, q)
        base = ij * self.B
        d = float(self._dist_mat[p, q])
        feats = self._gauss_bins(d=d, centers=self.Phi_centers, width=self.Phi_width)
        acc = 0.0
        for b in range(self.B):
            acc = acc + gammasIJ[base + b] * feats[b]
        return acc

    def _comm_pairs_for_layer(self, ell: int) -> List[Tuple[int, int]]:
        # Rotating matchings within each irrep block: pair consecutive orbitals with layer-dependent offset
        pairs: List[Tuple[int, int]] = []
        for I in range(self.n_irreps):
            idxs = [p for p in range(self.n_spatial) if self.irrep_of_spatial[p] == I]
            if len(idxs) < 2:
                continue
            # rotation offset for this layer
            off = ell % 2
            start = off if off < len(idxs) else 0
            # build greedy non-overlapping pairs
            j = start
            used = set()
            while j + 1 < len(idxs):
                a = idxs[j]
                b = idxs[j + 1]
                if (a not in used) and (b not in used):
                    pairs.append((a, b))
                    used.add(a)
                    used.add(b)
                j += 2
            # If offset caused last index unused and there is an alternative, try shift by 1
            if len(pairs) == 0 and len(idxs) >= 2:
                for k in range(0, len(idxs) - 1, 2):
                    pairs.append((idxs[k], idxs[k + 1]))
        return pairs

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-RWCOMM-2S-Alt ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized with shape (n_params,).
        """
        # Prepare HF reference by filling the lowest spin orbitals
        occ = int(min(self.n_electrons, self.n_spin_orb))
        for w in range(occ):
            if w < self.n_qubits:
                qml.PauliX(wires=w)

        # Layers
        for ell in range(self.L):
            sl = self.layer_slices[ell]
            s_vec = params[slice(sl["pair_s"][0], sl["pair_s"][1])]
            t_vec = params[slice(sl["pair_t"][0], sl["pair_t"][1])]
            gammasIJ = params[slice(sl["zz_bins"][0], sl["zz_bins"][1])]
            comm_has = sl["comm_ab"][1] > sl["comm_ab"][0]
            if comm_has:
                a_param = params[sl["comm_ab"][0]]
                b_param = params[sl["comm_ab"][0] + 1]
            xyA_beta = params[slice(sl["xyA_beta"][0], sl["xyA_beta"][1])]
            xyA_bias = params[slice(sl["xyA_bias"][0], sl["xyA_bias"][1])]
            xyB_beta = params[slice(sl["xyB_beta"][0], sl["xyB_beta"][1])]

            # 1) U_pair: AGP-like same-spin XY and intra-pair ZZ combo
            for (p, q) in self.spatial_pairs:
                # Low-rank sums for kappa and lambda
                kappa = 0.0
                lam = 0.0
                for k in range(self.R_g):
                    up = self.u_modes[p, k]
                    uq = self.u_modes[q, k]
                    kappa = kappa + s_vec[k] * (up * uq)
                    lam = lam + t_vec[k] * (up * uq)
                pa = 2 * p
                qa = 2 * q
                pb = 2 * p + 1
                qb = 2 * q + 1
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=2.0 * kappa, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=2.0 * kappa, wires=[pb, qb])
                # ZZ combo: +ZpαZpβ, +ZqαZqβ, -ZpαZqβ, -ZpβZqα
                if pa < self.n_qubits and pb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * lam, wires=[pa, pb])
                if qa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * lam, wires=[qa, qb])
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=+0.5 * lam, wires=[pa, qb])
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=+0.5 * lam, wires=[pb, qa])

            # 2) U_ZZ: irrep-aware binned ZZ Jastrow
            for (p, q) in self.spatial_pairs:
                ph = self._phi_zz(p=p, q=q, gammasIJ=gammasIJ)
                pa = 2 * p
                qa = 2 * q
                pb = 2 * p + 1
                qb = 2 * q + 1
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pb, qb])
                if pa < self.n_qubits and qb < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pa, qb])
                if pb < self.n_qubits and qa < self.n_qubits:
                    qml.IsingZZ(phi=-0.5 * ph, wires=[pb, qa])

            # 3) U_comm,w: rotating weighted commutator
            if comm_has:
                comm_pairs = self._comm_pairs_for_layer(ell=ell)

                def _apply_A() -> None:
                    for (u, v) in comm_pairs:
                        ua = 2 * u
                        ub = 2 * u + 1
                        va = 2 * v
                        vb = 2 * v + 1
                        # Each term contributes exp(i a/4 Z.Z) -> IsingZZ with phi = -a/2
                        if ua < self.n_qubits and va < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a_param, wires=[ua, va])
                        if ua < self.n_qubits and vb < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a_param, wires=[ua, vb])
                        if ub < self.n_qubits and va < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a_param, wires=[ub, va])
                        if ub < self.n_qubits and vb < self.n_qubits:
                            qml.IsingZZ(phi=-0.5 * a_param, wires=[ub, vb])

                def _apply_B() -> None:
                    for (u, v) in comm_pairs:
                        d = float(self._dist_mat[u, v])
                        ij = self._block_pair_index(u, v)
                        dstar = self.dstar[ij]
                        w_d = math.exp(self.lambda_dist * (d - dstar))
                        ua = 2 * u
                        va = 2 * v
                        ub = 2 * u + 1
                        vb = 2 * v + 1
                        if ua < self.n_qubits and va < self.n_qubits:
                            qml.IsingXY(phi=2.0 * b_param * w_d, wires=[ua, va])
                        if ub < self.n_qubits and vb < self.n_qubits:
                            qml.IsingXY(phi=2.0 * b_param * w_d, wires=[ub, vb])

                _apply_A()
                _apply_B()
                qml.adjoint(_apply_A)()

            # 4) U_XY_A,2S: spectral + two-scale bias, same-spin; alternate FSN ordering
            order_xyA = self.spatial_pairs if (ell % 2 == 0) else list(reversed(self.spatial_pairs))
            for (p, q) in order_xyA:
                thetaA = self._theta_xyA(p=p, q=q, betasA=xyA_beta, biasA=xyA_bias)
                pa = 2 * p
                qa = 2 * q
                pb = 2 * p + 1
                qb = 2 * q + 1
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaA, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaA, wires=[pb, qb])

            # 5) U_XY_B: feature-binned XY; orientation opposite to XY_A
            order_xyB = list(reversed(self.spatial_pairs)) if (ell % 2 == 0) else self.spatial_pairs
            for (p, q) in order_xyB:
                thetaB = self._theta_xyB(p=p, q=q, betas=xyB_beta)
                pa = 2 * p
                qa = 2 * q
                pb = 2 * p + 1
                qb = 2 * q + 1
                if pa < self.n_qubits and qa < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaB, wires=[pa, qa])
                if pb < self.n_qubits and qb < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaB, wires=[pb, qb])
