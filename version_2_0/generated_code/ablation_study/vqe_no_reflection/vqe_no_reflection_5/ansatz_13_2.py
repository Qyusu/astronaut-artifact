from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import math


class T2DWCommZ2SNGSAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Neutral Geminal Rebalance, Distance-Weighted Commutator,
    and Zero-Mean 2-Scale Bias (T2-DWComm-Z2S-NGS).

    Device- and size-independent implementation with symmetry-safe defaults.

    Args:
        device: Quantum device wrapper
        hamiltonian: Molecular Hamiltonian
        L: Depth (macro-layers). If None, auto: 3 if strong correlation, else 2. Default None.
        comm_eta_w: Weight mixing factor in commutator matching S = |F| + eta_w |M_pair|. Default 0.3.
        comm_lambda_d: Distance exponent scaling for commutator weights w_d = exp(lambda_d*(dist-d*)). Default 1.0.
        enable_comm: Force-enable/disable commutator. If None, gated by heuristic. Default None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        comm_eta_w: float = 0.3,
        comm_lambda_d: float = 1.0,
        enable_comm: bool | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed accessors)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = n_spin_orb if n_spin_orb > 0 else self.n_qubits
        self.n_spin_orbitals = min(self.n_spin_orbitals, self.n_qubits)
        self.n_spatial: int = max(0, self.n_spin_orbitals // 2)

        n_e_tot = int(self.hamiltonian.get_active_electrons())
        if n_e_tot <= 0:
            n_e_tot = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(n_e_tot, self.n_qubits))

        # Hyperparameters
        self.comm_eta_w: float = float(comm_eta_w)
        self.comm_lambda_d: float = float(comm_lambda_d)

        # Spatial orbitals and pairs
        self.spatial_indices = list(range(self.n_spatial))
        self.spatial_pairs: list[tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs: int = len(self.spatial_pairs)

        # Surrogate features (geometry/energies) from indices only
        if self.n_spatial >= 2:
            raw_dists = np.array([abs(p - q) for (p, q) in self.spatial_pairs], dtype=float)
            max_d = float(np.max(raw_dists))
            d_norm = raw_dists / max(1.0, max_d)
            g_norm = d_norm.copy()
        else:
            raw_dists = np.zeros((0,), dtype=float)
            d_norm = np.zeros((0,), dtype=float)
            g_norm = np.zeros((0,), dtype=float)
        self._raw_dists = raw_dists

        # Dense kernels to emulate |J-K| (M_pair) and |F| spectra
        if self.n_spatial > 0:
            M_pair = np.zeros((self.n_spatial, self.n_spatial), dtype=float)
            F_abs = np.zeros_like(M_pair)
            for i in range(self.n_spatial):
                for j in range(self.n_spatial):
                    if i == j:
                        continue
                    dij = abs(i - j)
                    M_pair[i, j] = 1.0 / (1.0 + dij) + 0.5 / (1.0 + dij)
                    F_abs[i, j] = 1.0 / (1.0 + dij) + 0.25 / (1.0 + dij * dij)
        else:
            M_pair = np.zeros((0, 0), dtype=float)
            F_abs = np.zeros((0, 0), dtype=float)

        # Low-rank modes for pair AGP (R_g)
        if self.n_spatial >= 2:
            evals, evecs = np.linalg.eigh((M_pair + M_pair.T) * 0.5)
            idx = np.argsort(evals)[::-1]
            evals, evecs = evals[idx], evecs[:, idx]
            total = np.sum(np.abs(evals)) + 1e-12
            cap = 6 if self.n_spatial >= 10 else 4
            thresh = 0.99 if self.n_spatial >= 10 else 0.95
            cum = np.cumsum(np.abs(evals)) / total
            r = int(np.searchsorted(cum, thresh) + 1)
            r = max(1, min(cap, r, self.n_spatial))
            self.R_g = r
            self.u_modes = evecs[:, : self.R_g].T  # (R_g, n_spatial)
        elif self.n_spatial == 1:
            self.R_g = 1
            self.u_modes = np.ones((1, 1), dtype=float)
        else:
            self.R_g = 1
            self.u_modes = np.zeros((1, 0), dtype=float)

        # Spectral XY_A modes (R) from F_abs
        if self.n_spatial >= 2:
            fevals, fevecs = np.linalg.eigh((F_abs + F_abs.T) * 0.5)
            fidx = np.argsort(fevals)[::-1]
            fevals, fevecs = fevals[fidx], fevecs[:, fidx]
            capR = min(6 if self.n_spatial >= 10 else 4, self.n_spatial)
            s1 = float(fevals[0]) if fevals.size > 0 else 1.0
            s_cap = float(fevals[min(capR - 1, len(fevals) - 1)]) if fevals.size > 0 else 1.0
            flat = (s_cap / s1) if s1 != 0.0 else 1.0
            threshR = 0.99 if (self.n_spatial >= 10 and flat > 0.6) else 0.95
            totalF = np.sum(np.abs(fevals)) + 1e-12
            cumF = np.cumsum(np.abs(fevals)) / totalF
            rR = int(np.searchsorted(cumF, threshR) + 1)
            rR = max(2, min(capR, rR)) if self.n_spatial >= 2 else 0
            self.R = rR
            self.W_modes = fevecs[:, : self.R].T  # (R, n_spatial)
        else:
            self.R = 0
            self.W_modes = np.zeros((0, 0), dtype=float)

        # Feature-binned sizes
        self.B: int = min(6, int(math.ceil(math.sqrt(max(self.n_spatial, 1)))) + 1)
        if self.n_spatial >= 8:
            self.B = max(self.B, 4)
        self.M: int = min(6, int(math.ceil(math.log2(max(self.n_spatial, 1)))) if self.n_spatial > 1 else 1)
        self.M = max(self.M, 1)

        # Precompute feature maps per pair and persistent pair=>index map
        self.pair_to_index: dict[tuple[int, int], int] = {
            pair: i for i, pair in enumerate(self.spatial_pairs)
        }

        # ZZ features Φ_b(dist, Δε): product of Gaussians on normalized distance and gap
        if self.n_pairs > 0 and self.B > 0:
            centers = np.linspace(0.0, 1.0, num=self.B)
            sigma = 0.25
            zz_feats = []
            for di, gi in zip(d_norm, g_norm):
                zz_feats.append(
                    np.exp(-((di - centers) ** 2) / (sigma**2))
                    * np.exp(-((gi - centers) ** 2) / (sigma**2))
                )
            self.zz_features = np.stack(zz_feats, axis=0)  # (n_pairs, B)
        else:
            self.zz_features = np.zeros((self.n_pairs, self.B), dtype=float)

        # XY_B features Ψ_m(dist, Δε, irrep) -> use triangular bins on distance
        if self.n_pairs > 0 and self.M > 0:
            centers_b = np.linspace(0.0, 1.0, num=self.M)
            width = 1.0 / max(self.M - 1, 1)
            feats_b = []
            for di in d_norm:
                vals = [max(0.0, 1.0 - abs(di - c) / width) for c in centers_b]
                feats_b.append(vals)
            self.xyb_features = np.stack(feats_b, axis=0)  # (n_pairs, M)
        else:
            self.xyb_features = np.zeros((self.n_pairs, self.M), dtype=float)

        # XY_A zero-mean two-scale bias coefficients per pair (based on median raw distance)
        if self.n_pairs > 0:
            d_star = float(np.median(self._raw_dists)) if self._raw_dists.size > 0 else 0.0
            n_short = int(np.sum(self._raw_dists < d_star))
            n_tot = max(1, len(self._raw_dists))
            n_long = n_tot - n_short
            if n_short == 0 and n_long == 0:
                n_short, n_long = 1, 1
                n_tot = 2
            elif n_short == 0:
                n_short, n_long = 1, n_long
                n_tot = n_short + n_long
            elif n_long == 0:
                n_long, n_short = 1, n_short
                n_tot = n_short + n_long
            c_short = float(n_long) / float(n_tot)
            c_long = -float(n_short) / float(n_tot)
            coeffs = {}
            for (p, q), d in zip(self.spatial_pairs, self._raw_dists):
                coeffs[(p, q)] = c_short if d < d_star else c_long
            self.xya_bias_coeff: dict[tuple[int, int], float] = coeffs
        else:
            self.xya_bias_coeff = {}

        # Distance-weighted commutator matching and weights
        if self.n_spatial >= 2:
            def _normalize(mat: np.ndarray) -> np.ndarray:
                if mat.size == 0:
                    return mat
                mx = float(np.max(mat))
                mn = float(np.min(mat))
                if mx - mn < 1e-12:
                    return np.zeros_like(mat)
                return (mat - mn) / (mx - mn)

            S_base = _normalize(F_abs) + self.comm_eta_w * _normalize(M_pair)
            # Greedy near-maximum-weight perfect matching
            unused = set(range(self.n_spatial))
            pairs_comm: list[tuple[int, int]] = []
            while len(unused) >= 2:
                p = max(unused)  # choose a pivot
                unused.remove(p)
                candidates = list(unused)
                if not candidates:
                    break
                q = max(candidates, key=lambda x: S_base[p, x])
                unused.remove(q)
                pp, qq = (p, q) if p < q else (q, p)
                pairs_comm.append((pp, qq))
            self.comm_pairs: list[tuple[int, int]] = pairs_comm
            if pairs_comm:
                d_block = [abs(p - q) for (p, q) in pairs_comm]
                d_star_comm = float(np.median(np.array(d_block, dtype=float)))
            else:
                d_star_comm = 0.0
            self.comm_wd = {
                (p, q): float(np.exp(self.comm_lambda_d * (abs(p - q) - d_star_comm)))
                for (p, q) in self.comm_pairs
            }
        else:
            self.comm_pairs = []
            self.comm_wd = {}

        # Strong-correlation heuristic and commutator gating
        n_so = max(1, self.n_spin_orbitals)
        half_fill = abs(self.n_electrons - n_so / 2.0) <= max(1.0, self.n_spatial / 8.0)
        strong_corr = bool(half_fill or (self.R_g > 2))
        if enable_comm is None:
            self.enable_comm: bool = bool(strong_corr)
        else:
            self.enable_comm = bool(enable_comm)

        # Macro-layer depth
        if L is None:
            self.L: int = 3 if strong_corr else 2
        else:
            self.L = max(1, int(L))

        # Pair traversal orders for alternating FSN sweeps
        self.pairs_order_up = list(self.spatial_pairs)
        self.pairs_order_down = list(reversed(self.spatial_pairs))

        # Irrep blocks: C1 fallback (single block). Neutral geminal scalers alpha_I per block.
        self.blocks: list[list[int]] = [self.spatial_indices.copy()]
        self.n_blocks: int = len(self.blocks)
        # Precompute block id per spatial orbital
        self.block_of: dict[int, int] = {}
        for bi, bl in enumerate(self.blocks):
            for p in bl:
                self.block_of[p] = bi

        # Parameter packing per layer
        # Layout per layer: [s_k (R_g), t_k (R_g), alpha_I (n_blocks), gamma_b (B), (a,b if comm), betaA_k (R), delta (1), betaB_m (M)]
        self._layer_slices: list[dict] = []
        start = 0
        for _ in range(self.L):
            m: dict[str, int | tuple[int, int] | None] = {}
            m["s_slice"] = (start, start + self.R_g)
            start += self.R_g
            m["t_slice"] = (start, start + self.R_g)
            start += self.R_g
            m["alpha_slice"] = (start, start + self.n_blocks)
            start += self.n_blocks
            m["gamma_slice"] = (start, start + self.B)
            start += self.B
            if self.enable_comm and len(self.comm_pairs) > 0:
                m["a_idx"] = start
                start += 1
                m["b_idx"] = start
                start += 1
            else:
                m["a_idx"] = None
                m["b_idx"] = None
            m["betaA_slice"] = (start, start + self.R)
            start += self.R
            m["delta_idx"] = start
            start += 1
            m["betaB_slice"] = (start, start + self.M)
            start += self.M
            self._layer_slices.append(m)

        # Total number of parameters
        self.n_params = start

    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _prep_hf(self) -> None:
        occ = np.zeros((self.n_qubits,), dtype=int)
        occ[: self.n_electrons] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _iter_pairs(self, orientation_up: bool) -> list[tuple[int, int]]:
        return self.pairs_order_up if orientation_up else self.pairs_order_down

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-DWComm-Z2S-NGS ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Prepare HF reference
        self._prep_hf()

        # Apply macro-layers U^(ℓ) = U_XY_B · U_XY_A,2S-ZM · U_comm · U_ZZ · U_pair,neutral
        for layer in range(self.L):
            sl = self._layer_slices[layer]
            s_start, s_end = sl["s_slice"]  # type: ignore
            t_start, t_end = sl["t_slice"]  # type: ignore
            a_start, a_end = sl["alpha_slice"]  # type: ignore
            g_start, g_end = sl["gamma_slice"]  # type: ignore
            bA_start, bA_end = sl["betaA_slice"]  # type: ignore
            d_idx = sl["delta_idx"]  # type: ignore
            bB_start, bB_end = sl["betaB_slice"]  # type: ignore
            a_idx = sl["a_idx"]  # type: ignore
            b_idx = sl["b_idx"]  # type: ignore

            s_vec = params[s_start:s_end]
            t_vec = params[t_start:t_end]
            alpha_vec_raw = params[a_start:a_end]
            # Bound alpha in [-0.3, 0.3] via smooth squashing
            alpha_bounded = 0.3 * qml.numpy.tanh(alpha_vec_raw)
            c_block = qml.numpy.exp(alpha_bounded)  # c_I = exp(alpha_I)
            gamma_vec = params[g_start:g_end]
            betaA_vec = params[bA_start:bA_end]
            delta = params[d_idx]
            betaB_vec = params[bB_start:bB_end]

            # U_pair, neutral-scaled: kappa/lambda with factor (c_I c_J)
            if self.n_pairs > 0:
                for (p, q) in self._iter_pairs(orientation_up=True):
                    if self.R_g > 0:
                        up = self.u_modes[:, p]  # (R_g,)
                        uq = self.u_modes[:, q]
                        uu = up * uq  # (R_g,)
                        # block scaling
                        bi = self.block_of.get(p, 0)
                        bj = self.block_of.get(q, 0)
                        scale_pq = c_block[bi] * c_block[bj]
                        kappa_pq = scale_pq * qml.numpy.dot(s_vec, uu)
                        lambda_pq = scale_pq * qml.numpy.dot(t_vec, uu)
                    else:
                        kappa_pq = qml.numpy.array(0.0)
                        lambda_pq = qml.numpy.array(0.0)

                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    # qml.IsingXY implements exp(i * phi/4 (XX+YY)), want exp(i*kappa/2 ...): phi = 2*kappa
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingXY(phi=2.0 * kappa_pq, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingXY(phi=2.0 * kappa_pq, wires=[wA, wB])
                    # ZZ geminal: + terms with phi = -lambda/2, - terms with phi = +lambda/2
                    if wa < self.n_qubits and self._beta_wire(p) < self.n_qubits:
                        qml.IsingZZ(phi=-0.5 * lambda_pq, wires=[wa, self._beta_wire(p)])
                    if wb < self.n_qubits and self._beta_wire(q) < self.n_qubits:
                        qml.IsingZZ(phi=-0.5 * lambda_pq, wires=[wb, self._beta_wire(q)])
                    if wa < self.n_qubits and self._beta_wire(q) < self.n_qubits:
                        qml.IsingZZ(phi=+0.5 * lambda_pq, wires=[wa, self._beta_wire(q)])
                    if self._beta_wire(p) < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=+0.5 * lambda_pq, wires=[self._beta_wire(p), wb])

            # U_ZZ: ZZ-Jastrow with αα=ββ tying and one αβ set
            if self.n_pairs > 0:
                for (p, q) in self.spatial_pairs:
                    idx_pair = self.pair_to_index[(p, q)]
                    phi_pq = qml.numpy.dot(gamma_vec, self.zz_features[idx_pair, :])
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    angle = -0.5 * phi_pq  # target exp(i*phi/4 ZZ)
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=angle, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angle, wires=[wA, wB])
                    if wa < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angle, wires=[wa, wB])

            # U_comm: distance-weighted commutator (gated)
            if self.enable_comm and len(self.comm_pairs) > 0 and a_idx is not None and b_idx is not None:
                a = params[a_idx]
                b = params[b_idx]
                # e^{i a A}: A has 4 ZZ terms per pair with 1/4 weights -> each ZZ angle = -a/2
                for (p, q) in self.comm_pairs:
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    angleA = -0.5 * a
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wa, wb])
                    if wa < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wa, wB])
                    if wA < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wA, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wA, wB])
                # e^{i b B_w}: XY on alpha-alpha and beta-beta with distance weights
                for (p, q) in self.comm_pairs:
                    wd = self.comm_wd.get((p, q), 1.0)
                    phi_xy = 2.0 * b * wd
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wA, wB])
                # e^{-i a A}
                for (p, q) in self.comm_pairs:
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    angleA = +0.5 * a
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wa, wb])
                    if wa < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wa, wB])
                    if wA < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wA, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angleA, wires=[wA, wB])

            # U_XY_A, 2S-ZM: spectral XY with zero-mean two-scale bias
            if self.n_pairs > 0:
                orient_up = (layer % 2 == 0)
                for (p, q) in self._iter_pairs(orientation_up=orient_up):
                    if self.R > 0:
                        wp = self.W_modes[:, p]
                        wq = self.W_modes[:, q]
                        spectral = qml.numpy.dot(betaA_vec, wp * wq)
                    else:
                        spectral = qml.numpy.array(0.0)
                    bias = self.xya_bias_coeff.get((p, q), 0.0) * delta
                    theta = spectral + bias
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    phi_xy = 2.0 * theta
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wA, wB])

            # U_XY_B: feature-binned XY_B; alternate sweep opposite to XY_A
            if self.n_pairs > 0:
                orient_up_b = not (layer % 2 == 0)
                for (p, q) in self._iter_pairs(orientation_up=orient_up_b):
                    idx_pair = self.pair_to_index[(p, q)]
                    theta_b = qml.numpy.dot(betaB_vec, self.xyb_features[idx_pair, :])
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    phi_xy = 2.0 * theta_b
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wA, wB])
