from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import math
import warnings

# Suppress deprecation warnings unrelated to logic (NumPy 2.0 __array_wrap__ signature)
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class T2DWCommZ2SIRSafeAnsatz(BaseVQEAnsatz):
    """Trial-2 Backbone + Distance-Weighted Commutator, Zero-Mean 2-Scale XY_A Bias,
    and Irrep-Safe Masking (T2-DWComm-Z2S-IRSafe) ansatz.

    This implementation is symmetry-preserving (N, Sz) under a spin-orbital mapping,
    adapts to problem size, and precomputes distance- and spectrum-based features
    in a symmetry-agnostic (C1) fallback, ensuring applicability to any number of qubits.

    Hyperparameters are set to robust defaults derived from the idea.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        L (int | None, optional): Number of macro-layers. If None, chosen adaptively:
            L=3 for strong correlation, else L=2. Defaults to None.
        comm_eta_w (float, optional): Weight mixing factor in commutator matching. Defaults to 0.3.
        comm_lambda_d (float, optional): Distance exponent scaling for commutator weighting. Defaults to 1.0.
        enable_comm (bool | None, optional): Force-enable/disable the commutator. If None, gated by
            strong-correlation heuristic. Defaults to None.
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

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        # Prefer reported spin orbitals if available, else fall back to n_qubits
        n_so_reported = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = n_so_reported if n_so_reported > 0 else self.n_qubits
        self.n_spin_orbitals = min(self.n_spin_orbitals, self.n_qubits)
        self.n_spatial: int = max(self.n_spin_orbitals // 2, 0)

        # Electron count for HF reference
        n_act_e = int(self.hamiltonian.get_active_electrons())
        self.n_electrons: int = n_act_e if n_act_e > 0 else int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(self.n_electrons, self.n_qubits))

        # Hyperparameters
        self.comm_eta_w: float = float(comm_eta_w)
        self.comm_lambda_d: float = float(comm_lambda_d)

        # Spatial orbital index set and pair lists
        self.spatial_indices = list(range(self.n_spatial))
        self.spatial_pairs: list[tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs: int = len(self.spatial_pairs)

        # Synthetic geometry/energy surrogates for feature construction
        # Distance on linear index chain; normalized to [0,1]
        self._pair_distance: np.ndarray
        self._pair_degap: np.ndarray
        if self.n_spatial >= 2:
            dists = np.array([abs(p - q) for (p, q) in self.spatial_pairs], dtype=float)
            max_d = float(np.max(dists))
            self._pair_distance = dists / max(1.0, max_d)
            # Simple orbital energy surrogate: eps[p] = p; gap is |p - q| normalized
            self._pair_degap = dists / max(1.0, max_d)
        else:
            self._pair_distance = np.zeros((0,), dtype=float)
            self._pair_degap = np.zeros((0,), dtype=float)

        # Pairwise dense matrices M_pair and F_abs to define modes (surrogates)
        # Use smooth kernels based on index distance and energy gaps
        if self.n_spatial > 0:
            M_pair = np.zeros((self.n_spatial, self.n_spatial), dtype=float)
            F_abs = np.zeros_like(M_pair)
            for i in range(self.n_spatial):
                for j in range(self.n_spatial):
                    if i == j:
                        continue
                    dij = abs(i - j)
                    # Smooth, positive kernels
                    M_pair[i, j] = 1.0 / (1.0 + dij) + 0.5 / (1.0 + (dij))
                    F_abs[i, j] = 1.0 / (1.0 + dij) + 0.25 / (1.0 + dij * dij)
        else:
            M_pair = np.zeros((0, 0), dtype=float)
            F_abs = np.zeros((0, 0), dtype=float)

        # Low-rank modes for pair-first AGP (R_g)
        self.R_g: int = 0
        self.u_modes: np.ndarray
        if self.n_spatial >= 1:
            if self.n_spatial >= 2:
                evals, evecs = np.linalg.eigh((M_pair + M_pair.T) * 0.5)
                idx = np.argsort(evals)[::-1]
                evals = evals[idx]
                evecs = evecs[:, idx]
                total = np.sum(np.abs(evals)) + 1e-12
                # Rank selection rule
                cap = 6 if self.n_spatial >= 10 else 4
                thresh = 0.99 if self.n_spatial >= 10 else 0.95
                cum = np.cumsum(np.abs(evals)) / total
                r_min = 1
                r = int(np.searchsorted(cum, thresh) + 1)
                r = max(r_min, min(cap, r, self.n_spatial))
                self.R_g = r
                self.u_modes = evecs[:, : self.R_g].T  # shape (R_g, n_spatial)
            else:
                self.R_g = 1
                self.u_modes = np.ones((1, 1), dtype=float)
        else:
            self.R_g = 1
            self.u_modes = np.zeros((1, 0), dtype=float)

        # Spectral XY_A modes (R) from F_abs SVD/eigendecomp heuristic
        self.R: int = 0
        self.W_modes: np.ndarray  # shape (R, n_spatial)
        if self.n_spatial >= 2:
            fevals, fevecs = np.linalg.eigh((F_abs + F_abs.T) * 0.5)
            fidx = np.argsort(fevals)[::-1]
            fevals = fevals[fidx]
            fevecs = fevecs[:, fidx]
            capR = 6 if self.n_spatial >= 10 else 4
            capR = min(capR, self.n_spatial)
            s1 = float(fevals[0]) if fevals.size > 0 else 1.0
            s_cap = float(fevals[min(capR - 1, len(fevals) - 1)]) if fevals.size > 0 else 1.0
            flat_ratio = (s_cap / s1) if s1 != 0.0 else 1.0
            threshR = 0.99 if (self.n_spatial >= 10 and flat_ratio > 0.6) else 0.95
            totalF = np.sum(np.abs(fevals)) + 1e-12
            cumF = np.cumsum(np.abs(fevals)) / totalF
            rR = int(np.searchsorted(cumF, threshR) + 1)
            rR = max(2, min(capR, rR))
            self.R = rR
            self.W_modes = fevecs[:, : self.R].T  # (R, n_spatial)
        else:
            self.R = 2 if self.n_spatial >= 1 else 0
            self.W_modes = np.ones((max(self.R, 1), max(self.n_spatial, 1)), dtype=float)[: self.R, : self.n_spatial]

        # Feature-binned counts
        self.B: int = min(6, int(math.ceil(math.sqrt(max(self.n_spatial, 1)))) + 1)
        if self.n_spatial >= 8:
            self.B = max(self.B, 4)
        self.M: int = min(6, int(math.ceil(math.log2(max(self.n_spatial, 1)))) if self.n_spatial > 1 else 1)
        self.M = max(self.M, 1)

        # Precompute ZZ and XY_B feature maps for each spatial pair
        # ZZ: radial Gaussians over distance and gap (same centers for simplicity)
        self.zz_features: np.ndarray
        if self.n_pairs > 0 and self.B > 0:
            centers = np.linspace(0.0, 1.0, num=self.B)
            sigma = 0.25
            feats = []
            for di, gi in zip(self._pair_distance, self._pair_degap):
                feat_row = np.exp(-((di - centers) ** 2) / (sigma**2)) * np.exp(
                    -((gi - centers) ** 2) / (sigma**2)
                )
                feats.append(feat_row)
            self.zz_features = np.stack(feats, axis=0)  # (n_pairs, B)
        else:
            self.zz_features = np.zeros((self.n_pairs, self.B), dtype=float)

        # XY_B: triangular bins over distance only
        self.xyb_features: np.ndarray
        if self.n_pairs > 0 and self.M > 0:
            centers_b = np.linspace(0.0, 1.0, num=self.M)
            width = 1.0 / max(self.M - 1, 1)
            feats_b = []
            for di in self._pair_distance:
                vals = []
                for c in centers_b:
                    vals.append(max(0.0, 1.0 - abs(di - c) / width))
                feats_b.append(vals)
            self.xyb_features = np.stack(feats_b, axis=0)  # (n_pairs, M)
        else:
            self.xyb_features = np.zeros((self.n_pairs, self.M), dtype=float)

        # XY_A bias coefficients (zero-mean two-scale): precompute c_pair
        if self.n_pairs > 0:
            # Median threshold on unnormalized distance
            raw_dists = np.array([abs(p - q) for (p, q) in self.spatial_pairs], dtype=float)
            d_star = float(np.median(raw_dists)) if raw_dists.size > 0 else 0.0
            n_short = int(np.sum(raw_dists < d_star))
            n_tot = max(1, len(raw_dists))
            n_long = n_tot - n_short
            # Avoid zero division; if all edges on one side, split evenly
            if n_short == 0 and n_long == 0:
                n_short, n_long = 1, 1
            elif n_short == 0:
                n_short = 1
                n_tot = n_short + n_long
            elif n_long == 0:
                n_long = 1
                n_tot = n_short + n_long
            c_short = float(n_long) / float(n_tot)
            c_long = -float(n_short) / float(n_tot)
            coeffs = []
            for d in raw_dists:
                coeffs.append(c_short if d < d_star else c_long)
            self.xya_bias_coeff = np.array(coeffs, dtype=float)  # (n_pairs,)
        else:
            self.xya_bias_coeff = np.zeros((0,), dtype=float)

        # Distance-weighted commutator perfect matching and weights
        # Build S weights by combining normalized |F| surrogate and M_pair
        if self.n_spatial >= 2:
            # Normalize matrices to [0,1]
            def _normalize(mat: np.ndarray) -> np.ndarray:
                if mat.size == 0:
                    return mat
                mx = float(np.max(mat))
                mn = float(np.min(mat))
                if mx - mn < 1e-12:
                    return np.zeros_like(mat)
                return (mat - mn) / (mx - mn)

            S_base = _normalize(F_abs) + self.comm_eta_w * _normalize(M_pair)
            # Greedy perfect matching on spatial orbitals
            unused = set(range(self.n_spatial))
            pairs_comm: list[tuple[int, int]] = []
            while len(unused) >= 2:
                p = min(unused)
                unused.remove(p)
                # choose q with max S[p, q]
                candidates = list(unused)
                if len(candidates) == 0:
                    break
                q = max(candidates, key=lambda x: S_base[p, x])
                unused.remove(q)
                pp, qq = (p, q) if p < q else (q, p)
                pairs_comm.append((pp, qq))
            self.comm_pairs: list[tuple[int, int]] = pairs_comm
            # median distance in block
            if len(pairs_comm) > 0:
                d_block = [abs(p - q) for (p, q) in pairs_comm]
                d_star_comm = float(np.median(np.array(d_block, dtype=float)))
            else:
                d_star_comm = 0.0
            # weights per pair: exp(lambda_d * (dist - d*)) with dist unnormalized
            self.comm_wd = {
                (p, q): float(np.exp(self.comm_lambda_d * (abs(p - q) - d_star_comm)))
                for (p, q) in self.comm_pairs
            }
        else:
            self.comm_pairs = []
            self.comm_wd = {}

        # Strong correlation heuristic and commutator gating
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
            self.L = int(L)
            self.L = max(1, self.L)

        # Precompute pair orders for alternating sweep orientation
        self.pairs_order_up = list(self.spatial_pairs)
        self.pairs_order_down = list(reversed(self.spatial_pairs))

        # Parameter layout per layer
        # For each layer: [s_k (R_g), t_k (R_g), gamma_b (B), (a,b if comm), betaA_k (R), delta (1), betaB_m (M)]
        self._layer_slices: list[dict] = []
        start = 0
        for _ in range(self.L):
            layer_map: dict[str, tuple[int, int] | int | None] = {}
            # Pair AGP ranks
            layer_map["s_slice"] = (start, start + self.R_g)
            start += self.R_g
            layer_map["t_slice"] = (start, start + self.R_g)
            start += self.R_g
            # ZZ Jastrow
            layer_map["gamma_slice"] = (start, start + self.B)
            start += self.B
            # Commutator (optional)
            if self.enable_comm and len(self.comm_pairs) > 0:
                layer_map["a_idx"] = start
                start += 1
                layer_map["b_idx"] = start
                start += 1
            else:
                layer_map["a_idx"] = None
                layer_map["b_idx"] = None
            # XY_A spectral
            layer_map["betaA_slice"] = (start, start + self.R)
            start += self.R
            layer_map["delta_idx"] = start
            start += 1
            # XY_B binned
            layer_map["betaB_slice"] = (start, start + self.M)
            start += self.M

            self._layer_slices.append(layer_map)

        # total number of parameters
        self.n_params = start

    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _prep_hf(self) -> None:
        # Prepare a Hartree-Fock-like reference: occupy first n_electrons spin orbitals
        occ = np.zeros((self.n_qubits,), dtype=int)
        occ[: self.n_electrons] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _iter_pairs(self, orientation_up: bool) -> list[tuple[int, int]]:
        return self.pairs_order_up if orientation_up else self.pairs_order_down

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-DWComm-Z2S-IRSafe ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Trainable parameters with shape (n_params,).
        """
        # Reference state
        self._prep_hf()

        # Apply macro-layers U^(ℓ) = U_XY_B · U_XY_A,2S-ZM · U_comm · U_ZZ · U_pair
        for layer in range(self.L):
            sl = self._layer_slices[layer]
            # Extract parameter views (do not modify 'params')
            s_start, s_end = sl["s_slice"]  # type: ignore
            t_start, t_end = sl["t_slice"]  # type: ignore
            g_start, g_end = sl["gamma_slice"]  # type: ignore
            bA_start, bA_end = sl["betaA_slice"]  # type: ignore
            d_idx = sl["delta_idx"]  # type: ignore
            bB_start, bB_end = sl["betaB_slice"]  # type: ignore
            a_idx = sl["a_idx"]  # type: ignore
            b_idx = sl["b_idx"]  # type: ignore

            # Precompute per-layer scalars/vectors
            s_vec = params[s_start:s_end]
            t_vec = params[t_start:t_end]
            gamma_vec = params[g_start:g_end]
            betaA_vec = params[bA_start:bA_end]
            delta = params[d_idx]
            betaB_vec = params[bB_start:bB_end]

            # U_pair: pair-first AGP with low-rank κ, λ over spatial pairs
            if self.n_pairs > 0:
                for (p, q) in self._iter_pairs(orientation_up=True):
                    # κ_{pq} = sum_k s_k u_k(p) u_k(q)
                    if self.R_g > 0:
                        up = self.u_modes[:, p]  # (R_g,)
                        uq = self.u_modes[:, q]
                        kappa_pq = qml.numpy.dot(s_vec, up * uq)
                        lambda_pq = qml.numpy.dot(t_vec, up * uq)
                    else:
                        kappa_pq = 0.0
                        lambda_pq = 0.0
                    # XY terms (alpha-alpha and beta-beta)
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    # qml.IsingXY: exp(i * phi/4 * (XX+YY)) => phi = 2*kappa for exp(i kappa/2 ...)
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingXY(phi=2.0 * kappa_pq, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingXY(phi=2.0 * kappa_pq, wires=[wA, wB])
                    # ZZ geminal structure
                    # exp(i lambda/4 *(ZpαZpβ + ZqαZqβ - ZpαZqβ - ZpβZqα))
                    # qml.IsingZZ: exp(-i phi/2 ZZ) -> set phi = -lambda/2 for + terms, +lambda/2 for - terms
                    # + terms
                    if wa < self.n_qubits and self._beta_wire(p) < self.n_qubits:
                        qml.IsingZZ(phi=-0.5 * lambda_pq, wires=[wa, self._beta_wire(p)])
                    if wb < self.n_qubits and self._beta_wire(q) < self.n_qubits:
                        qml.IsingZZ(phi=-0.5 * lambda_pq, wires=[wb, self._beta_wire(q)])
                    # - terms
                    if wa < self.n_qubits and self._beta_wire(q) < self.n_qubits:
                        qml.IsingZZ(phi=+0.5 * lambda_pq, wires=[wa, self._beta_wire(q)])
                    if self._beta_wire(p) < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=+0.5 * lambda_pq, wires=[self._beta_wire(p), wb])

            # U_ZZ: ZZ-Jastrow with αα=ββ tying and one αβ set
            if self.n_pairs > 0:
                # φ_{pq} from features: gamma · Φ_b
                for idx_pair, (p, q) in enumerate(self.spatial_pairs):
                    phi_pq = qml.numpy.dot(gamma_vec, self.zz_features[idx_pair, :])
                    # αα and ββ
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wA = self._beta_wire(p)
                    wB = self._beta_wire(q)
                    # target: exp(i phi Z Z / 4) => qml.IsingZZ with angle = -phi/2
                    angle = -0.5 * phi_pq
                    if wa < self.n_qubits and wb < self.n_qubits:
                        qml.IsingZZ(phi=angle, wires=[wa, wb])
                    if wA < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angle, wires=[wA, wB])
                    # one αβ set: (pα, qβ)
                    if wa < self.n_qubits and wB < self.n_qubits:
                        qml.IsingZZ(phi=angle, wires=[wa, wB])

            # U_comm: distance-weighted commutator (gated)
            if self.enable_comm and len(self.comm_pairs) > 0 and a_idx is not None and b_idx is not None:
                a = params[a_idx]
                b = params[b_idx]
                # Apply e^{i a A}
                if self.comm_pairs:
                    for (p, q) in self.comm_pairs:
                        wa = self._alpha_wire(p)
                        wb = self._alpha_wire(q)
                        wA = self._beta_wire(p)
                        wB = self._beta_wire(q)
                        angleA = -0.5 * a  # for each ZZ term inside A
                        if wa < self.n_qubits and wb < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wa, wb])
                        if wa < self.n_qubits and wB < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wa, wB])
                        if wA < self.n_qubits and wb < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wA, wb])
                        if wA < self.n_qubits and wB < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wA, wB])
                # Apply e^{i b B_w}
                if self.comm_pairs:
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
                # Apply e^{-i a A}
                if self.comm_pairs:
                    for (p, q) in self.comm_pairs:
                        wa = self._alpha_wire(p)
                        wb = self._alpha_wire(q)
                        wA = self._beta_wire(p)
                        wB = self._beta_wire(q)
                        angleA = +0.5 * a  # negate a => angle flips sign
                        if wa < self.n_qubits and wb < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wa, wb])
                        if wa < self.n_qubits and wB < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wa, wB])
                        if wA < self.n_qubits and wb < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wA, wb])
                        if wA < self.n_qubits and wB < self.n_qubits:
                            qml.IsingZZ(phi=angleA, wires=[wA, wB])

            # U_XY_A, 2S-ZM: spectral XY with zero-mean two-scale distance bias
            if self.n_pairs > 0:
                # Alternate orientation across layers to enhance non-commutation
                orient_up = (layer % 2 == 0)
                for idx_pair, (p, q) in enumerate(self._iter_pairs(orientation_up=orient_up)):
                    # spectral term: sum_k betaA_k * W_k(p,q), with W_k(p,q)=w_k(p)w_k(q)
                    if self.R > 0:
                        wp = self.W_modes[:, p]  # (R,)
                        wq = self.W_modes[:, q]
                        spectral = qml.numpy.dot(betaA_vec, wp * wq)
                    else:
                        spectral = 0.0
                    # zero-mean bias term
                    bias = float(self.xya_bias_coeff[idx_pair]) * delta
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

            # U_XY_B: feature-binned XY_B; alternate sweep orientation opposite to XY_A
            if self.n_pairs > 0:
                orient_up_b = not (layer % 2 == 0)
                for idx_pair, (p, q) in enumerate(self._iter_pairs(orientation_up=orient_up_b)):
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
