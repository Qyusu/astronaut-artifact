from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class S2CASUGJResMicroMinABrhoLRg(BaseVQEAnsatz):
    """S2-CAS-UG-J + ResMicro with Robust Low-Rank Buildup and Statistically-Gated Untying (MinABρ+LRg).

    Structure:
      - HF reference state |Phi_HF> in interleaved JW ordering: (p↑, p↓) per spatial orbital p.
      - Reference seeds: exchange (XY) + on-site ZZ for K_ref occupied→virtual frontier pairs.
      - Layer-1: spin-adapted Givens mesh (XY) over all spatial pairs; spin-summed Jastrow ZZ by distance bins;
                 resonance micro-layer XY by bins.
      - Two AB motif layers (A, B): per-layer tied exchange built from a normalized base direction and a
        robust low-rank basis {B_t}; Jastrow ZZ magnitude and distance-summed components; echoed XY with ρ_ℓ.
        Optional statistically-gated untying per pair via γ_{PQ,ℓ} = sigmoid(η_{PQ,ℓ}+gate_bias).

    Parameter layout (flat vector params passed to circuit):
      [ seed_theta[K_ref], seed_phi[K_ref],
        theta_mesh[N_pairs], lambda1[n_bins], zeta[n_bins],
        s_theta[A], alpha[A][r], rho[A], s_lam_mag[A], s_lam_dist[A], eta[A][N_pairs], delta[A][N_pairs],
        s_theta[B], alpha[B][r], rho[B], s_lam_mag[B], s_lam_dist[B], eta[B][N_pairs], delta[B][N_pairs] ]

    Notes:
      - n_params is computed in __init__ and scales O(n_spatial^2).
      - No measurements are performed inside circuit().
      - Only allowed MolecularHamiltonian methods are used.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_motif: int = 2,
        r_lowrank: int = 2,
        r_max: int = 4,
        capture_threshold: float = 0.85,
        dist_bins: int | None = None,
        K_ref: int | None = None,
        enable_res_micro: bool = True,
        kappa_distance: float = 2.0,
        gate_gamma0: float = 0.01,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())
        self.n_spatial: int = self.n_qubits // 2

        # JW interleaved wire helpers
        self._up = lambda p: 2 * p
        self._dn = lambda p: 2 * p + 1

        # RHF-like occupancy counts for initialization of seeds and weights
        self.n_occ_spatial: int = min(self.n_spatial, self.n_electrons // 2)
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # Distance bins setup
        max_dist = max(0, self.n_spatial - 1)
        if dist_bins is None:
            self.n_bins: int = int(min(3, max_dist))
        else:
            self.n_bins = int(max(0, min(dist_bins, max_dist)))

        # Reference seed count (occupied→virtual frontier)
        if K_ref is None:
            self.K_ref: int = int(min(2, max(0, min(self.n_occ_spatial, self.n_virt_spatial))))
        else:
            self.K_ref = int(max(0, min(K_ref, max(0, min(self.n_occ_spatial, self.n_virt_spatial)))))

        # Flags and hyperparameters
        self.enable_res_micro: bool = bool(enable_res_micro)
        self.kappa_distance: float = float(kappa_distance)
        self.gate_bias: float = float(np.log(gate_gamma0 / (1.0 - gate_gamma0 + 1e-12) + 1e-12)) if gate_gamma0 > 0 and gate_gamma0 < 1 else -4.5951198501

        # Spatial pairs (p<q)
        self.pairs: list[tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                self.pairs.append((p, q))
        self.N_pairs: int = len(self.pairs)
        self.pair_index: dict[tuple[int, int], int] = {pq: i for i, pq in enumerate(self.pairs)}

        # Distance binning
        self.bin_pairs: dict[int, list[tuple[int, int]]] = {d: [] for d in range(1, self.n_bins + 1)}
        self.bin_of_pair: dict[tuple[int, int], int] = {}
        for (p, q) in self.pairs:
            if self.n_bins == 0:
                continue
            d = abs(p - q)
            b = d if d <= self.n_bins else self.n_bins
            self.bin_pairs[b].append((p, q))
            self.bin_of_pair[(p, q)] = b

        # Normalized XY base per bin (theta_base per pair)
        self.xy_scale: dict[int, float] = {}
        for d in range(1, self.n_bins + 1):
            cnt = len(self.bin_pairs[d])
            self.xy_scale[d] = 1.0 / float(np.sqrt(cnt)) if cnt > 0 else 1.0

        self.theta_base_pairs = np.zeros(self.N_pairs, dtype=float)
        for (p, q) in self.pairs:
            idx = self.pair_index[(p, q)]
            d = abs(p - q)
            if self.n_bins > 0:
                b = d if d <= self.n_bins else self.n_bins
                self.theta_base_pairs[idx] = self.xy_scale.get(b, 1.0)
            else:
                # If no bins, use 1/sqrt(N_pairs) normalized base
                self.theta_base_pairs[idx] = 1.0 / float(np.sqrt(max(1, self.N_pairs)))

        # ZZ Jastrow weights per pair, normalized per bin
        self.zz_w_pair = np.ones(self.N_pairs, dtype=float)
        for d in range(1, self.n_bins + 1):
            pairs_d = self.bin_pairs[d]
            if len(pairs_d) == 0:
                continue
            raw = np.array([1.0 / float((abs(p - q)) ** 2) for (p, q) in pairs_d], dtype=float)
            norm = float(np.linalg.norm(raw)) if float(np.linalg.norm(raw)) > 0 else 1.0
            for k, (p, q) in enumerate(pairs_d):
                self.zz_w_pair[self.pair_index[(p, q)]] = float(raw[k] / norm)

        # Distance-summed density scale per bin
        self.dist_scale: dict[int, float] = {}
        for d in range(1, self.n_bins + 1):
            cnt = len(self.bin_pairs[d])
            self.dist_scale[d] = 1.0 / float(np.sqrt(cnt)) if cnt > 0 else 1.0
        self.dist_scale_pair = np.ones(self.N_pairs, dtype=float)
        for (p, q) in self.pairs:
            idx = self.pair_index[(p, q)]
            if self.n_bins > 0:
                b = abs(p - q) if abs(p - q) <= self.n_bins else self.n_bins
                self.dist_scale_pair[idx] = self.dist_scale.get(b, 1.0)
            else:
                self.dist_scale_pair[idx] = 1.0 / float(np.sqrt(max(1, self.N_pairs)))

        # Seed pairs (occupied frontier to virtual frontier)
        self.seed_pairs: list[tuple[int, int]] = []
        if self.K_ref > 0 and self.n_occ_spatial > 0 and self.n_virt_spatial > 0:
            max_k = self.K_ref
            for k in range(max_k):
                i = max(0, self.n_occ_spatial - 1 - (k % max(1, self.n_occ_spatial)))
                a = min(self.n_spatial - 1, self.n_occ_spatial + (k % max(1, self.n_virt_spatial)))
                if i < a:
                    self.seed_pairs.append((i, a))
            self.K_ref = len(self.seed_pairs)

        # Low-rank basis construction (robust engineered features)
        self.r_target: int = int(max(1, min(r_lowrank, r_max)))
        self.lowrank_B: list[np.ndarray] = self._build_lowrank_basis(
            r_min=self.r_target,
            r_max=int(r_max),
            capture_threshold=float(capture_threshold),
        )
        self.r_effective: int = len(self.lowrank_B)

        # Parameter slicing layout
        idx = 0
        self.slice_seed_theta = (idx, idx + self.K_ref)
        idx = self.slice_seed_theta[1]
        self.slice_seed_phi = (idx, idx + self.K_ref)
        idx = self.slice_seed_phi[1]
        self.slice_theta_mesh = (idx, idx + self.N_pairs)
        idx = self.slice_theta_mesh[1]
        self.slice_lambda1 = (idx, idx + self.n_bins)
        idx = self.slice_lambda1[1]
        self.slice_zeta = (idx, idx + (self.n_bins if self.enable_res_micro else 0))
        idx = self.slice_zeta[1]

        # Two motif layers: A (ell=0) and B (ell=1) if L_motif>=2, else min(L_motif,2)
        self.n_motif_layers: int = int(max(1, min(2, L_motif)))
        self.layer_slices: list[dict[str, tuple[int, int] | int]] = []
        for _ell in range(self.n_motif_layers):
            # s_theta
            s_theta = (idx, idx + 1)
            idx = s_theta[1]
            # alpha (r_effective)
            alpha = (idx, idx + self.r_effective)
            idx = alpha[1]
            # rho
            rho = (idx, idx + 1)
            idx = rho[1]
            # s_lambda magnitudes
            s_lam_mag = (idx, idx + 1)
            idx = s_lam_mag[1]
            s_lam_dist = (idx, idx + 1)
            idx = s_lam_dist[1]
            # gating eta per pair
            eta = (idx, idx + self.N_pairs)
            idx = eta[1]
            # untied delta per pair
            delta = (idx, idx + self.N_pairs)
            idx = delta[1]
            self.layer_slices.append(
                {
                    "s_theta": s_theta,
                    "alpha": alpha,
                    "rho": rho,
                    "s_lam_mag": s_lam_mag,
                    "s_lam_dist": s_lam_dist,
                    "eta": eta,
                    "delta": delta,
                }
            )

        self.n_params: int = int(idx)

        # Minimal metadata
        self.meta: dict = {
            "n_qubits": self.n_qubits,
            "n_spatial": self.n_spatial,
            "N_pairs": self.N_pairs,
            "n_bins": self.n_bins,
            "K_ref": self.K_ref,
            "r_effective": self.r_effective,
            "n_motif_layers": self.n_motif_layers,
        }

    # ------------------------- helpers -------------------------
    def _build_lowrank_basis(self, r_min: int, r_max: int, capture_threshold: float) -> list[np.ndarray]:
        """Construct a robust low-rank basis on the edge space using engineered distance features and
        a weighted SVD with W based on distance and approximate occupancy.
        Returns list of length r (<= r_max) of vectors in R^{N_pairs} that are W-orthonormal.
        """
        E = self.N_pairs
        if E == 0:
            return []

        # Engineered feature matrix M (E x m)
        feats: list[np.ndarray] = []
        f1 = np.zeros(E, dtype=float)  # 1/d
        f2 = np.zeros(E, dtype=float)  # 1/d^2
        f3 = np.zeros(E, dtype=float)  # exp(-d/kappa)
        f4 = np.zeros(E, dtype=float)  # near-neighbor indicator
        for idx, (p, q) in enumerate(self.pairs):
            d = abs(p - q)
            f1[idx] = 1.0 / float(d) if d > 0 else 0.0
            f2[idx] = 1.0 / float(d * d) if d > 0 else 0.0
            f3[idx] = float(np.exp(-float(d) / max(1e-8, self.kappa_distance)))
            f4[idx] = 1.0 if d == 1 else 0.0
        for f in (f1, f2, f3, f4):
            mu = float(np.mean(f))
            sigma = float(np.std(f))
            sigma = sigma if sigma > 1e-12 else 1.0
            feats.append((f - mu) / sigma)
        M = np.stack(feats, axis=1)  # (E, m)

        # Edge weights W_e: emphasize near and frontier edges
        occ_flag = np.zeros(self.n_spatial, dtype=float)
        if self.n_occ_spatial > 0:
            occ_flag[: self.n_occ_spatial] = 2.0  # approx occupation
        W = np.zeros(E, dtype=float)
        for idx, (p, q) in enumerate(self.pairs):
            d = abs(p - q)
            dist_w = 1.0 / float(d * d) if d > 0 else 1.0
            nbias = abs(occ_flag[p] - 1.0) + abs(occ_flag[q] - 1.0)
            W[idx] = max(dist_w, 1e-6) * (nbias + 1e-3)
        W_sqrt = np.sqrt(W)

        # Weighted SVD on W^{1/2} M
        Mw = (W_sqrt[:, None]) * M
        U, S, _ = np.linalg.svd(Mw, full_matrices=False)
        if S.size == 0:
            return []
        # Determine r by energy capture, with bounds
        energy = float(np.sum(S**2))
        cum = np.cumsum(S**2)
        r = int(max(r_min, 1))
        for t in range(1, min(len(S), r_max) + 1):
            if float(cum[t - 1] / (energy + 1e-16)) >= float(capture_threshold):
                r = max(r_min, t)
                break
        r = int(min(max(r, r_min), min(len(S), r_max)))

        # Form W-orthonormal vectors B = W^{-1/2} U[:, :r]
        U_r = U[:, :r]
        B = U_r / (W_sqrt[:, None] + 1e-18)

        # Numerical re-orthonormalization w.r.t. W (Gram-Schmidt)
        def wdot(x: np.ndarray, y: np.ndarray) -> float:
            return float(np.dot(W * x, y))

        B_ortho: list[np.ndarray] = []
        for j in range(B.shape[1]):
            v = B[:, j].copy()
            for u in B_ortho:
                v = v - wdot(v, u) * u
            nrm = np.sqrt(max(wdot(v, v), 1e-18))
            v = v / nrm
            B_ortho.append(v)
        return B_ortho

    def _apply_xy_spin_summed(self, angle: qml.numpy.ndarray | float, p: int, q: int) -> None:
        # sum_sigma (XX+YY) via parallel SingleExcitation per spin
        qml.SingleExcitation(phi=angle, wires=[self._up(p), self._up(q)])
        qml.SingleExcitation(phi=angle, wires=[self._dn(p), self._dn(q)])

    def _apply_zz_spinsummed_pair(self, phi: qml.numpy.ndarray | float, p: int, q: int) -> None:
        # spin-summed density-density via four ZZ couplings
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._up(p), self._dn(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._up(q)])
        qml.IsingZZ(phi=phi, wires=[self._dn(p), self._dn(q)])

    def _hf_state_bits(self) -> np.ndarray:
        bits = np.zeros(self.n_qubits, dtype=int)
        e = int(self.n_electrons)
        fill = min(e, self.n_qubits)
        if fill > 0:
            bits[:fill] = 1
        return bits

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the MinABρ+LRg ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector with length self.n_params as specified in __init__.
        """
        # HF reference
        hf = self._hf_state_bits()
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Unpack top-level slices
        s0, s1 = self.slice_seed_theta
        seed_theta = params[s0:s1]
        p0, p1 = self.slice_seed_phi
        seed_phi = params[p0:p1]
        m0, m1 = self.slice_theta_mesh
        theta_mesh = params[m0:m1]
        l0, l1 = self.slice_lambda1
        lambda1 = params[l0:l1]
        z0, z1 = self.slice_zeta
        zeta = params[z0:z1] if (z1 - z0) > 0 else qml.numpy.array([])

        # Reference seeds
        for k, (i, a) in enumerate(self.seed_pairs):
            self._apply_xy_spin_summed(angle=seed_theta[k], p=i, q=a)
            qml.IsingZZ(phi=seed_phi[k], wires=[self._up(i), self._dn(i)])
            qml.IsingZZ(phi=seed_phi[k], wires=[self._up(a), self._dn(a)])

        # Layer-1 UG mesh
        for idx_pair, (p, q) in enumerate(self.pairs):
            self._apply_xy_spin_summed(angle=theta_mesh[idx_pair], p=p, q=q)

        # Layer-1 Jastrow ZZ by bins
        for d in range(1, self.n_bins + 1):
            if len(self.bin_pairs[d]) == 0:
                continue
            lam = lambda1[d - 1]
            for (p, q) in self.bin_pairs[d]:
                w = self.zz_w_pair[self.pair_index[(p, q)]]
                self._apply_zz_spinsummed_pair(phi=lam * w, p=p, q=q)

        # Resonance micro-layer XY
        if self.enable_res_micro and self.n_bins > 0 and zeta.size > 0:
            for d in range(1, self.n_bins + 1):
                if len(self.bin_pairs[d]) == 0:
                    continue
                z = zeta[d - 1]
                scale = self.xy_scale.get(d, 1.0)
                for (p, q) in self.bin_pairs[d]:
                    self._apply_xy_spin_summed(angle=z * scale, p=p, q=q)

        # Precompute constants as qml.numpy arrays for autodiff compatibility
        theta_base = qml.numpy.array(self.theta_base_pairs)
        zz_w = qml.numpy.array(self.zz_w_pair)
        dist_scale_pair = qml.numpy.array(self.dist_scale_pair)
        # Low-rank basis matrix shape (r_effective, N_pairs)
        if self.r_effective > 0:
            Bmat = qml.numpy.stack([qml.numpy.array(v) for v in self.lowrank_B], axis=0)
        else:
            Bmat = qml.numpy.zeros((0, self.N_pairs))

        # AB motif layers
        for ell, slc in enumerate(self.layer_slices):
            st0, st1 = slc["s_theta"]  # scalar
            s_theta = params[st0]
            a0, a1 = slc["alpha"]
            alpha = params[a0:a1]  # shape (r_effective,)
            r0, r1 = slc["rho"]
            rho = params[r0]
            lm0, lm1 = slc["s_lam_mag"]
            s_lam_mag = params[lm0]
            ld0, ld1 = slc["s_lam_dist"]
            s_lam_dist = params[ld0]
            e0, e1 = slc["eta"]
            eta = params[e0:e1]  # shape (N_pairs,)
            d0, d1 = slc["delta"]
            delta = params[d0:d1]  # shape (N_pairs,)

            # Effective exchange direction per pair: s_theta*base + sum_t alpha_t B_t + gamma*delta
            if self.r_effective > 0:
                lr_corr = qml.numpy.tensordot(alpha, Bmat, axes=1)  # (N_pairs,)
            else:
                lr_corr = qml.numpy.zeros_like(theta_base)
            gamma = 1.0 / (1.0 + qml.numpy.exp(-(eta + self.gate_bias)))
            theta_eff = s_theta * theta_base + lr_corr + gamma * delta

            # Pre-XY echo: -theta_eff/4
            for idx_pair, (p, q) in enumerate(self.pairs):
                self._apply_xy_spin_summed(angle=(-0.25) * theta_eff[idx_pair], p=p, q=q)

            # Jastrow ZZ contributions
            # magnitude-weighted by pair weights
            for idx_pair, (p, q) in enumerate(self.pairs):
                self._apply_zz_spinsummed_pair(phi=s_lam_mag * zz_w[idx_pair], p=p, q=q)
            # distance-summed uniform within bins
            for idx_pair, (p, q) in enumerate(self.pairs):
                self._apply_zz_spinsummed_pair(phi=s_lam_dist * dist_scale_pair[idx_pair], p=p, q=q)

            # Post-XY echo: +rho * theta_eff/4
            for idx_pair, (p, q) in enumerate(self.pairs):
                self._apply_xy_spin_summed(angle=(0.25) * rho * theta_eff[idx_pair], p=p, q=q)

        return
