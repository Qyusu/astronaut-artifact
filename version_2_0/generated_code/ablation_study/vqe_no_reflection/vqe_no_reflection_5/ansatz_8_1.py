from typing import List, Optional, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress specific NumPy 2.0 deprecation warning from autograd's ArrayBox
warnings.filterwarnings(
    "ignore",
    message=r"__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class T2MIDSEEDON(BaseVQEAnsatz):
    """Trial-2 Backbone with Mid-Seed (Irrep-Tied) and Global On-Site Jastrow (T2-MIDSEED-ON).

    Design summary
    - Macro-layer (applied right-to-left to |HF>): U^(ℓ) = U_XY_B · U_XY_A · U_seed · U_ZZ,on · U_pair.
    - U_pair: Low-rank geminal AGP with independent kappa (XY) and lambda (ZZ) factorizations.
    - U_ZZ,on: Irrep-aware ZZ-Jastrow (single irrep by default) with same/opposite spin bins + global on-site ZZ.
    - U_seed: Mid-layer XY matching within irrep (spin-tied). Rotated matchings across layers.
    - U_XY_A: Spectral XY using top-R eigen modes of a screened 1/|p-q| kernel.
    - U_XY_B: Feature-binned XY using log2(N) bins over orbital index distances.

    Notes
    - Spin-orbital wires assumed Jordan-Wigner with interleaved spins per spatial orbital: [pα, pβ] at wires [2p, 2p+1].
    - All spin-tied operations preserve N and Sz.
    - Single irrep block is assumed when symmetry metadata is unavailable.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers (int, optional): number of macro-layers. Defaults to 2.
        rank_geminal (Optional[int], optional): low-rank R_g for geminal factorization. If None, auto-select. Defaults to None.
        rank_xy (Optional[int], optional): rank R for spectral XY_A. If None, auto-select. Defaults to None.
        bins_zz (Optional[int], optional): number of ZZ-Jastrow distance bins B. If None, auto-select. Defaults to None.
        bins_xyB (Optional[int], optional): number of XY_B bins M. If None, auto-select. Defaults to None.
        delta_hl (Optional[float], optional): HOMO-LUMO gap estimate (Eh) for seed gating. If None, seed enabled. Defaults to None.

    Example:
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank_geminal: Optional[int] = None,
        rank_xy: Optional[int] = None,
        bins_zz: Optional[int] = None,
        bins_xyB: Optional[int] = None,
        delta_hl: Optional[float] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)

        # Electrons (prefer active if available)
        nelec_active = 0
        try:
            nelec_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec_active = 0
        if nelec_active and nelec_active > 0:
            self.n_electrons: int = nelec_active
        else:
            self.n_electrons = int(self.hamiltonian.get_electrons())

        # Configuration and defaults (accuracy-oriented, within O(N^2) scaling)
        self.layers: int = max(1, int(layers))
        N = self.n_spatial

        # Auto-select R_g using a surrogate DCT-like spectrum (decaying ~1/k^2)
        if rank_geminal is None:
            Rg_cap = 6 if N >= 10 else 4
            eig = qml.numpy.array([1.0 / ((k + 1) ** 2) for k in range(min(N, Rg_cap))])
            cum = qml.numpy.cumsum(eig)
            total = cum[-1]
            thr = 0.99 if N >= 10 else 0.95
            Rg = int(qml.numpy.argmax(cum >= thr * total)) + 1 if total > 0 else 2
            self.Rg: int = int(min(max(2, Rg), Rg_cap))
        else:
            self.Rg = int(max(1, rank_geminal))

        # Auto-select R for XY_A via eigen-decomposition of a screened kernel
        if rank_xy is None:
            # Build symmetric screening matrix S[p,q] = 1/(1+|p-q|)
            S = qml.numpy.zeros((N, N))
            for p in range(N):
                for q in range(N):
                    S[p, q] = 1.0 / (1.0 + abs(p - q))
            w, _ = qml.numpy.linalg.eigh(S)
            w = w[::-1]
            cap = 6 if N >= 10 else 4
            flat = False
            if w[0] > 1e-12 and len(w) > 1:
                flat = (w[min(cap, len(w) - 1)] / w[0]) > 0.6
            thr = 0.99 if (N >= 10 and flat) else 0.95
            csum = qml.numpy.cumsum(w)
            total = csum[-1]
            R = int(qml.numpy.argmax(csum >= thr * total)) + 1 if total > 0 else 2
            self.R_xy: int = int(min(max(2, R), cap))
        else:
            self.R_xy = int(max(1, rank_xy))

        # Bins for ZZ and XY_B
        if bins_zz is None:
            B = int(qml.numpy.ceil(qml.numpy.sqrt(N))) + 1
            if N >= 8:
                B = max(B, 4)
            self.B_zz: int = int(min(6, max(1, B)))
        else:
            self.B_zz = int(max(1, bins_zz))
        if bins_xyB is None:
            M = int(qml.numpy.ceil(qml.numpy.log2(max(2, N))))
            self.M_xyB: int = int(min(6, max(1, M)))
        else:
            self.M_xyB = int(max(1, bins_xyB))

        # Seed gating heuristic (disable if clear single-reference per user-provided gap and Rg==2)
        self.delta_hl: Optional[float] = delta_hl
        self.seed_enabled: bool = True
        if self.delta_hl is not None and self.delta_hl > 0.35 and self.Rg == 2:
            self.seed_enabled = False

        # Precompute indices and features
        self.pairs_spatial: List[Tuple[int, int]] = [(p, q) for p in range(N) for q in range(p + 1, N)]
        self.n_pairs: int = len(self.pairs_spatial)

        # Wire helpers
        self._aa_wires: List[Tuple[int, int]] = [(2 * p, 2 * q) for (p, q) in self.pairs_spatial]
        self._bb_wires: List[Tuple[int, int]] = [(2 * p + 1, 2 * q + 1) for (p, q) in self.pairs_spatial]
        self._ab_wires: List[Tuple[int, int]] = [(2 * p, 2 * q + 1) for (p, q) in self.pairs_spatial]
        self._ba_wires: List[Tuple[int, int]] = [(2 * p + 1, 2 * q) for (p, q) in self.pairs_spatial]

        # Basis modes u_k(p) for low-rank geminal (DCT-like sine basis on [1..N])
        self._uk: qml.numpy.ndarray = qml.numpy.zeros((self.Rg, N))
        norm = qml.numpy.sqrt(2.0 / (N + 1))
        for k in range(1, self.Rg + 1):
            for p in range(N):
                self._uk[k - 1, p] = norm * qml.numpy.sin(k * (p + 1) * qml.numpy.pi / (N + 1))
        # Pair basis for geminal
        self._pair_basis_rg: qml.numpy.ndarray = qml.numpy.zeros((self.Rg, self.n_pairs))
        for idx, (p, q) in enumerate(self.pairs_spatial):
            for k in range(self.Rg):
                self._pair_basis_rg[k, idx] = self._uk[k, p] * self._uk[k, q]

        # Spectral XY_A modes W_k(p,q) via eigenvectors of S
        S = qml.numpy.zeros((N, N))
        for p in range(N):
            for q in range(N):
                S[p, q] = 1.0 / (1.0 + abs(p - q))
        w, V = qml.numpy.linalg.eigh(S)
        V = V[:, ::-1]  # descending
        self._xyA_modes: qml.numpy.ndarray = qml.numpy.zeros((self.R_xy, self.n_pairs))
        for k in range(self.R_xy):
            vk = V[:, k]
            for idx, (p, q) in enumerate(self.pairs_spatial):
                self._xyA_modes[k, idx] = vk[p] * vk[q]

        # Distance-binned features for ZZ and XY_B
        dists = qml.numpy.array([abs(p - q) for (p, q) in self.pairs_spatial])
        self._zz_features: qml.numpy.ndarray = self._build_binned_features(dists, self.B_zz)
        self._xyB_features: qml.numpy.ndarray = self._build_binned_features(dists, self.M_xyB)

        # Seed matching per layer (single irrep block); pair between occupied and virtual indices
        self._seed_pairs_per_layer: List[List[Tuple[int, int]]] = []
        occ = int(qml.numpy.floor(self.n_electrons / 2))
        n_occ = max(0, min(occ, N))
        n_virt = max(0, N - n_occ)
        base_pairs: List[Tuple[int, int]] = []
        if self.seed_enabled and n_occ > 0 and n_virt > 0:
            # Pair around the Fermi level: (occ-1-k, occ+k)
            for k in range(min(n_occ, n_virt)):
                p = n_occ - 1 - k
                q = n_occ + k
                if p >= 0 and q < N:
                    base_pairs.append((p, q))
        for ell in range(self.layers):
            if not self.seed_enabled or not base_pairs:
                self._seed_pairs_per_layer.append([])
                continue
            # Rotate pairs per layer to widen coverage
            rot = ell % len(base_pairs)
            pairs = base_pairs[rot:] + base_pairs[:rot]
            self._seed_pairs_per_layer.append(pairs)

        # Precompute HF reference bitstring |HF>
        self.hf_state = self._build_hf_bitstring(n_spatial=self.n_spatial, n_electrons=self.n_electrons)

        # Parameter bookkeeping
        self._per_layer_counts: List[int] = []
        self._per_layer_slices: List[Tuple[int, int]] = []
        offset = 0
        for ell in range(self.layers):
            # s_k (Rg), t_k (Rg), gamma_ss (B), gamma_os (B), eta (1), seed theta (0/1), betaA (R_xy), betaB (M_xyB)
            count = (2 * self.Rg) + (2 * self.B_zz) + 1 + (1 if self._seed_pairs_per_layer[ell] else 0) + self.R_xy + self.M_xyB
            self._per_layer_counts.append(count)
            self._per_layer_slices.append((offset, offset + count))
            offset += count
        self.n_params = offset

    def _build_binned_features(self, dists: qml.numpy.ndarray, nbins: int) -> qml.numpy.ndarray:
        """Build normalized indicator features over integer distances with nbins bins.
        Each bin feature is normalized to unit L2 across pairs.
        Returns array of shape (nbins, n_pairs).
        """
        if nbins <= 1 or self.n_pairs == 0:
            f = qml.numpy.ones((1, self.n_pairs))
            # Normalize
            norm = qml.numpy.sqrt(qml.numpy.maximum(1e-12, qml.numpy.sum(f**2)))
            return f / norm
        max_d = int(qml.numpy.max(dists)) if self.n_pairs > 0 else 1
        # Partition distances 1..max_d into nbins bins; distance 0 not present here (p<q)
        edges = qml.numpy.linspace(0.5, max_d + 0.5, nbins + 1)
        feats = qml.numpy.zeros((nbins, self.n_pairs))
        for i in range(nbins):
            mask = qml.numpy.logical_and(dists > edges[i], dists <= edges[i + 1])
            idxs = qml.numpy.where(mask)[0]
            if len(idxs) > 0:
                feats[i, idxs] = 1.0
        # Normalize each feature vector
        for i in range(nbins):
            norm = qml.numpy.sqrt(qml.numpy.maximum(1e-12, qml.numpy.sum(feats[i] ** 2)))
            feats[i] = feats[i] / norm
        return feats

    def _build_hf_bitstring(self, n_spatial: int, n_electrons: int) -> qml.numpy.ndarray:
        """Construct the Hartree-Fock bitstring with interleaved spins [pα, pβ]."""
        n_qubits = 2 * n_spatial
        bits = qml.numpy.zeros(n_qubits, dtype=int)
        n_alpha = int(qml.numpy.ceil(n_electrons / 2))
        n_beta = int(qml.numpy.floor(n_electrons / 2))
        for p in range(min(n_alpha, n_spatial)):
            bits[2 * p] = 1
        for p in range(min(n_beta, n_spatial)):
            bits[2 * p + 1] = 1
        return bits

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-MIDSEED-ON ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare |HF> reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        if self.n_spatial <= 0 or self.n_pairs == 0:
            # Only on-site term applies if N_spatial <= 1; still include it per layer
            offset = 0
            for ell in range(self.layers):
                # Skip: s,t, gamma_ss, gamma_os, ... not acting if no pairs
                # Extract eta (after 2*Rg + 2*B)
                idx_start, idx_end = self._per_layer_slices[ell]
                i = idx_start
                i += 2 * self.Rg  # s_k, t_k
                i += 2 * self.B_zz  # gamma_ss, gamma_os
                eta = params[i]
                i += 1
                # seed theta present?
                if self._seed_pairs_per_layer[ell]:
                    i += 1
                # betaA, betaB skip
                # Apply on-site
                for p in range(self.n_spatial):
                    a, b = 2 * p, 2 * p + 1
                    qml.IsingZZ(phi=(-2.0 * eta), wires=[a, b])
            return

        # Iterate layers; apply in order: U_pair -> U_ZZ,on -> U_seed -> U_XY_A -> U_XY_B
        for ell in range(self.layers):
            idx_start, idx_end = self._per_layer_slices[ell]
            i = idx_start

            # 1) Geminal pair-first AGP
            # s_k (Rg)
            s_vec = params[i : i + self.Rg]
            i += self.Rg
            # t_k (Rg)
            t_vec = params[i : i + self.Rg]
            i += self.Rg

            # Compute kappa_pq and lambda_pq for all pairs
            # kappa[idx_pair] = sum_k s_k * basis[k, idx_pair]
            kappa_all = qml.numpy.tensordot(s_vec, self._pair_basis_rg, axes=1)
            lambda_all = qml.numpy.tensordot(t_vec, self._pair_basis_rg, axes=1)

            # Apply XY part: exp(i kappa (XX+YY)/2) -> IsingXY(phi=2*kappa)
            for idx_pair in range(self.n_pairs):
                phi_xy = 2.0 * kappa_all[idx_pair]
                aa = self._aa_wires[idx_pair]
                bb = self._bb_wires[idx_pair]
                qml.IsingXY(phi=phi_xy, wires=aa)
                qml.IsingXY(phi=phi_xy, wires=bb)

            # Apply ZZ part: exp(i lambda/4 * (ZpαZpβ + ZqαZqβ - ZpαZqβ - ZpβZqα))
            for (lambda_pq, (p, q)) in zip(lambda_all, self.pairs_spatial):
                # On-site terms (positive): phi_pl = -lambda/2
                qml.IsingZZ(phi=(-lambda_pq / 2.0), wires=[2 * p, 2 * p + 1])
                qml.IsingZZ(phi=(-lambda_pq / 2.0), wires=[2 * q, 2 * q + 1])
                # Cross terms (negative in exponent): phi_pl = +lambda/2
                qml.IsingZZ(phi=(lambda_pq / 2.0), wires=[2 * p, 2 * q + 1])
                qml.IsingZZ(phi=(lambda_pq / 2.0), wires=[2 * p + 1, 2 * q])

            # 2) Irrep-aware ZZ-Jastrow + global on-site
            # gamma_ss (B), gamma_os (B)
            gamma_ss = params[i : i + self.B_zz]
            i += self.B_zz
            gamma_os = params[i : i + self.B_zz]
            i += self.B_zz
            # eta (1)
            eta = params[i]
            i += 1

            # Build phi_ss/phi_os over pairs: phi = sum_b gamma_b * feature_b(pair)
            # Then apply IsingZZ with phi_pl = -phi/2 for each ZZ pair
            phi_ss = qml.numpy.tensordot(gamma_ss, self._zz_features, axes=1)
            phi_os = qml.numpy.tensordot(gamma_os, self._zz_features, axes=1)

            for idx_pair in range(self.n_pairs):
                # Same-spin ZZ on (pα,qα) and (pβ,qβ)
                qml.IsingZZ(phi=(-0.5 * phi_ss[idx_pair]), wires=self._aa_wires[idx_pair])
                qml.IsingZZ(phi=(-0.5 * phi_ss[idx_pair]), wires=self._bb_wires[idx_pair])
                # Opposite-spin ZZ on (pα,qβ) and (pβ,qα)
                qml.IsingZZ(phi=(-0.5 * phi_os[idx_pair]), wires=self._ab_wires[idx_pair])
                qml.IsingZZ(phi=(-0.5 * phi_os[idx_pair]), wires=self._ba_wires[idx_pair])

            # Global on-site ZZ: exp(i eta Z_{pα}Z_{pβ}) -> IsingZZ(phi=-2*eta)
            for p in range(self.n_spatial):
                qml.IsingZZ(phi=(-2.0 * eta), wires=[2 * p, 2 * p + 1])

            # 3) Mid-layer seed XY with irrep-tied angle across seed matching
            if self._seed_pairs_per_layer[ell]:
                theta_seed = params[i]
                i += 1
                phi_seed = 2.0 * theta_seed
                for (p, q) in self._seed_pairs_per_layer[ell]:
                    qml.IsingXY(phi=phi_seed, wires=[2 * p, 2 * q])
                    qml.IsingXY(phi=phi_seed, wires=[2 * p + 1, 2 * q + 1])

            # 4) Gaussian XY passes
            # XY_A spectral: betaA (R_xy)
            betaA = params[i : i + self.R_xy]
            i += self.R_xy
            thetaA = qml.numpy.tensordot(betaA, self._xyA_modes, axes=1)
            for idx_pair in range(self.n_pairs):
                phiA = 2.0 * thetaA[idx_pair]
                qml.IsingXY(phi=phiA, wires=self._aa_wires[idx_pair])
                qml.IsingXY(phi=phiA, wires=self._bb_wires[idx_pair])

            # XY_B feature-binned: betaB (M_xyB)
            betaB = params[i : i + self.M_xyB]
            i += self.M_xyB
            thetaB = qml.numpy.tensordot(betaB, self._xyB_features, axes=1)
            for idx_pair in range(self.n_pairs):
                phiB = 2.0 * thetaB[idx_pair]
                qml.IsingXY(phi=phiB, wires=self._aa_wires[idx_pair])
                qml.IsingXY(phi=phiB, wires=self._bb_wires[idx_pair])

        # End of circuit
        return
