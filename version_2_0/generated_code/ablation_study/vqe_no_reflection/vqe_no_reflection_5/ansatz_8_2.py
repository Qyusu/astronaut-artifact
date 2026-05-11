from typing import List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class T2SPLITSEEDON(BaseVQEAnsatz):
    """Trial-2 Backbone with Split Mid-Seed (Dual Matchings) and On-Site Jastrow (T2-SPLITSEED-ON).

    Macro-layer (right-to-left): U_XY_B · U_XY_A · U_seed2 · U_ZZ,on · U_pair applied on |HF>.

    Defaults favor accuracy with O(N^2) gates and symmetry preservation (N, Sz) via spin-tying.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        layers: number of macro-layers (>=1). Default: 2
        rank_geminal: low-rank R_g for geminal factorization. If None, auto-select. Default: None
        rank_xy: rank R for spectral XY_A. If None, auto-select. Default: None
        bins_zz: number of ZZ-Jastrow distance bins B. If None, auto-select. Default: None
        bins_xyB: number of XY_B bins M. If None, auto-select. Default: None
        delta_hl: HOMO-LUMO gap estimate (Eh) for seed gating. If None, seed enabled. Default: None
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
        try:
            nelec_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec_active = 0
        if nelec_active and nelec_active > 0:
            self.n_electrons: int = nelec_active
        else:
            self.n_electrons = int(self.hamiltonian.get_electrons())

        # Layers
        self.layers: int = max(1, int(layers))
        N = self.n_spatial

        # Auto-select R_g using surrogate decaying spectrum (coverage rule and caps)
        if rank_geminal is None:
            Rg_cap = 6 if N >= 10 else 4
            eig = qml.numpy.array([1.0 / ((k + 1) ** 2) for k in range(min(N, Rg_cap))])
            cum = qml.numpy.cumsum(eig)
            total = cum[-1] if len(cum) > 0 else 1.0
            thr = 0.99 if N >= 10 else 0.95
            Rg = int(qml.numpy.argmax(cum >= thr * total)) + 1 if len(cum) > 0 else 2
            self.Rg: int = int(min(max(2, Rg), Rg_cap))
        else:
            self.Rg = int(max(1, rank_geminal))

        # Auto-select R for XY_A via eigen-decomposition of a screened kernel
        if rank_xy is None:
            S = qml.numpy.zeros((N, N))
            for p in range(N):
                for q in range(N):
                    S[p, q] = 1.0 / (1.0 + abs(p - q))
            if N > 0:
                w, V = qml.numpy.linalg.eigh(S)
            else:
                w = qml.numpy.array([1.0])
                V = qml.numpy.ones((1, 1))
            w = w[::-1]
            V = V[:, ::-1]
            cap = 6 if N >= 10 else 4
            flat = False
            if len(w) > 1 and w[0] > 1e-12:
                flat = (w[min(cap, len(w) - 1)] / w[0]) > 0.6
            thr = 0.99 if (N >= 10 and flat) else 0.95
            csum = qml.numpy.cumsum(w)
            total = csum[-1] if len(csum) > 0 else 1.0
            R = int(qml.numpy.argmax(csum >= thr * total)) + 1 if len(csum) > 0 else 2
            self.R_xy: int = int(min(max(2 if N >= 2 else 1, R), cap))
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

        # Seed gating heuristic
        self.delta_hl: Optional[float] = delta_hl
        self.seed_enabled: bool = True
        if self.delta_hl is not None and self.delta_hl > 0.35 and self.Rg == 2:
            self.seed_enabled = False

        # Precompute pair indices (spatial) and spin-orbital wire pairs
        self.pairs_spatial: List[Tuple[int, int]] = [(p, q) for p in range(N) for q in range(p + 1, N)]
        self.n_pairs: int = len(self.pairs_spatial)
        self._aa_wires: List[Tuple[int, int]] = [(2 * p, 2 * q) for (p, q) in self.pairs_spatial]
        self._bb_wires: List[Tuple[int, int]] = [(2 * p + 1, 2 * q + 1) for (p, q) in self.pairs_spatial]
        self._ab_wires: List[Tuple[int, int]] = [(2 * p, 2 * q + 1) for (p, q) in self.pairs_spatial]
        self._ba_wires: List[Tuple[int, int]] = [(2 * p + 1, 2 * q) for (p, q) in self.pairs_spatial]

        # Low-rank geminal basis u_k(p) (sine basis) and pair projection for kappa/lambda
        self._uk: qml.numpy.ndarray = qml.numpy.zeros((self.Rg, N))
        if N > 0:
            norm = qml.numpy.sqrt(2.0 / (N + 1))
            for k in range(1, self.Rg + 1):
                for p in range(N):
                    self._uk[k - 1, p] = norm * qml.numpy.sin(k * (p + 1) * qml.numpy.pi / (N + 1))
        self._pair_basis_rg: qml.numpy.ndarray = qml.numpy.zeros((self.Rg, self.n_pairs))
        for idx, (p, q) in enumerate(self.pairs_spatial):
            for k in range(self.Rg):
                self._pair_basis_rg[k, idx] = self._uk[k, p] * self._uk[k, q]

        # Spectral XY_A modes from eigenvectors of S
        S = qml.numpy.zeros((N, N))
        for p in range(N):
            for q in range(N):
                S[p, q] = 1.0 / (1.0 + abs(p - q))
        if N > 0:
            w, V = qml.numpy.linalg.eigh(S)
            V = V[:, ::-1]
        else:
            V = qml.numpy.ones((1, 1))
        self._xyA_modes: qml.numpy.ndarray = qml.numpy.zeros((self.R_xy, self.n_pairs))
        for k in range(min(self.R_xy, V.shape[1])):
            vk = V[:, k]
            for idx, (p, q) in enumerate(self.pairs_spatial):
                self._xyA_modes[k, idx] = vk[p] * vk[q]

        # Feature-binned distances for ZZ and XY_B
        dists = qml.numpy.array([abs(p - q) for (p, q) in self.pairs_spatial])
        self._zz_features: qml.numpy.ndarray = self._build_binned_features(dists, self.B_zz)
        self._xyB_features: qml.numpy.ndarray = self._build_binned_features(dists, self.M_xyB)

        # Seed matchings per layer (two split matchings), single irrep block assumed
        occ = int(qml.numpy.floor(self.n_electrons / 2))
        n_occ = max(0, min(occ, N))
        n_virt = max(0, N - n_occ)
        base_M1: List[Tuple[int, int]] = []
        base_M2: List[Tuple[int, int]] = []
        if self.seed_enabled and n_occ > 0 and n_virt > 0:
            size1 = min(n_occ, n_virt)
            for k in range(size1):
                p = n_occ - 1 - k
                q = n_occ + k
                if 0 <= p < N and 0 <= q < N:
                    base_M1.append((p, q))
            size2 = max(0, min(n_occ - 1, n_virt - 1))
            for k in range(size2):
                p = n_occ - 2 - k
                q = n_occ + 1 + k
                if 0 <= p < N and 0 <= q < N:
                    base_M2.append((p, q))
        self._seed_pairs1_per_layer: List[List[Tuple[int, int]]] = []
        self._seed_pairs2_per_layer: List[List[Tuple[int, int]]] = []
        for ell in range(self.layers):
            if not self.seed_enabled or (not base_M1 and not base_M2):
                self._seed_pairs1_per_layer.append([])
                self._seed_pairs2_per_layer.append([])
                continue
            if base_M1:
                rot1 = ell % len(base_M1)
                M1 = base_M1[rot1:] + base_M1[:rot1]
            else:
                M1 = []
            if base_M2:
                rot2 = (ell + 1) % len(base_M2)
                M2 = base_M2[rot2:] + base_M2[:rot2]
            else:
                M2 = []
            self._seed_pairs1_per_layer.append(M1)
            self._seed_pairs2_per_layer.append(M2)

        # HF reference state
        self.hf_state = self._build_hf_bitstring(n_spatial=self.n_spatial, n_electrons=self.n_electrons)

        # Parameter bookkeeping
        self._per_layer_counts: List[int] = []
        self._per_layer_slices: List[Tuple[int, int]] = []
        offset = 0
        for ell in range(self.layers):
            has_seed = bool(self._seed_pairs1_per_layer[ell] or self._seed_pairs2_per_layer[ell])
            count = (2 * self.Rg) + self.B_zz + 1 + (1 if has_seed else 0) + self.R_xy + self.M_xyB
            self._per_layer_counts.append(count)
            self._per_layer_slices.append((offset, offset + count))
            offset += count
        self.n_params = offset

    def _build_binned_features(self, dists: qml.numpy.ndarray, nbins: int) -> qml.numpy.ndarray:
        """Distance-binned indicator features (L2-normalized per bin).
        Returns array of shape (nbins, n_pairs).
        """
        if self.n_pairs == 0:
            return qml.numpy.zeros((nbins, 0))
        if nbins <= 1:
            f = qml.numpy.ones((1, self.n_pairs))
            norm = qml.numpy.sqrt(qml.numpy.maximum(1e-12, qml.numpy.sum(f**2)))
            return f / norm
        max_d = int(qml.numpy.max(dists)) if self.n_pairs > 0 else 1
        edges = qml.numpy.linspace(0.5, max_d + 0.5, nbins + 1)
        feats = qml.numpy.zeros((nbins, self.n_pairs))
        for i in range(nbins):
            mask = qml.numpy.logical_and(dists > edges[i], dists <= edges[i + 1])
            idxs = qml.numpy.where(mask)[0]
            if len(idxs) > 0:
                feats[i, idxs] = 1.0
        for i in range(nbins):
            norm = qml.numpy.sqrt(qml.numpy.maximum(1e-12, qml.numpy.sum(feats[i] ** 2)))
            feats[i] = feats[i] / norm
        return feats

    def _build_hf_bitstring(self, n_spatial: int, n_electrons: int) -> qml.numpy.ndarray:
        """Construct Hartree-Fock bitstring with interleaved spins [pα, pβ]."""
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
        """Define the T2-SPLITSEED-ON ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare |HF> reference
        qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        # Iterate layers; order: U_pair -> U_ZZ,on -> U_seed2 -> U_XY_A -> U_XY_B
        for ell in range(self.layers):
            idx_start, idx_end = self._per_layer_slices[ell]
            i = idx_start

            # 1) Geminal AGP: s_k and t_k (low-rank factorizations)
            s_vec = params[i : i + self.Rg]
            i += self.Rg
            t_vec = params[i : i + self.Rg]
            i += self.Rg

            if self.n_pairs > 0:
                kappa_all = qml.numpy.tensordot(s_vec, self._pair_basis_rg, axes=1)
                lambda_all = qml.numpy.tensordot(t_vec, self._pair_basis_rg, axes=1)

                # XY part: exp(i kappa (XX+YY)/2) -> IsingXY(phi=2*kappa)
                for idx_pair in range(self.n_pairs):
                    phi_xy = 2.0 * kappa_all[idx_pair]
                    qml.IsingXY(phi=phi_xy, wires=self._aa_wires[idx_pair])
                    qml.IsingXY(phi=phi_xy, wires=self._bb_wires[idx_pair])

                # ZZ structured part per spatial pair
                for (lam_pq, (p, q)) in zip(lambda_all, self.pairs_spatial):
                    qml.IsingZZ(phi=(-lam_pq / 2.0), wires=[2 * p, 2 * p + 1])
                    qml.IsingZZ(phi=(-lam_pq / 2.0), wires=[2 * q, 2 * q + 1])
                    qml.IsingZZ(phi=(lam_pq / 2.0), wires=[2 * p, 2 * q + 1])
                    qml.IsingZZ(phi=(lam_pq / 2.0), wires=[2 * p + 1, 2 * q])

            # 2) ZZ-Jastrow with global on-site
            gamma = params[i : i + self.B_zz]
            i += self.B_zz
            eta = params[i]
            i += 1

            if self.n_pairs > 0:
                phi_all = qml.numpy.tensordot(gamma, self._zz_features, axes=1)
                for idx_pair in range(self.n_pairs):
                    phi_pair = -0.5 * phi_all[idx_pair]
                    qml.IsingZZ(phi=phi_pair, wires=self._aa_wires[idx_pair])
                    qml.IsingZZ(phi=phi_pair, wires=self._bb_wires[idx_pair])
                    qml.IsingZZ(phi=phi_pair, wires=self._ab_wires[idx_pair])
                    qml.IsingZZ(phi=phi_pair, wires=self._ba_wires[idx_pair])

            # Global on-site ZZ: exp(i eta Z_{pα}Z_{pβ}) -> IsingZZ(phi=-2*eta)
            for p in range(self.n_spatial):
                qml.IsingZZ(phi=(-2.0 * eta), wires=[2 * p, 2 * p + 1])

            # 3) Split mid-seed XY (two matchings) with shared angle; each matching uses theta = ϑ/2
            has_seed = bool(self._seed_pairs1_per_layer[ell] or self._seed_pairs2_per_layer[ell])
            if has_seed:
                theta_seed = params[i]
                i += 1
                # Each matching uses theta = theta_seed/2, so IsingXY phi = 2*(theta_seed/2) = theta_seed
                phi_seed = theta_seed
                for (p, q) in self._seed_pairs1_per_layer[ell]:
                    qml.IsingXY(phi=phi_seed, wires=[2 * p, 2 * q])
                    qml.IsingXY(phi=phi_seed, wires=[2 * p + 1, 2 * q + 1])
                for (p, q) in self._seed_pairs2_per_layer[ell]:
                    qml.IsingXY(phi=phi_seed, wires=[2 * p, 2 * q])
                    qml.IsingXY(phi=phi_seed, wires=[2 * p + 1, 2 * q + 1])

            # 4) XY_A spectral
            betaA = params[i : i + self.R_xy]
            i += self.R_xy
            if self.n_pairs > 0:
                thetaA = qml.numpy.tensordot(betaA, self._xyA_modes, axes=1)
                for idx_pair in range(self.n_pairs):
                    phiA = 2.0 * thetaA[idx_pair]
                    qml.IsingXY(phi=phiA, wires=self._aa_wires[idx_pair])
                    qml.IsingXY(phi=phiA, wires=self._bb_wires[idx_pair])

            # 5) XY_B feature-binned
            betaB = params[i : i + self.M_xyB]
            i += self.M_xyB
            if self.n_pairs > 0:
                thetaB = qml.numpy.tensordot(betaB, self._xyB_features, axes=1)
                for idx_pair in range(self.n_pairs):
                    phiB = 2.0 * thetaB[idx_pair]
                    qml.IsingXY(phi=phiB, wires=self._aa_wires[idx_pair])
                    qml.IsingXY(phi=phiB, wires=self._bb_wires[idx_pair])

        return
