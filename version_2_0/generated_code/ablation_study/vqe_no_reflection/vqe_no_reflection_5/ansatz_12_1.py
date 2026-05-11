from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class T2DWCommZBGIS(BaseVQEAnsatz):
    """Trial-2 Backbone + Distance-Weighted Commutator, Zero-Mean Two-Scale XY_A Bias,
    and Geminal Irrep Scalers (T2-DWComm-ZB-GIS).

    Gate order per macro-layer (applied right-to-left to |HF>):
    U_XY_B · U_XY_A(2S-ZM) · U_comm · U_ZZ · U_pair,scaled

    Defaults are device-independent and rely only on orbital/spin counts.

    Args:
        device: quantum device wrapper
        hamiltonian: molecular Hamiltonian (only get_* methods are used)
        n_irreps: number of symmetry blocks to partition spatial orbitals (default: 1)
        n_layers: number of macro-layers L (default: heuristic 2 or 3)
        enable_commutator: force enable/disable commutator (default: heuristic gate)
        geminal_rank: R_g (default: heuristic from kernel spectrum)
        xyA_rank: R for XY_A spectral basis (default: heuristic from kernel spectrum)
        zz_basis_size: B for ZZ Jastrow basis (default: min(6, ceil(sqrt(N_spatial))+1), floor 4 if N_spatial>=8)
        xyB_basis_size: M for XY_B feature basis (default: min(6, ceil(log2 N_spatial)))
        seed: optional integer seed to fix orientation choices
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_irreps: Optional[int] = None,
        n_layers: Optional[int] = None,
        enable_commutator: Optional[bool] = None,
        geminal_rank: Optional[int] = None,
        xyA_rank: Optional[int] = None,
        zz_basis_size: Optional[int] = None,
        xyB_basis_size: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Irrep partition (default: single block)
        self.n_irreps: int = 1 if n_irreps is None or n_irreps < 1 else int(n_irreps)
        self.irrep_of_orb: List[int] = self._build_irrep_partition(self.n_spatial, self.n_irreps)
        self.blocks: List[Tuple[int, int]] = self._build_blocks(self.n_irreps)
        self.n_blocks: int = len(self.blocks)

        # Proxy orbital energies (monotone ladder, centered)
        self.orb_energies: List[float] = self._proxy_orbital_energies(self.n_spatial)
        self.hl_gap: float = self._proxy_homo_lumo_gap(self.orb_energies, self.n_elec)

        # Pair features and bins per block
        (
            self.block_pairs,
            self.block_d_median,
            self.block_counts_short_long,
            self.all_pairs,
        ) = self._build_pairs_and_bins()

        # Kernel for spectral modes (distance-based surrogate)
        K = self._pair_kernel(self.n_spatial)
        evals, evecs = self._eigendecompose_symmetric(K)

        # Geminal rank R_g
        self.R_g: int = self._choose_rank(
            evals,
            n_spatial=self.n_spatial,
            high_cov=0.99,
            low_cov=0.95,
            cap_high=6,
            cap_low=4,
            user_rank=geminal_rank,
        )
        # XY_A spectral rank R
        self.R_xyA: int = self._choose_rank(
            evals,
            n_spatial=self.n_spatial,
            high_cov=0.99,
            low_cov=0.95,
            cap_high=6,
            cap_low=4,
            user_rank=xyA_rank,
            spectrum_flat_threshold=0.6,
        )

        # ZZ basis size B
        default_B = min(6, int(self.n_spatial ** 0.5 + 0.999) + 1)
        if self.n_spatial >= 8:
            default_B = max(4, default_B)
        self.B_zz: int = int(zz_basis_size) if zz_basis_size is not None else default_B
        self.B_zz = max(1, self.B_zz)

        # XY_B basis size M
        import math

        default_M = min(6, max(1, int(math.ceil(math.log2(max(2, self.n_spatial))))))
        self.M_xyB: int = int(xyB_basis_size) if xyB_basis_size is not None else default_M
        self.M_xyB = max(1, self.M_xyB)

        # Commutator gating and layers
        comm_gate_default = (self.hl_gap <= 0.25) or (self.R_g > 2)
        self.comm_enabled: bool = comm_gate_default if enable_commutator is None else bool(enable_commutator)

        L_default = 3 if comm_gate_default else 2
        self.n_layers: int = int(n_layers) if n_layers is not None else L_default
        self.n_layers = max(1, self.n_layers)

        # Spectral modes for geminal/XY_A (use global eigenvectors)
        evecs_arr = _np.array(evecs, dtype=float)
        self.spectral_modes: List[List[float]] = [list(evecs_arr[:, k]) for k in range(min(len(evals), max(self.R_g, self.R_xyA)))]

        # Precompute features for ZZ and XY_B bases per pair
        self.zz_features: Dict[Tuple[int, int], List[float]] = {}
        self.xyB_features: Dict[Tuple[int, int], List[float]] = {}
        for (p, q) in self.all_pairs:
            feats_zz = self._zz_feature_vector(p, q)
            feats_xyB = self._xyB_feature_vector(p, q)
            self.zz_features[(p, q)] = feats_zz[: self.B_zz] + [0.0] * max(0, self.B_zz - len(feats_zz))
            self.xyB_features[(p, q)] = feats_xyB[: self.M_xyB] + [0.0] * max(0, self.M_xyB - len(feats_xyB))

        # Build a single irrep-respecting perfect matching for commutator
        self.comm_matching: List[Tuple[int, int]] = self._build_commutator_matching()
        # Precompute commutator XY weights w_d(p,q)
        self.comm_wd: Dict[Tuple[int, int], float] = {}
        for (p, q) in self.comm_matching:
            I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
            if I > J:
                I, J = J, I
            dstar = self.block_d_median[(I, J)]
            dist = abs(p - q)
            # λ_d = 1.0, w_d = exp(dist - d*) with index-distance proxy
            wd = math.exp(float(dist - dstar))
            self.comm_wd[(p, q)] = float(wd)

        # Orientation seed
        self._seed = 0 if seed is None else int(seed)

        # Count parameters per layer
        self.params_per_layer: int = (
            2 * self.R_g  # s_k, t_k
            + self.n_irreps  # geminal irrep scalers c_I
            + self.B_zz * self.n_blocks  # ZZ gamma_{b,IJ}
            + (2 if self.comm_enabled else 0)  # a, b for commutator
            + self.R_xyA  # XY_A spectral beta_k
            + self.n_blocks  # XY_A zero-mean deltas per block
            + self.M_xyB  # XY_B beta_m
        )
        self.n_params: int = self.n_layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-DWComm-ZB-GIS ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        # Prepare Hartree-Fock |HF> (Jordan-Wigner: first n_elec spin-orbitals occupied)
        n_e = min(self.n_elec, self.n_qubits)
        for w in range(n_e):
            qml.PauliX(wires=w)

        # Apply L macro-layers
        offset = 0
        for layer in range(self.n_layers):
            # Slice parameters for this layer
            s_params = params[offset : offset + self.R_g]
            offset += self.R_g
            t_params = params[offset : offset + self.R_g]
            offset += self.R_g

            c_params = params[offset : offset + self.n_irreps]
            offset += self.n_irreps

            # ZZ Jastrow gammas per block
            zz_gammas: Dict[Tuple[int, int], qml.numpy.ndarray] = {}
            for blk in self.blocks:
                gam = params[offset : offset + self.B_zz]
                offset += self.B_zz
                zz_gammas[blk] = gam

            # Commutator angles
            if self.comm_enabled:
                a_angle = params[offset]
                b_angle = params[offset + 1]
                offset += 2
            else:
                a_angle = None
                b_angle = None

            # XY_A spectral betas and block deltas
            betaA = params[offset : offset + self.R_xyA]
            offset += self.R_xyA

            delta_blocks: Dict[Tuple[int, int], float] = {}
            for blk in self.blocks:
                # keep differentiability; avoid casting to float (ArrayBox)
                delta_blocks[blk] = params[offset]
                offset += 1

            # XY_B betas
            betaB = params[offset : offset + self.M_xyB]
            offset += self.M_xyB

            # Orientation alternation
            forward = ((layer + self._seed) % 2 == 0)
            pair_order = self.all_pairs if forward else list(reversed(self.all_pairs))

            # 1) U_pair,scaled: AGP-like XY and correlated ZZ between spatial pair p<q
            for (p, q) in pair_order:
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                cI = c_params[I]
                cJ = c_params[J]
                scale_c = cI * cJ

                # kappa_{pq} = sum_k s_k * (c_I c_J) * u_k(p) u_k(q)
                kappa = 0.0
                lam = 0.0
                for k in range(self.R_g):
                    ukp = self.spectral_modes[k][p]
                    ukq = self.spectral_modes[k][q]
                    kappa = kappa + s_params[k] * scale_c * ukp * ukq
                    lam = lam + t_params[k] * scale_c * ukp * ukq

                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1

                # XY on alpha-alpha and beta-beta: IsingXY(phi = 2*kappa)
                phi_xy = 2.0 * kappa
                qml.IsingXY(phi=phi_xy, wires=[pa, qa])
                qml.IsingXY(phi=phi_xy, wires=[pb, qb])

                # ZZ geminal structure: ± lambda /4 per pair of spin orbitals
                # Use IsingZZ(phi=-coeff/2) since IsingZZ(phi) = exp(-i phi/2 ZZ)
                qml.IsingZZ(phi=-0.5 * lam, wires=[pa, pb])  # +
                qml.IsingZZ(phi=-0.5 * lam, wires=[qa, qb])  # +
                qml.IsingZZ(phi=+0.5 * lam, wires=[pa, qb])  # -
                qml.IsingZZ(phi=+0.5 * lam, wires=[pb, qa])  # -

            # 2) U_ZZ: irrep-aware ZZ-Jastrow (tied across spin channels)
            for (p, q) in pair_order:
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                if I > J:
                    I, J = J, I
                gam = zz_gammas[(I, J)]
                feats = self.zz_features[(p, q)]
                phi_val = 0.0
                for b in range(self.B_zz):
                    phi_val = phi_val + gam[b] * feats[b]
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                # Apply to all same and cross spin pairs with the same phase
                zphi = -0.5 * phi_val
                qml.IsingZZ(phi=zphi, wires=[pa, qa])
                qml.IsingZZ(phi=zphi, wires=[pb, qb])
                qml.IsingZZ(phi=zphi, wires=[pa, qb])
                qml.IsingZZ(phi=zphi, wires=[pb, qa])

            # 3) U_comm: gated distance-weighted commutator
            if self.comm_enabled:
                # e^{i a A}
                for (p, q) in self.comm_matching:
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    zphi = -0.5 * a_angle  # since each ZZ term has coeff a/4
                    qml.IsingZZ(phi=zphi, wires=[pa, qa])
                    qml.IsingZZ(phi=zphi, wires=[pa, qb])
                    qml.IsingZZ(phi=zphi, wires=[pb, qa])
                    qml.IsingZZ(phi=zphi, wires=[pb, qb])
                # e^{i b B_w}
                for (p, q) in self.comm_matching:
                    wd = self.comm_wd[(p, q)]
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    qml.IsingXY(phi=2.0 * b_angle * wd, wires=[pa, qa])
                    qml.IsingXY(phi=2.0 * b_angle * wd, wires=[pb, qb])
                # e^{-i a A}
                for (p, q) in self.comm_matching:
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    zphi = +0.5 * a_angle
                    qml.IsingZZ(phi=zphi, wires=[pa, qa])
                    qml.IsingZZ(phi=zphi, wires=[pa, qb])
                    qml.IsingZZ(phi=zphi, wires=[pb, qa])
                    qml.IsingZZ(phi=zphi, wires=[pb, qb])

            # 4) U_XY_A with zero-mean two-scale bias per block
            for (p, q) in pair_order:
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                blk = (I, J) if I <= J else (J, I)
                # spectral contribution: sum_k beta_k * W_k(p,q) with W_k = u_k(p) u_k(q)
                theta = 0.0
                for k in range(self.R_xyA):
                    ukp = self.spectral_modes[k][p]
                    ukq = self.spectral_modes[k][q]
                    theta = theta + betaA[k] * ukp * ukq
                # zero-mean two-scale bias within the block
                n_short, n_long = self.block_counts_short_long[blk]
                n_tot = max(1, n_short + n_long)
                dstar = self.block_d_median[blk]
                is_short = 1 if abs(p - q) < dstar else 0
                # zeta_short = (n_long/n_tot) * delta; zeta_long = -(n_short/n_tot) * delta
                delta = delta_blocks[blk]
                theta = theta + (n_long / n_tot) * delta * is_short + (-(n_short / n_tot) * delta) * (1 - is_short)

                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                qml.IsingXY(phi=2.0 * theta, wires=[pa, qa])
                qml.IsingXY(phi=2.0 * theta, wires=[pb, qb])

            # 5) U_XY_B feature-binned
            for (p, q) in pair_order:
                feats = self.xyB_features[(p, q)]
                thetaB = 0.0
                for m in range(self.M_xyB):
                    thetaB = thetaB + betaB[m] * feats[m]
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                qml.IsingXY(phi=2.0 * thetaB, wires=[pa, qa])
                qml.IsingXY(phi=2.0 * thetaB, wires=[pb, qb])

    # -----------------------------
    # Helpers (no external state access beyond allowed get_* methods)
    # -----------------------------

    @staticmethod
    def _build_irrep_partition(n_spatial: int, n_irreps: int) -> List[int]:
        if n_irreps <= 1:
            return [0] * n_spatial
        # Equal-size contiguous blocks
        sizes = [n_spatial // n_irreps] * n_irreps
        for i in range(n_spatial % n_irreps):
            sizes[i] += 1
        irrep = []
        for I, sz in enumerate(sizes):
            irrep.extend([I] * sz)
        return irrep

    @staticmethod
    def _build_blocks(n_irreps: int) -> List[Tuple[int, int]]:
        blks: List[Tuple[int, int]] = []
        for I in range(n_irreps):
            for J in range(I, n_irreps):
                blks.append((I, J))
        return blks

    @staticmethod
    def _proxy_orbital_energies(n_spatial: int) -> List[float]:
        if n_spatial <= 1:
            return [0.0]
        center = 0.5 * (n_spatial - 1)
        scale = float(n_spatial)
        return [float((i - center) / scale) for i in range(n_spatial)]

    @staticmethod
    def _proxy_homo_lumo_gap(eps: List[float], n_elec: int) -> float:
        n_alpha_occ = max(0, n_elec // 2)
        if n_alpha_occ == 0 or n_alpha_occ >= len(eps):
            return 1.0
        h = n_alpha_occ - 1
        l = min(len(eps) - 1, h + 1)
        return float(abs(eps[l] - eps[h]))

    def _build_pairs_and_bins(self) -> Tuple[
        Dict[Tuple[int, int], List[Tuple[int, int]]],
        Dict[Tuple[int, int], int],
        Dict[Tuple[int, int], Tuple[int, int]],
        List[Tuple[int, int]],
    ]:
        block_pairs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {blk: [] for blk in self.blocks}
        all_pairs: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                blk = (I, J) if I <= J else (J, I)
                block_pairs[blk].append((p, q))
                all_pairs.append((p, q))
        # Median index-distance per block and short/long counts
        block_d_median: Dict[Tuple[int, int], int] = {}
        block_counts: Dict[Tuple[int, int], Tuple[int, int]] = {}
        for blk, pairs in block_pairs.items():
            dists = [abs(p - q) for (p, q) in pairs]
            if not dists:
                dstar = 1
            else:
                ds = sorted(dists)
                mid = len(ds) // 2
                dstar = ds[mid]
            block_d_median[blk] = dstar
            n_short = sum(1 for (p, q) in pairs if abs(p - q) < dstar)
            n_long = sum(1 for (p, q) in pairs if abs(p - q) >= dstar)
            block_counts[blk] = (n_short, n_long)
        return block_pairs, block_d_median, block_counts, all_pairs

    @staticmethod
    def _pair_kernel(n_spatial: int):
        import numpy as _np

        K = _np.zeros((n_spatial, n_spatial), dtype=float)
        for i in range(n_spatial):
            for j in range(n_spatial):
                K[i, j] = 1.0 / (1.0 + abs(i - j))
        return K

    @staticmethod
    def _eigendecompose_symmetric(K) -> Tuple[List[float], List[List[float]]]:
        import numpy as _np

        if K.shape[0] == 0:
            return [], []
        w, V = _np.linalg.eigh(K)
        # sort descending
        idx = _np.argsort(w)[::-1]
        w = w[idx]
        V = V[:, idx]
        return list(map(float, w)), V.tolist()

    @staticmethod
    def _choose_rank(
        evals: List[float],
        n_spatial: int,
        high_cov: float,
        low_cov: float,
        cap_high: int,
        cap_low: int,
        user_rank: Optional[int] = None,
        spectrum_flat_threshold: Optional[float] = None,
    ) -> int:
        if user_rank is not None and user_rank > 0:
            return int(user_rank)
        if not evals:
            return 1
        import numpy as _np

        ew = _np.array(evals, dtype=float)
        s1 = ew[0]
        cov_target = low_cov
        cap = cap_low
        if n_spatial >= 10:
            cov_target = high_cov
            cap = cap_high
        if spectrum_flat_threshold is not None and s1 > 0:
            # if spectrum is flat, prefer higher coverage
            if (ew[min(len(ew) - 1, cap_low - 1)] / s1) > spectrum_flat_threshold and n_spatial >= 10:
                cov_target = high_cov
                cap = cap_high
        csum = _np.cumsum(ew)
        total = csum[-1] if csum[-1] > 0 else 1.0
        R = 1
        for r in range(1, min(cap, len(ew)) + 1):
            if csum[r - 1] / total >= cov_target:
                R = r
                break
            R = r
        return max(1, int(R))

    def _zz_feature_vector(self, p: int, q: int) -> List[float]:
        # Features: 1, r, r^2, de, de^2, r*de, r^3, de^3 ...
        nS = max(1, self.n_spatial - 1)
        r = abs(p - q) / nS
        de = abs(self.orb_energies[p] - self.orb_energies[q])
        feats = [
            1.0,
            r,
            r * r,
            de,
            de * de,
            r * de,
            r * r * r,
            de * de * de,
            (r * r) * de,
            r * (de * de),
        ]
        return feats

    def _xyB_feature_vector(self, p: int, q: int) -> List[float]:
        # Smooth radial and energy Gaussians
        import numpy as _np

        nS = max(1, self.n_spatial - 1)
        r = abs(p - q) / nS
        de = abs(self.orb_energies[p] - self.orb_energies[q])
        # centers for distance and de
        M = max(1, self.M_xyB)
        cd = _np.linspace(0.0, 1.0, num=min(M, 3))
        ce = _np.linspace(0.0, max(1e-6, max(self.orb_energies) - min(self.orb_energies)), num=max(1, M - len(cd)))
        feats: List[float] = []
        sigma_d = 0.35
        sigma_e = 0.35 * (ce[1] - ce[0]) if len(ce) > 1 else 0.25
        for c in cd:
            feats.append(_np.exp(-0.5 * ((r - c) / max(1e-6, sigma_d)) ** 2))
        for c in ce:
            feats.append(_np.exp(-0.5 * ((de - c) / max(1e-6, sigma_e)) ** 2))
        return feats

    def _build_commutator_matching(self) -> List[Tuple[int, int]]:
        # Simple irrep-respecting greedy matching within each irrep block
        matched = [False] * self.n_spatial
        pairs: List[Tuple[int, int]] = []
        # try within same irrep first
        for I in range(self.n_irreps):
            idxs = [i for i in range(self.n_spatial) if self.irrep_of_orb[i] == I and not matched[i]]
            for k in range(0, len(idxs) - 1, 2):
                p, q = idxs[k], idxs[k + 1]
                matched[p] = matched[q] = True
                pairs.append((p, q))
        # then across irreps for any leftover
        leftovers = [i for i in range(self.n_spatial) if not matched[i]]
        for k in range(0, len(leftovers) - 1, 2):
            p, q = leftovers[k], leftovers[k + 1]
            pairs.append((p, q))
        return pairs
