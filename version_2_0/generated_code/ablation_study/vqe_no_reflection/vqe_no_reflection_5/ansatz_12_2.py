from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class T2NDWCommZBAda(BaseVQEAnsatz):
    """Trial-2 Backbone + Normalized Distance-Weighted Commutator, Zero-Mean Bias, and Adaptive Weighting
    (T2-NDWComm-ZB-Ada).

    Macro-layer per order (applied right-to-left):
      U_XY_B · U_XY_A(2S-ZM) · U_comm(norm) · U_ZZ · U_pair,scaled

    Hyperparameters have robust defaults determined from the Hamiltonian size only.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_irreps: int | None = None,
        n_layers: int | None = None,
        enable_commutator: bool | None = None,
        geminal_rank: int | None = None,
        xyA_rank: int | None = None,
        zz_basis_size: int | None = None,
        xyB_basis_size: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Irrep partition (default to single block)
        self.n_irreps: int = 1 if not n_irreps or n_irreps < 1 else int(n_irreps)
        self.irrep_of_orb: list[int] = self._build_irrep_partition(self.n_spatial, self.n_irreps)
        self.blocks: list[tuple[int, int]] = self._build_blocks(self.n_irreps)
        self.n_blocks: int = len(self.blocks)

        # Proxy orbital energies and HOMO-LUMO gap
        self.orb_energies: list[float] = self._proxy_orbital_energies(self.n_spatial)
        self.hl_gap: float = self._proxy_homo_lumo_gap(self.orb_energies, self.n_elec)

        # Build block pairs, distances, and short/long bins
        (
            self.block_pairs,
            self.block_d_median,
            self.block_d_uq,
            self.block_counts_short_long,
            self.all_pairs,
        ) = self._build_pairs_and_bins()

        # Pair kernel (distance-based surrogate) and spectral modes
        K = self._pair_kernel(self.n_spatial)
        evals, evecs = self._eigendecompose_symmetric(K)

        # Ranks with coverage floors and caps
        self.R_g: int = self._choose_rank(
            evals=evals,
            n_spatial=self.n_spatial,
            high_cov=0.99,
            low_cov=0.95,
            cap_high=6,
            cap_low=4,
            user_rank=geminal_rank,
        )
        self.R_xyA: int = max(
            2,
            self._choose_rank(
                evals=evals,
                n_spatial=self.n_spatial,
                high_cov=0.99,
                low_cov=0.95,
                cap_high=6,
                cap_low=4,
                user_rank=xyA_rank,
                spectrum_flat_threshold=0.6,
            ),
        )

        # Feature basis sizes
        default_B = min(6, int(self.n_spatial ** 0.5 + 0.999) + 1)
        if self.n_spatial >= 8:
            default_B = max(4, default_B)
        self.B_zz: int = max(1, int(default_B if zz_basis_size is None else zz_basis_size))

        import math as _math

        default_M = min(6, max(1, int(_math.ceil(_math.log2(max(2, self.n_spatial))))))
        self.M_xyB: int = max(1, int(default_M if xyB_basis_size is None else xyB_basis_size))

        # Commutator gating and layers
        comm_gate_default = (self.hl_gap <= 0.25) or (self.R_g > 2)
        self.comm_enabled: bool = comm_gate_default if enable_commutator is None else bool(enable_commutator)
        L_default = 3 if comm_gate_default else 2
        self.n_layers: int = max(1, int(L_default if n_layers is None else n_layers))

        # Spectral modes (use global eigenvectors up to max rank needed)
        self.spectral_modes: list[list[float]] = [list(evecs[:, k]) for k in range(min(len(evals), max(self.R_g, self.R_xyA)))]

        # Precompute ZZ and XY_B features
        self.zz_features: dict[tuple[int, int], list[float]] = {}
        self.xyB_features: dict[tuple[int, int], list[float]] = {}
        for (p, q) in self.all_pairs:
            feats_zz = self._zz_feature_vector(p, q)
            feats_xyB = self._xyB_feature_vector(p, q)
            self.zz_features[(p, q)] = feats_zz[: self.B_zz] + [0.0] * max(0, self.B_zz - len(feats_zz))
            self.xyB_features[(p, q)] = feats_xyB[: self.M_xyB] + [0.0] * max(0, self.M_xyB - len(feats_xyB))

        # Build normalized, adaptively weighted commutator ingredients
        self.comm_matching: list[tuple[int, int]] = self._build_commutator_matching()
        # Adaptive lambda_d per block and weights w_d(p,q)
        self.block_lambda_d: dict[tuple[int, int], float] = {}
        for blk in self.blocks:
            d_star = max(1.0, float(self.block_d_median[blk]))
            d_hi = max(d_star + 1e-6, float(self.block_d_uq[blk]))
            lam = _math.log(2.0) / max(1e-6, (d_hi - d_star))
            self.block_lambda_d[blk] = lam
        self.comm_wd: dict[tuple[int, int], float] = {}
        for (p, q) in self.comm_matching:
            I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
            blk = (I, J) if I <= J else (J, I)
            d_star = float(self.block_d_median[blk])
            lam = float(self.block_lambda_d[blk])
            dist = float(abs(p - q))
            wd = _math.exp(lam * (dist - d_star))
            self.comm_wd[(p, q)] = wd
        # Normalization factors (approximate Frobenius)
        P = max(1, len(self.comm_matching))
        self.comm_normA: float = 0.5 * (P ** 0.5)  # per analysis of A's Frobenius
        sum_w2 = sum((wd * wd) for wd in self.comm_wd.values())
        self.comm_normB: float = (sum_w2 ** 0.5) if sum_w2 > 0 else 1.0

        # Orientation seed
        self._seed: int = 0 if seed is None else int(seed)

        # Count parameters per layer
        self.params_per_layer: int = (
            2 * self.R_g  # s_k, t_k
            + self.n_irreps  # geminal irrep scalers c_I
            + self.B_zz * self.n_blocks  # ZZ gammas per block
            + (2 if self.comm_enabled else 0)  # a, b
            + self.R_xyA  # XY_A spectral betas
            + self.n_blocks  # XY_A zero-mean deltas per block
            + self.M_xyB  # XY_B betas
        )
        self.n_params: int = self.n_layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-NDWComm-ZB-Ada ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare reference |HF> via Jordan-Wigner filling of the lowest n_elec spin orbitals
        n_e = min(int(self.n_elec), self.n_qubits)
        for w in range(n_e):
            qml.PauliX(wires=w)

        # Apply layers
        idx = 0
        for layer in range(self.n_layers):
            # Extract parameters for this layer in fixed order
            s_params = params[idx : idx + self.R_g]
            idx += self.R_g
            t_params = params[idx : idx + self.R_g]
            idx += self.R_g

            c_params = params[idx : idx + self.n_irreps]
            idx += self.n_irreps

            zz_gammas: dict[tuple[int, int], qml.numpy.ndarray] = {}
            for blk in self.blocks:
                gam = params[idx : idx + self.B_zz]
                idx += self.B_zz
                zz_gammas[blk] = gam

            if self.comm_enabled:
                a_angle = params[idx]
                b_angle = params[idx + 1]
                idx += 2
            else:
                a_angle = None
                b_angle = None

            betaA = params[idx : idx + self.R_xyA]
            idx += self.R_xyA

            delta_blocks: dict[tuple[int, int], qml.numpy.ndarray] = {}
            for blk in self.blocks:
                delta_blocks[blk] = params[idx]
                idx += 1

            betaB = params[idx : idx + self.M_xyB]
            idx += self.M_xyB

            # Orientation alternation across layers
            forward = ((layer + self._seed) % 2 == 0)
            pair_order = self.all_pairs if forward else list(reversed(self.all_pairs))

            # 1) U_pair,scaled: geminal XY and correlated on-site ZZ structure
            for (p, q) in pair_order:
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                cI = c_params[I]
                cJ = c_params[J]
                scale_c = cI * cJ

                kappa = 0.0
                lam = 0.0
                for k in range(self.R_g):
                    ukp = self.spectral_modes[k][p]
                    ukq = self.spectral_modes[k][q]
                    coef = ukp * ukq * scale_c
                    kappa = kappa + s_params[k] * coef
                    lam = lam + t_params[k] * coef

                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1

                # XY alpha-alpha and beta-beta
                qml.IsingXY(phi=2.0 * kappa, wires=[pa, qa])
                qml.IsingXY(phi=2.0 * kappa, wires=[pb, qb])

                # ZZ correlated signs (see definition): ++ --
                qml.IsingZZ(phi=-0.5 * lam, wires=[pa, pb])
                qml.IsingZZ(phi=-0.5 * lam, wires=[qa, qb])
                qml.IsingZZ(phi=+0.5 * lam, wires=[pa, qb])
                qml.IsingZZ(phi=+0.5 * lam, wires=[pb, qa])

            # 2) U_ZZ: irrep-aware ZZ-Jastrow over all spin channels, tied parameters
            for (p, q) in pair_order:
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                blk = (I, J) if I <= J else (J, I)
                gam = zz_gammas[blk]
                feats = self.zz_features[(p, q)]
                phi_val = 0.0
                for b in range(self.B_zz):
                    phi_val = phi_val + gam[b] * feats[b]
                pa, pb = 2 * p, 2 * p + 1
                qa, qb = 2 * q, 2 * q + 1
                zphi = -0.5 * phi_val
                qml.IsingZZ(phi=zphi, wires=[pa, qa])
                qml.IsingZZ(phi=zphi, wires=[pb, qb])
                qml.IsingZZ(phi=zphi, wires=[pa, qb])
                qml.IsingZZ(phi=zphi, wires=[pb, qa])

            # 3) U_comm, normalized: e^{i a A_hat} e^{i b B_hat} e^{-i a A_hat}
            if self.comm_enabled:
                normA = self.comm_normA if self.comm_normA > 0 else 1.0
                normB = self.comm_normB if self.comm_normB > 0 else 1.0
                # e^{i a A_hat}
                for (p, q) in self.comm_matching:
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    zphi = -0.5 * (a_angle / normA)
                    qml.IsingZZ(phi=zphi, wires=[pa, qa])
                    qml.IsingZZ(phi=zphi, wires=[pa, qb])
                    qml.IsingZZ(phi=zphi, wires=[pb, qa])
                    qml.IsingZZ(phi=zphi, wires=[pb, qb])
                # e^{i b B_hat}
                for (p, q) in self.comm_matching:
                    wd = self.comm_wd[(p, q)]
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    qml.IsingXY(phi=2.0 * (b_angle / normB) * wd, wires=[pa, qa])
                    qml.IsingXY(phi=2.0 * (b_angle / normB) * wd, wires=[pb, qb])
                # e^{-i a A_hat}
                for (p, q) in self.comm_matching:
                    pa, pb = 2 * p, 2 * p + 1
                    qa, qb = 2 * q, 2 * q + 1
                    zphi = +0.5 * (a_angle / normA)
                    qml.IsingZZ(phi=zphi, wires=[pa, qa])
                    qml.IsingZZ(phi=zphi, wires=[pa, qb])
                    qml.IsingZZ(phi=zphi, wires=[pb, qa])
                    qml.IsingZZ(phi=zphi, wires=[pb, qb])

            # 4) U_XY_A with zero-mean two-scale bias per block
            for (p, q) in pair_order:
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                blk = (I, J) if I <= J else (J, I)
                theta = 0.0
                for k in range(self.R_xyA):
                    ukp = self.spectral_modes[k][p]
                    ukq = self.spectral_modes[k][q]
                    theta = theta + betaA[k] * ukp * ukq
                n_short, n_long = self.block_counts_short_long[blk]
                n_tot = max(1, n_short + n_long)
                dstar = self.block_d_median[blk]
                is_short = 1 if abs(p - q) < dstar else 0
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

    # ======================
    # Helper methods
    # ======================

    @staticmethod
    def _build_irrep_partition(n_spatial: int, n_irreps: int) -> list[int]:
        if n_irreps <= 1:
            return [0] * n_spatial
        sizes = [n_spatial // n_irreps] * n_irreps
        for i in range(n_spatial % n_irreps):
            sizes[i] += 1
        irrep: list[int] = []
        for I, sz in enumerate(sizes):
            irrep.extend([I] * sz)
        return irrep

    @staticmethod
    def _build_blocks(n_irreps: int) -> list[tuple[int, int]]:
        blks: list[tuple[int, int]] = []
        for I in range(n_irreps):
            for J in range(I, n_irreps):
                blks.append((I, J))
        return blks

    @staticmethod
    def _proxy_orbital_energies(n_spatial: int) -> list[float]:
        if n_spatial <= 1:
            return [0.0]
        center = 0.5 * (n_spatial - 1)
        scale = float(max(1, n_spatial))
        return [float((i - center) / scale) for i in range(n_spatial)]

    @staticmethod
    def _proxy_homo_lumo_gap(eps: list[float], n_elec: int) -> float:
        n_alpha_occ = max(0, n_elec // 2)
        if n_alpha_occ == 0 or n_alpha_occ >= len(eps):
            return 1.0
        h = n_alpha_occ - 1
        l = min(len(eps) - 1, h + 1)
        return float(abs(eps[l] - eps[h]))

    def _build_pairs_and_bins(self):
        block_pairs: dict[tuple[int, int], list[tuple[int, int]]] = {blk: [] for blk in self.blocks}
        all_pairs: list[tuple[int, int]] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                I, J = self.irrep_of_orb[p], self.irrep_of_orb[q]
                blk = (I, J) if I <= J else (J, I)
                block_pairs[blk].append((p, q))
                all_pairs.append((p, q))
        block_d_median: dict[tuple[int, int], int] = {}
        block_d_uq: dict[tuple[int, int], int] = {}
        block_counts: dict[tuple[int, int], tuple[int, int]] = {}
        for blk, pairs in block_pairs.items():
            dists = [abs(p - q) for (p, q) in pairs]
            if len(dists) == 0:
                block_d_median[blk] = 1
                block_d_uq[blk] = 2
                block_counts[blk] = (0, 0)
                continue
            ds = sorted(dists)
            mid = len(ds) // 2
            uq = int(0.75 * (len(ds) - 1))
            dstar = ds[mid]
            dhi = ds[uq]
            block_d_median[blk] = dstar
            block_d_uq[blk] = max(dhi, dstar + 1)
            n_short = sum(1 for (p, q) in pairs if abs(p - q) < dstar)
            n_long = sum(1 for (p, q) in pairs if abs(p - q) >= dstar)
            block_counts[blk] = (n_short, n_long)
        return block_pairs, block_d_median, block_d_uq, block_counts, all_pairs

    @staticmethod
    def _pair_kernel(n_spatial: int):
        import numpy as _np

        K = _np.zeros((n_spatial, n_spatial), dtype=float)
        for i in range(n_spatial):
            for j in range(n_spatial):
                K[i, j] = 1.0 / (1.0 + abs(i - j))
        return K

    @staticmethod
    def _eigendecompose_symmetric(K):
        import numpy as _np

        if K.size == 0:
            return [], _np.empty((0, 0), dtype=float)
        w, V = _np.linalg.eigh(K)
        idx = _np.argsort(w)[::-1]
        V_sorted = V[:, idx]
        return list(map(float, w[idx])), V_sorted

    @staticmethod
    def _choose_rank(
        evals: list[float],
        n_spatial: int,
        high_cov: float,
        low_cov: float,
        cap_high: int,
        cap_low: int,
        user_rank: int | None = None,
        spectrum_flat_threshold: float | None = None,
    ) -> int:
        if user_rank is not None and user_rank > 0:
            return int(user_rank)
        if not evals:
            return 1
        import numpy as _np

        ew = _np.asarray(evals, dtype=float)
        cov_target = low_cov
        cap = cap_low
        if n_spatial >= 10:
            cov_target = high_cov
            cap = cap_high
        if spectrum_flat_threshold is not None and ew[0] > 0 and n_spatial >= 10:
            if ew[min(len(ew) - 1, cap_low - 1)] / ew[0] > spectrum_flat_threshold:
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

    def _zz_feature_vector(self, p: int, q: int) -> list[float]:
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

    def _xyB_feature_vector(self, p: int, q: int) -> list[float]:
        import numpy as _np
        import math as _math

        nS = max(1, self.n_spatial - 1)
        r = abs(p - q) / nS
        de = abs(self.orb_energies[p] - self.orb_energies[q])
        M = max(1, self.M_xyB)
        # Use combined radial/energy Gaussian banks
        cd = _np.linspace(0.0, 1.0, num=min(M, 3))
        rem = max(0, M - len(cd))
        e_span = max(1e-6, max(self.orb_energies) - min(self.orb_energies))
        ce = _np.linspace(0.0, e_span, num=max(1, rem))
        feats: list[float] = []
        sigma_d = 0.3
        sigma_e = 0.3 * float(ce[1] - ce[0]) if len(ce) > 1 else 0.25
        for c in cd:
            c = float(c)
            feats.append(_math.exp(-0.5 * ((float(r) - c) / max(1e-6, float(sigma_d))) ** 2))
        for c in ce:
            c = float(c)
            feats.append(_math.exp(-0.5 * ((float(de) - c) / max(1e-6, float(sigma_e))) ** 2))
        return feats

    def _build_commutator_matching(self) -> list[tuple[int, int]]:
        # Weighted greedy perfect matching using surrogate weights
        import numpy as _np

        n = self.n_spatial
        # Proxies for |F| and |M_pair|
        F = _np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    F[i, j] = 0.0
                else:
                    F[i, j] = 1.0 / (1.0 + abs(i - j))
        Mpair = self._pair_kernel(n)
        # Normalize features to [0,1]
        def _norm(M):
            m = _np.abs(M)
            mx = m.max() if m.size > 0 else 1.0
            return m / (mx if mx > 0 else 1.0)

        Fn = _norm(F)
        Mn = _norm(Mpair)
        eta_w = 0.3
        S = Fn + eta_w * Mn

        used = _np.zeros(n, dtype=bool)
        pairs: list[tuple[int, int]] = []
        # Sort candidate edges by weight, respecting irrep pairing preference
        cand = []
        for i in range(n):
            for j in range(i + 1, n):
                I, J = self.irrep_of_orb[i], self.irrep_of_orb[j]
                # Slight bonus for within-block to encourage irrep-respecting
                bonus = 0.05 if I == J else 0.0
                cand.append((S[i, j] + bonus, i, j))
        cand.sort(reverse=True)
        for _, i, j in cand:
            if not used[i] and not used[j]:
                used[i] = used[j] = True
                pairs.append((i, j))
        # If odd, one orbital remains unpaired; ignore it
        return pairs
