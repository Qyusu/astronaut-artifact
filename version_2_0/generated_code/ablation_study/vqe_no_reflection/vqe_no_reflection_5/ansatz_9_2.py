from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math

qnp = qml.numpy


class T2IBAltFSN(BaseVQEAnsatz):
    """Pure Trial-2 Backbone + Irrep-Bias XY_A and Alternating FSN Orientation (T2-IB-AltFSN).

    Macro-layer structure per layer (applied right-to-left):
        U = U_XY_B · U_XY_A · U_ZZ · U_pair

    FSN-like ordering alternates between layers for XY_A/XY_B to enhance non-commutation.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        use_three_layers (Optional[bool], optional): if None, auto-depth gate (L=2 or 3). If set, overrides.
            Defaults to None.
        rank_geminal (Optional[int], optional): low-rank geminal factorization R_g. If None, auto-select.
            Defaults to None.
        rank_xy (Optional[int], optional): spectral rank R for XY_A. If None, auto-select. Defaults to None.
        B_features (Optional[int], optional): number of ZZ-Jastrow features B. If None, auto-select. Defaults to None.
        M_features (Optional[int], optional): number of XY_B features M. If None, auto-select. Defaults to None.
        prepare_hf (bool, optional): prepare HF reference state. Defaults to True.
        alt_fsn (bool, optional): alternate FSN sweep direction across layers for XY_A/B. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_three_layers: Optional[bool] = None,
        rank_geminal: Optional[int] = None,
        rank_xy: Optional[int] = None,
        B_features: Optional[int] = None,
        M_features: Optional[int] = None,
        prepare_hf: bool = True,
        alt_fsn: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(
            self.hamiltonian.get_active_spin_orbitals() or self.hamiltonian.get_spin_orbitals()
        )
        if n_spin_orb:
            self.n_qubits = n_spin_orb
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Depth gating (auto if not explicitly provided)
        if use_three_layers is None:
            delta_hl_surrogate = 1.0 / float(max(1, self.n_spatial))
            strong_corr = delta_hl_surrogate <= 0.25
            Rg95 = self._auto_rank(threshold=0.95, cap=6, floor_val=2, n=self.n_spatial)
            self.L: int = 3 if (strong_corr or (Rg95 > 2)) else 2
        else:
            self.L = 3 if use_three_layers else 2

        # Feature/Rank selections (accuracy-biased defaults)
        Rg_auto = self._auto_rank(
            threshold=0.99 if self.n_spatial >= 10 else 0.95,
            cap=6 if self.n_spatial >= 10 else 4,
            floor_val=2,
            n=self.n_spatial,
        )
        Rxy_auto = self._auto_rank(
            threshold=0.99 if self.n_spatial >= 10 else 0.95,
            cap=6 if self.n_spatial >= 10 else 4,
            floor_val=2,
            n=self.n_spatial,
        )
        self.Rg: int = int(rank_geminal) if rank_geminal is not None else Rg_auto
        self.Rxy: int = int(rank_xy) if rank_xy is not None else Rxy_auto
        # Cap ranks by n_spatial to keep modes valid
        self.Rg = int(min(self.Rg, self.n_spatial))
        self.Rxy = int(min(self.Rxy, self.n_spatial))

        B_auto = int(min(6, math.ceil(math.sqrt(self.n_spatial)) + 1))
        if self.n_spatial >= 8:
            B_auto = max(4, B_auto)
        self.B: int = int(B_features) if B_features is not None else max(1, B_auto)
        M_auto = int(min(6, math.ceil(math.log2(max(2, self.n_spatial)))))
        self.M: int = int(M_features) if M_features is not None else max(1, M_auto)

        # Options
        self.prepare_hf: bool = bool(prepare_hf)
        self.alt_fsn: bool = bool(alt_fsn)

        # Indexing helpers
        self.alpha_indices: List[int] = [2 * p for p in range(self.n_spatial) if (2 * p) < self.n_qubits]
        self.beta_indices: List[int] = [2 * p + 1 for p in range(self.n_spatial) if (2 * p + 1) < self.n_qubits]

        # Spatial and wire pairs
        self.spatial_pairs: List[Tuple[int, int]] = self._build_spatial_pairs(self.n_spatial)
        self.wire_pairs: List[Tuple[int, int]] = self._build_wire_pairs(self.n_qubits)

        # FSN-like pair orders for XY passes
        self.xy_pairs_forward: List[Tuple[int, int]] = self._fsn_pairs(self.n_spatial, reverse=False)
        self.xy_pairs_reverse: List[Tuple[int, int]] = self._fsn_pairs(self.n_spatial, reverse=True)

        # Surrogate spectral modes (DCT-II)
        maxR = max(self.Rg, self.Rxy)
        self.U_modes: qnp.ndarray = self._dct_basis(self.n_spatial, maxR)
        self.pair_mode_products: qnp.ndarray = self._pair_mode_products(self.U_modes, self.spatial_pairs)
        self.xyA_pair_modes: qnp.ndarray = self.pair_mode_products[:, : self.Rxy]

        # Feature banks
        self.xyB_features: qnp.ndarray = self._build_xyB_features(self.spatial_pairs, self.M)
        self.zz_features: qnp.ndarray = self._build_zz_features(self.wire_pairs, self.B)

        # Parameter accounting per layer
        self.params_geminal = 2 * self.Rg  # {s_k, t_k}
        self.params_zz = self.B  # {gamma_b}
        self.params_xyA = self.Rxy + 1  # {beta_k^A} + single irrep-bias {zeta}
        self.params_xyB = self.M  # {beta_m^B}
        self.params_per_layer = (
            self.params_geminal + self.params_zz + self.params_xyA + self.params_xyB
        )
        self.n_params = self.L * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-IB-AltFSN ansatz.

        Args:
            params (qml.numpy.ndarray): Trainable parameters, shape (n_params,).
                Per layer l in [0..L-1]:
                    [s_1..s_Rg, t_1..t_Rg, gamma_1..gamma_B, betaA_1..betaA_Rxy, zeta, betaB_1..betaB_M]
        """
        # HF reference preparation (spin-balanced)
        if self.prepare_hf:
            nelec_total = int(self.hamiltonian.get_active_electrons() or self.hamiltonian.get_electrons())
            n_alpha = min(self.n_spatial, (nelec_total + 1) // 2)
            n_beta = min(self.n_spatial, nelec_total // 2)
            occ = qnp.zeros(self.n_qubits, dtype=int)
            for a in range(n_alpha):
                ia = 2 * a
                if ia < self.n_qubits:
                    occ[ia] = 1
            for b in range(n_beta):
                ib = 2 * b + 1
                if ib < self.n_qubits:
                    occ[ib] = 1
            qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

        # Apply layers: U_XY_B · U_XY_A · U_ZZ · U_pair
        for l in range(self.L):
            base = l * self.params_per_layer
            s = params[base : base + self.Rg]
            t = params[base + self.Rg : base + 2 * self.Rg]
            idx = base + 2 * self.Rg
            gamma = params[idx : idx + self.B]
            idx += self.B
            betaA = params[idx : idx + self.Rxy]
            idx += self.Rxy
            zeta = params[idx]
            idx += 1
            betaB = params[idx : idx + self.M]

            # 1) U_pair: geminal XY (same-spin) + structured ZZ terms per spatial pair
            for pair_idx, (p, q) in enumerate(self.spatial_pairs):
                uv_vec = self.pair_mode_products[pair_idx, : self.Rg]
                kappa_pq = qnp.dot(uv_vec, s)
                lambda_pq = qnp.dot(uv_vec, t)

                ap, aq = 2 * p, 2 * q
                bp, bq = 2 * p + 1, 2 * q + 1
                if aq < self.n_qubits:
                    qml.IsingXY(phi=2.0 * kappa_pq, wires=(ap, aq))
                if bq < self.n_qubits:
                    qml.IsingXY(phi=2.0 * kappa_pq, wires=(bp, bq))

                phi_pos = -0.5 * lambda_pq
                phi_neg = +0.5 * lambda_pq
                if (ap + 1) < self.n_qubits:
                    qml.IsingZZ(phi=phi_pos, wires=(ap, ap + 1))
                if (aq + 1) < self.n_qubits:
                    qml.IsingZZ(phi=phi_pos, wires=(aq, aq + 1))
                if (ap < self.n_qubits) and (bq < self.n_qubits):
                    qml.IsingZZ(phi=phi_neg, wires=(ap, bq))
                if (bp < self.n_qubits) and (aq < self.n_qubits):
                    qml.IsingZZ(phi=phi_neg, wires=(bp, aq))

            # 2) U_ZZ: Jastrow over all wire pairs with features
            for wp_idx, (i, j) in enumerate(self.wire_pairs):
                phi_uv = qnp.dot(self.zz_features[wp_idx, :], gamma)
                qml.IsingZZ(phi=-0.5 * phi_uv, wires=(i, j))

            # FSN orientation for XY passes
            forward = (l % 2 == 0) or (not self.alt_fsn)
            xy_order = self.xy_pairs_forward if forward else self.xy_pairs_reverse

            # 3) U_XY_A: spectral XY with global irrep-bias zeta
            for (p, q) in xy_order:
                # locate pair index in spatial_pairs for mode lookup
                # Since we constructed xy_order to contain all (p,q), we can compute index via a map
                pair_idx = p * self.n_spatial - (p * (p + 1)) // 2 + (q - p - 1)
                thetaA = qnp.dot(self.xyA_pair_modes[pair_idx, :], betaA) + zeta
                ap, aq = 2 * p, 2 * q
                bp, bq = 2 * p + 1, 2 * q + 1
                if aq < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaA, wires=(ap, aq))
                if bq < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaA, wires=(bp, bq))

            # 4) U_XY_B: feature-binned XY with alternating FSN order
            for (p, q) in xy_order:
                pair_idx = p * self.n_spatial - (p * (p + 1)) // 2 + (q - p - 1)
                thetaB = qnp.dot(self.xyB_features[pair_idx, :], betaB)
                ap, aq = 2 * p, 2 * q
                bp, bq = 2 * p + 1, 2 * q + 1
                if aq < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaB, wires=(ap, aq))
                if bq < self.n_qubits:
                    qml.IsingXY(phi=2.0 * thetaB, wires=(bp, bq))

    # -------------------- helpers --------------------
    def _auto_rank(self, threshold: float, cap: int, floor_val: int, n: int) -> int:
        # Synthetic decaying spectrum sigma_k ~ 1 / (k+1)^alpha to emulate coverage
        Rmax = min(cap, max(1, n))
        alpha = 1.5 if n >= 10 else 1.2
        sigmas = qnp.array([1.0 / ((k + 1) ** alpha) for k in range(Rmax)])
        total = qnp.sum(sigmas)
        cum = 0.0
        R = Rmax
        for k in range(Rmax):
            cum = cum + sigmas[k]
            if float(cum / total) >= threshold:
                R = k + 1
                break
        return int(max(floor_val, min(R, Rmax)))

    def _build_spatial_pairs(self, n_spatial: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for p in range(n_spatial):
            for q in range(p + 1, n_spatial):
                pairs.append((p, q))
        return pairs

    def _build_wire_pairs(self, n_qubits: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(n_qubits):
            for j in range(i + 1, n_qubits):
                pairs.append((i, j))
        return pairs

    def _fsn_pairs(self, n_spatial: int, reverse: bool = False) -> List[Tuple[int, int]]:
        # FSN-like ordering by increasing (or decreasing) spatial separation
        order: List[Tuple[int, int]] = []
        if n_spatial <= 1:
            return order
        d_iter = range(1, n_spatial) if not reverse else range(n_spatial - 1, 0, -1)
        for d in d_iter:
            for p in range(0, n_spatial - d):
                q = p + d
                order.append((p, q))
        return order

    def _dct_basis(self, n: int, R: int) -> qnp.ndarray:
        # Orthonormal DCT-II-like basis over spatial orbitals
        R = min(R, max(1, n))
        U = qnp.zeros((R, n), dtype=qnp.float64)
        for k in range(R):
            norm = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            for p in range(n):
                U[k, p] = norm * math.cos(math.pi * (p + 0.5) * k / n)
        return U

    def _pair_mode_products(self, U_modes: qnp.ndarray, spatial_pairs: List[Tuple[int, int]]) -> qnp.ndarray:
        R = U_modes.shape[0]
        P = len(spatial_pairs)
        out = qnp.zeros((P, R), dtype=qnp.float64)
        for idx, (p, q) in enumerate(spatial_pairs):
            out[idx, :] = U_modes[:, p] * U_modes[:, q]
        return out

    def _build_xyB_features(self, spatial_pairs: List[Tuple[int, int]], M: int) -> qnp.ndarray:
        P = len(spatial_pairs)
        feats = qnp.zeros((P, M), dtype=qnp.float64)
        if M == 0:
            return feats
        centers = qnp.linspace(0.0, 1.0, num=max(2, M))
        sigma = 0.18 if M > 3 else 0.25
        for idx, (p, q) in enumerate(spatial_pairs):
            d = abs(p - q)
            dn = float(d) / float(max(1, self.n_spatial - 1))
            feats[idx, 0] = 1.0
            for m in range(1, M):
                c = centers[m]
                feats[idx, m] = math.exp(-0.5 * ((dn - c) / sigma) ** 2)
        return feats

    def _build_zz_features(self, wire_pairs: List[Tuple[int, int]], B: int) -> qnp.ndarray:
        W = len(wire_pairs)
        feats = qnp.zeros((W, B), dtype=qnp.float64)
        if B == 0:
            return feats
        centers = qnp.linspace(0.0, 1.0, num=max(3, B))
        sigma = 0.22
        for idx, (i, j) in enumerate(wire_pairs):
            pi, pj = i // 2, j // 2
            d = abs(pi - pj)
            dn = float(d) / float(max(1, self.n_spatial - 1))
            feats[idx, 0] = 1.0
            if B >= 2:
                feats[idx, 1] = dn
            if B >= 3:
                feats[idx, 2] = 1.0 / float(d + 1.0)
            for b in range(3, B):
                c = centers[b]
                feats[idx, b] = math.exp(-0.5 * ((dn - c) / sigma) ** 2)
        return feats
