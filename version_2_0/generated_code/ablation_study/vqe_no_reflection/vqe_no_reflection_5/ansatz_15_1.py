from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class T2FixDWCommSVDZMBIRSafe(BaseVQEAnsatz):
    """Trial-2 Backbone + Fixed Matching Commutator, SVD-Safe Orthonormalized XY_A Bias, and Irrep-Safe Masking (T2-FixDWComm-SVD-ZMB-IRSafe).

    Depth L macro-layer (applied right-to-left w.r.t |HF>) per the idea:
        U^(ℓ) = U_XY_B^(ℓ) · U_XY_A^(ℓ) · U_comm,fix^(ℓ) · U_ZZ^(ℓ) · U_pair^(ℓ).

    Notes:
    - Uses only molecule metadata exposed via allowed MolecularHamiltonian methods.
    - Geometry-/Fock-dependent features are replaced by symmetry-safe, distance-like surrogates
      derived from orbital indices; preserves N, Sz strictly by acting within spin sectors.
    - Parameter vector 'params' is supplied externally by the optimizer. This class only defines
      how many parameters are required and how they are consumed in the circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        enable_commutator: Optional[bool] = None,
        eta_w: float = 0.3,
        lambda_d: float = 1.0,
        svd_thresh: float = 1e-8,
        min_rank_pair: int = 2,
        max_rank_pair: int = 6,
        min_rank_xya: int = 2,
        max_rank_xya: int = 6,
        zz_B_min: int = 4,
        seed: Optional[int] = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Core counts (active spin orbitals and electrons)
        try:
            n_spin = int(self.hamiltonian.get_active_spin_orbitals())
            if n_spin <= 0:
                n_spin = int(self.hamiltonian.get_spin_orbitals())
        except Exception:
            n_spin = int(self.hamiltonian.get_spin_orbitals())
        if n_spin <= 0:
            n_spin = self.n_qubits
        self.n_spin = n_spin
        self.n_spatial = max(0, self.n_spin // 2)

        try:
            self.n_elec = int(self.hamiltonian.get_active_electrons())
            if self.n_elec <= 0:
                self.n_elec = int(self.hamiltonian.get_electrons())
        except Exception:
            self.n_elec = int(self.hamiltonian.get_electrons())

        # Hyperparameters and constants
        self.eta_w = float(eta_w)
        self.lambda_d = float(lambda_d)
        self.svd_thresh = float(svd_thresh)
        self.min_rank_pair = int(min_rank_pair)
        self.max_rank_pair = int(max_rank_pair)
        self.min_rank_xya = int(min_rank_xya)
        self.max_rank_xya = int(max_rank_xya)
        self.zz_B_min = int(zz_B_min)
        self.rng = _np.random.default_rng(seed if seed is not None else 123)

        # Precompute spatial pairs and distance-like features (index distance)
        self.spatial_pairs: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs = len(self.spatial_pairs)
        if self.n_spatial > 1:
            dists = _np.array([abs(p - q) for (p, q) in self.spatial_pairs], dtype=float)
            self.dist_median = float(_np.median(dists))
        else:
            self.dist_median = 1.0

        # Low-rank pair basis u_k (DCT-II orthonormal basis over spatial orbitals)
        # Select effective rank R_g per idea w/ surrogate spectrum ~ 1/k^2 and caps
        self.R_g = self._choose_rank_pair(self.n_spatial)
        self.u_basis = self._dct_orthonormal(self.n_spatial, max(self.R_g, 1)) if self.R_g > 0 else _np.zeros((0, self.n_spatial))

        # Jastrow ZZ feature count B (irrep-aware -> single C1 block fallback)
        self.B = int(min(6, int(_np.ceil(_np.sqrt(max(self.n_spatial, 1)))) + 1))
        if self.n_spatial >= 8:
            self.B = max(self.B, self.zz_B_min)
        self.B = max(1, self.B)

        # Feature-binned XY_B count M
        self.M = int(min(6, int(_np.ceil(_np.log2(max(self.n_spatial, 2))))))
        self.M = max(1, self.M)

        # XY_A columns via SVD-safe orthonormalization of candidate pair functions
        self.R_xya, self.Q_cols = self._build_xyA_columns()

        # Fixed matching for commutator (single build at init)
        self.P_comm, self.wd_comm = self._build_commutator_matching()

        # Enable commutator per rule: gate on if R_g > 2 (Δ_HL unavailable here)
        if enable_commutator is None:
            self.enable_commutator = bool(self.R_g > 2)
        else:
            self.enable_commutator = bool(enable_commutator)

        # Depth L rule: 2 else raise to 3 if comm active condition (R_g > 2)
        if L is None:
            self.L = 3 if self.R_g > 2 else 2
        else:
            self.L = int(L)
            if self.L < 1:
                self.L = 1

        # Parameter indexing per layer
        # Layer layout: [ pair_s (R_g), pair_t (R_g), zz (B), comm (2 if on), xya (R_xya), xyb (M) ]
        self.layer_slices: List[Dict[str, Tuple[int, int]]] = []
        cursor = 0
        for _ in range(self.L):
            layer: Dict[str, Tuple[int, int]] = {}
            # pair s
            layer["pair_s"] = (cursor, self.R_g)
            cursor += self.R_g
            # pair t
            layer["pair_t"] = (cursor, self.R_g)
            cursor += self.R_g
            # zz
            layer["zz"] = (cursor, self.B)
            cursor += self.B
            # comm
            if self.enable_commutator and self.n_pairs > 0:
                layer["comm"] = (cursor, 2)
                cursor += 2
            else:
                layer["comm"] = (cursor, 0)
            # xya
            layer["xya"] = (cursor, self.R_xya)
            cursor += self.R_xya
            # xyb
            layer["xyb"] = (cursor, self.M)
            cursor += self.M
            self.layer_slices.append(layer)

        self.n_params = cursor

    # ------------------------------- circuit ------------------------------- #
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the T2-FixDWComm-SVD-ZMB-IRSafe ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
        """
        # 0) Prepare HF reference (fill lowest spin orbitals; preserves N)
        self._prepare_hf_state()

        if self.n_spatial < 1 or self.n_pairs == 0:
            return

        # Precompute per-layer sweep orientations
        # Alternate orientation for XY_A and XY_B to enhance non-commutation
        pairs_asc = list(self.spatial_pairs)
        pairs_desc = list(reversed(self.spatial_pairs))

        for ell in range(self.L):
            slices = self.layer_slices[ell]
            s_start, s_len = slices["pair_s"]
            t_start, t_len = slices["pair_t"]
            zz_start, zz_len = slices["zz"]
            comm_start, comm_len = slices["comm"]
            xya_start, xya_len = slices["xya"]
            xyb_start, xyb_len = slices["xyb"]

            # Layer parameters
            s_vec = params[s_start : s_start + s_len] if s_len > 0 else qml.numpy.array([])
            t_vec = params[t_start : t_start + t_len] if t_len > 0 else qml.numpy.array([])
            zz_vec = params[zz_start : zz_start + zz_len] if zz_len > 0 else qml.numpy.array([])
            if comm_len == 2:
                a_angle = params[comm_start + 0]
                b_angle = params[comm_start + 1]
            else:
                a_angle = 0.0
                b_angle = 0.0
            xya_vec = params[xya_start : xya_start + xya_len] if xya_len > 0 else qml.numpy.array([])
            xyb_vec = params[xyb_start : xyb_start + xyb_len] if xyb_len > 0 else qml.numpy.array([])

            # Choose orientations
            pairs_xya = pairs_asc if (ell % 2 == 0) else pairs_desc
            pairs_xyb = pairs_desc if (ell % 2 == 0) else pairs_asc

            # 1) U_pair: pair-first AGP with independent low-rank kappa, lambda
            if self.R_g > 0:
                # Build kappa/lambda per pair from low-rank factors u_k
                for (p, q) in pairs_asc:
                    if s_len > 0:
                        up = self.u_basis[:, p]
                        uq = self.u_basis[:, q]
                        kappa_pq = qml.numpy.dot(s_vec, up * uq)
                    else:
                        kappa_pq = 0.0
                    if t_len > 0:
                        up = self.u_basis[:, p]
                        uq = self.u_basis[:, q]
                        lambda_pq = qml.numpy.dot(t_vec, up * uq)
                    else:
                        lambda_pq = 0.0

                    # XY same-spin terms
                    for s in (0, 1):
                        i = 2 * p + s
                        j = 2 * q + s
                        if abs(kappa_pq) != 0.0:
                            self._apply_xy_term(i=i, j=j, theta=kappa_pq)

                    # ZZ four-term combination (spin-locked within spatial pair)
                    if abs(lambda_pq) != 0.0:
                        pa = 2 * p + 0
                        pb = 2 * p + 1
                        qa = 2 * q + 0
                        qb = 2 * q + 1
                        # (Z_pa Z_pb + Z_qa Z_qb − Z_pa Z_qb − Z_pb Z_qa)/4
                        self._apply_zz_term(i=pa, j=pb, phi=lambda_pq / 4.0)
                        self._apply_zz_term(i=qa, j=qb, phi=lambda_pq / 4.0)
                        self._apply_zz_term(i=pa, j=qb, phi=-lambda_pq / 4.0)
                        self._apply_zz_term(i=pb, j=qa, phi=-lambda_pq / 4.0)

            # 2) U_ZZ: irrep-aware Jastrow (same-spin tied)
            if zz_len > 0:
                for (p, q) in pairs_asc:
                    dist = abs(p - q)
                    phi_pq = 0.0
                    # feature map Φ_b(dist)
                    for b in range(self.B):
                        alpha_b = (b + 1) / max(self.dist_median, 1.0)
                        Phi_b = _np.exp(-alpha_b * dist)
                        phi_pq = phi_pq + zz_vec[b] * Phi_b
                    # apply same-spin ZZ with coefficient i*phi/4
                    for s in (0, 1):
                        i = 2 * p + s
                        j = 2 * q + s
                        if abs(phi_pq) != 0.0:
                            self._apply_zz_term(i=i, j=j, phi=phi_pq / 4.0)

            # 3) U_comm,fix: distance-weighted commutator (if enabled): exp(i a A) exp(i b B_w) exp(-i a A)
            if self.enable_commutator and self.P_comm:
                # exp(i a A)
                if a_angle != 0.0:
                    for (p, q) in self.P_comm:
                        pa = 2 * p + 0
                        pb = 2 * p + 1
                        qa = 2 * q + 0
                        qb = 2 * q + 1
                        self._apply_zz_term(i=pa, j=qa, phi=a_angle / 4.0)
                        self._apply_zz_term(i=pa, j=qb, phi=a_angle / 4.0)
                        self._apply_zz_term(i=pb, j=qa, phi=a_angle / 4.0)
                        self._apply_zz_term(i=pb, j=qb, phi=a_angle / 4.0)
                # exp(i b B_w)
                if b_angle != 0.0:
                    for idx, (p, q) in enumerate(self.P_comm):
                        w = self.wd_comm[idx]
                        for s in (0, 1):
                            i = 2 * p + s
                            j = 2 * q + s
                            self._apply_xy_term(i=i, j=j, theta=b_angle * w)
                # exp(-i a A)
                if a_angle != 0.0:
                    for (p, q) in self.P_comm:
                        pa = 2 * p + 0
                        pb = 2 * p + 1
                        qa = 2 * q + 0
                        qb = 2 * q + 1
                        self._apply_zz_term(i=pa, j=qa, phi=-a_angle / 4.0)
                        self._apply_zz_term(i=pa, j=qb, phi=-a_angle / 4.0)
                        self._apply_zz_term(i=pb, j=qa, phi=-a_angle / 4.0)
                        self._apply_zz_term(i=pb, j=qb, phi=-a_angle / 4.0)

            # 4) U_XY_A with orthonormalized columns Q in pair-space
            if xya_len > 0 and self.R_xya > 0:
                for (p, q) in pairs_xya:
                    idx = self._pair_index(p, q)
                    theta_A = 0.0
                    for r in range(self.R_xya):
                        theta_A = theta_A + xya_vec[r] * self.Q_cols[r][idx]
                    if theta_A != 0.0:
                        for s in (0, 1):
                            i = 2 * p + s
                            j = 2 * q + s
                            self._apply_xy_term(i=i, j=j, theta=theta_A)

            # 5) U_XY_B feature-binned
            if xyb_len > 0:
                for (p, q) in pairs_xyb:
                    dist = abs(p - q)
                    theta_B = 0.0
                    for m in range(self.M):
                        alpha_m = (m + 1) / max(self.dist_median, 1.0)
                        Psi_m = _np.exp(-alpha_m * dist)
                        theta_B = theta_B + xyb_vec[m] * Psi_m
                    if theta_B != 0.0:
                        for s in (0, 1):
                            i = 2 * p + s
                            j = 2 * q + s
                            self._apply_xy_term(i=i, j=j, theta=theta_B)

    # ------------------------------ helpers ------------------------------- #
    def _prepare_hf_state(self) -> None:
        # Fill first n_elec spin-orbitals
        occ = _np.zeros(self.n_qubits, dtype=int)
        n_fill = int(min(max(self.n_elec, 0), self.n_qubits))
        occ[:n_fill] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _pair_index(self, p: int, q: int) -> int:
        # Map pair (p,q) with p<q to flat index in 0..n_pairs-1
        # Since spatial_pairs is in lexicographic order, use dict for O(1)
        if not hasattr(self, "_pair_map"):
            self._pair_map = {pq: i for i, pq in enumerate(self.spatial_pairs)}
        return self._pair_map[(p, q)]

    def _apply_xy_term(self, i: int, j: int, theta: float) -> None:
        # Apply exp(i * theta * (XX+YY)/2) on wires (i,j)
        if theta == 0.0:
            return
        op = qml.sum(
            qml.prod(qml.X(wires=i), qml.X(wires=j)),
            qml.prod(qml.Y(wires=i), qml.Y(wires=j)),
        )
        qml.exp(op=op, coeff=1j * (theta / 2.0))

    def _apply_zz_term(self, i: int, j: int, phi: float) -> None:
        # Apply exp(i * phi * Z_i Z_j) equivalently exp(i*(phi)* (Z_i Z_j))
        if phi == 0.0:
            return
        op = qml.prod(qml.Z(wires=i), qml.Z(wires=j))
        qml.exp(op=op, coeff=1j * phi)

    def _dct_orthonormal(self, n: int, kmax: int) -> _np.ndarray:
        if n <= 0 or kmax <= 0:
            return _np.zeros((0, n))
        U = _np.zeros((kmax, n), dtype=float)
        for k in range(kmax):
            if k == 0:
                norm = _np.sqrt(1.0 / n)
            else:
                norm = _np.sqrt(2.0 / n)
            for p in range(n):
                U[k, p] = norm * _np.cos(_np.pi * (p + 0.5) * k / n)
        return U

    def _choose_rank_pair(self, n_spatial: int) -> int:
        if n_spatial < 2:
            return 0
        cap = self.max_rank_pair if n_spatial >= 10 else min(self.max_rank_pair, 4)
        # surrogate spectrum ~ 1/k^2
        Ks = _np.arange(1, cap + 8, dtype=float)
        eig = 1.0 / (Ks ** 2)
        total = _np.sum(eig)
        thresh = 0.99 if n_spatial >= 10 else 0.95
        R = 1
        csum = eig[0]
        while R < len(eig) and csum / total < thresh and R < cap and R < n_spatial:
            R += 1
            csum += eig[R - 1]
        R = max(self.min_rank_pair, R)
        R = min(R, cap, n_spatial)
        return int(R)

    def _build_xyA_columns(self) -> Tuple[int, List[_np.ndarray]]:
        # Build candidate columns: top-R singular vectors of a symmetric weight matrix W (index-distance proxy),
        # converted to pair functions u_k(p)u_k(q), plus B_diff zero-mean bias.
        if self.n_spatial < 2 or self.n_pairs == 0:
            return 0, []

        # Symmetric weight matrix (proxy for |F|): W[p,q] = 1/(1+|p-q|)
        W = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    W[p, q] = 0.0
                else:
                    W[p, q] = 1.0 / (1.0 + abs(p - q))

        # SVD
        s, U = None, None
        try:
            U_svd, S_svd, Vt_svd = _np.linalg.svd(W, full_matrices=False)
            s = S_svd
            U = U_svd
        except Exception:
            # Fallback to DCT basis
            U = self._dct_orthonormal(self.n_spatial, min(self.max_rank_xya, self.n_spatial)).T
            s = _np.arange(1, U.shape[1] + 1, dtype=float)[::-1]

        s = _np.asarray(s)
        s1 = float(s[0]) if s.size > 0 else 1.0
        # choose R per rules
        cap = self.max_rank_xya if self.n_spatial >= 10 else min(self.max_rank_xya, 4)
        thresh = 0.99 if (self.n_spatial >= 10 and (s[min(len(s) - 1, cap - 1)] / s1 > 0.6)) else 0.95
        total = float(_np.sum(s)) if s.size > 0 else 1.0
        R = 0
        csum = 0.0
        while R < min(cap, len(s), self.n_spatial):
            csum += s[R]
            R += 1
            if csum / total >= thresh and R >= self.min_rank_xya:
                break
        R = max(self.min_rank_xya, min(R, cap, self.n_spatial))

        # Build candidate pair columns from top-R left singular vectors
        cand_cols: List[_np.ndarray] = []
        for k in range(R):
            u = U[:, k]
            col = _np.zeros(self.n_pairs, dtype=float)
            for idx, (p, q) in enumerate(self.spatial_pairs):
                col[idx] = u[p] * u[q]
            # normalize
            nrm = _np.linalg.norm(col)
            if nrm > 0:
                col = col / nrm
            cand_cols.append(col)

        # B_diff zero-mean short/long bias
        n_short = sum(1 for (p, q) in self.spatial_pairs if abs(p - q) < self.dist_median)
        n_long = self.n_pairs - n_short
        if self.n_pairs > 0:
            col_bias = _np.zeros(self.n_pairs, dtype=float)
            for idx, (p, q) in enumerate(self.spatial_pairs):
                if abs(p - q) < self.dist_median:
                    col_bias[idx] = (n_long / max(1, self.n_pairs))
                else:
                    col_bias[idx] = -(n_short / max(1, self.n_pairs))
            # center to zero mean explicitly
            col_bias = col_bias - _np.mean(col_bias)
            nrm = _np.linalg.norm(col_bias)
            if nrm > 0:
                col_bias = col_bias / nrm
            cand_cols.append(col_bias)

        # Orthonormalize via SVD on C = [cand_cols]
        if len(cand_cols) == 0:
            return 0, []
        C = _np.stack(cand_cols, axis=1)  # shape (n_pairs, n_cols)
        try:
            Uc, Sc, Vhc = _np.linalg.svd(C, full_matrices=False)
            if Sc.size == 0:
                raise ValueError
            smax = float(_np.max(Sc))
            keep = [i for i, sig in enumerate(Sc) if (smax > 0 and sig / smax >= self.svd_thresh)]
            if len(keep) < 1:
                raise ValueError
            Q_cols = [Uc[:, i].copy() for i in keep]
        except Exception:
            # Fallback: use raw normalized columns
            Q_cols = [C[:, i].copy() for i in range(C.shape[1])]

        R_eff = min(len(Q_cols), self.max_rank_xya)
        Q_cols = Q_cols[:R_eff]
        return R_eff, Q_cols

    def _build_commutator_matching(self) -> Tuple[List[Tuple[int, int]], List[float]]:
        # Build a single maximum-weight matching over spatial orbitals with surrogate weights
        # S_pq ~ 1/(1+|p-q|). Greedy maximal matching.
        if self.n_spatial < 2 or self.n_pairs == 0:
            return [], []
        weights = []
        for (p, q) in self.spatial_pairs:
            dist = abs(p - q)
            w = 1.0 / (1.0 + dist)
            # combine with eta_w surrogate (identical proxy here)
            S = w + self.eta_w * w
            weights.append((S, p, q))
        weights.sort(key=lambda x: x[0], reverse=True)
        used = set()
        matching: List[Tuple[int, int]] = []
        for _, p, q in weights:
            if p not in used and q not in used:
                matching.append((p, q))
                used.add(p)
                used.add(q)
        # distance weights for B_w
        wd_list: List[float] = []
        for (p, q) in matching:
            dist = abs(p - q)
            d_star = self.dist_median
            wd = _np.exp(self.lambda_d * (dist - d_star))
            wd_list.append(float(wd))
        return matching, wd_list

