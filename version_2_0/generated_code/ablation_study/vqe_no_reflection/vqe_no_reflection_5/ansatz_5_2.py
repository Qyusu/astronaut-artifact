from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as _np


class AGP_POLAR_RBF_ANNEAL(BaseVQEAnsatz):
    """Pair‑First AGP with Polar‑RBF Locality and Annealed, Energy‑Window Hybrid (AGP‑POLAR‑RBF‑ANNEAL).

    Macro-layer order per layer: Pair -> ZZ -> Hybrid(annealed) -> XY_A -> XY_B. RHF reference prepared first.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods used)
        L (int | None): macro-layers. If None, set to 3 if s_ann>0.5 and N_spatial>=6, else 2.
        R_g (int | None): geminal rank (2..4). If None, auto from size.
        B_g (int | None): number of geminal locality RBFs (2 or 3). If None, auto from size.
        R_xy (int | None): XY_A spectral rank (2..4). If None, auto from size.
        B_j (int | None): ZZ-Jastrow radial basis count (1..5). If None, min(5, ceil(sqrt(N_spatial))).
        M_xyb (int | None): XY_B feature count (1..6). If None, min(6, ceil(log2(N_spatial))).
        hl_gap (float | None): optional HOMO-LUMO gap in Eh for annealing. If None, gap term disabled.
        alpha_delta (float): weight of gap term in s_ann (default 0.5).
        alpha_rank (float): weight of rank term in s_ann (default 0.5).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        R_g: int | None = None,
        B_g: int | None = None,
        R_xy: int | None = None,
        B_j: int | None = None,
        M_xyb: int | None = None,
        hl_gap: float | None = None,
        alpha_delta: float = 0.5,
        alpha_rank: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs = int(self.hamiltonian.get_spin_orbitals())
        self.n_spatial = max(1, int(self.n_spin_orbs // 2))
        self.n_electrons = int(self.hamiltonian.get_electrons())

        n = self.n_spatial
        # Auto hyperparameters
        if R_g is None:
            self.R_g = 2 if n <= 4 else (3 if n <= 12 else 4)
        else:
            self.R_g = int(max(2, min(4, R_g)))
        if B_g is None:
            self.B_g = 2 if n <= 3 else 3
        else:
            self.B_g = int(max(2 if n >= 3 else 1, min(3, B_g)))
        if R_xy is None:
            self.R_xy = 2 if n <= 4 else (3 if n <= 12 else 4)
        else:
            self.R_xy = int(max(2, min(4, R_xy)))
        if B_j is None:
            self.B_j = max(1, min(5, int(math.ceil(math.sqrt(n)))))
        else:
            self.B_j = int(max(1, min(5, B_j)))
        if M_xyb is None:
            self.M_xyb = max(1, min(6, int(math.ceil(math.log2(max(2, n))))))
        else:
            self.M_xyb = int(max(1, min(6, M_xyb)))

        # Annealing factor s_ann 
        self.hl_gap = hl_gap
        self.alpha_delta = float(alpha_delta)
        self.alpha_rank = float(alpha_rank)
        # If no gap data, disable its contribution
        gap_term = 0.0
        if self.hl_gap is not None:
            gap_term = (0.25 - float(self.hl_gap)) / 0.25
        rank_term = (self.R_g - 2.0) / 2.0
        s_raw = self.alpha_delta * gap_term + self.alpha_rank * rank_term
        self.s_ann = float(max(0.0, min(1.0, s_raw)))

        if L is None:
            self.L = 3 if (self.s_ann > 0.5 and n >= 6) else 2
        else:
            self.L = int(max(1, L))

        # RHF occupation in interleaved spin ordering (alpha: 2p, beta: 2p+1)
        n_beta = self.n_electrons // 2
        n_alpha = self.n_electrons - n_beta
        occ = _np.zeros(self.n_qubits, dtype=int)
        for p in range(min(n_alpha, self.n_spatial)):
            w = 2 * p
            if w < self.n_qubits:
                occ[w] = 1
        for p in range(min(n_beta, self.n_spatial)):
            w = 2 * p + 1
            if w < self.n_qubits:
                occ[w] = 1
        self._hf_occ = occ

        # Spatial pairs and distances
        self.pairs_spatial: List[Tuple[int, int]] = []
        self.dists: List[int] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                self.pairs_spatial.append((p, q))
                self.dists.append(q - p)
        self.max_dist = max(self.dists) if self.dists else 0

        # RBF bins for geminal locality: centers and widths from quantile bins
        self._g_centers, self._g_sigmas = self._make_rbf_bins(self.dists, self.B_g)
        # Precompute geminal RBF per pair per b
        self._gem_rbf_per_pair: List[List[float]] = []
        for d in self.dists:
            vals = [math.exp(-0.5 * ((d - c) / (s + 1e-9)) ** 2) for c, s in zip(self._g_centers, self._g_sigmas)]
            self._gem_rbf_per_pair.append(vals)

        # ZZ-Jastrow radial basis over distance [0..max_dist]
        self._jj_centers, self._jj_width = self._make_uniform_rbf(self.B_j, self.max_dist)
        self._jj_basis_per_pair: List[List[float]] = []
        for d in self.dists:
            self._jj_basis_per_pair.append([math.exp(-0.5 * ((d - c) / (self._jj_width + 1e-9)) ** 2) for c in self._jj_centers])

        # XY_B features via distance bins (one-hot)
        self._xyb_edges = self._make_quantile_edges(self.dists, min(self.M_xyb, max(1, len(set(self.dists)))))
        self._xyb_bin_of_pair = [self._which_bin(d, self._xyb_edges) for d in self.dists]
        self._xyb_effective_M = min(self.M_xyb, len(self._xyb_edges))

        # Mode systems: DCT-II proxy for geminal and XY_A
        self._ug = self._dct_modes(self.n_spatial, self.R_g)
        self._uxy = self._dct_modes(self.n_spatial, self.R_xy)

        # Hybrid matching P*: greedy near frontier (energy window proxy)
        self.P_star: List[Tuple[int, int]] = self._build_hybrid_matching(n_alpha, n_beta)

        # Parameter count per layer
        per_layer = 2 * self.R_g  # mu, chi
        per_layer += self.B_g  # alpha locality scalers
        per_layer += 2 * self.B_j  # ZZ same and cross
        per_layer += 3  # hybrid params (angles scaled by s_ann at application)
        per_layer += self.R_xy  # XY_A
        per_layer += self._xyb_effective_M  # XY_B
        self._per_layer_n_params = per_layer
        self.n_params = self.L * per_layer

    # ----------------------- helpers: bins, rbf, modes, matching -----------------------
    @staticmethod
    def _make_quantile_edges(dists: List[int], B: int) -> List[float]:
        if B <= 0 or not dists:
            return [float('inf')]
        xs = sorted(dists)
        edges: List[float] = []
        for b in range(1, B + 1):
            frac = b / B
            idx = int(round(frac * (len(xs) - 1)))
            edges.append(float(xs[idx]))
        edges[-1] = float('inf')
        return edges

    @staticmethod
    def _which_bin(val: int, edges: List[float]) -> int:
        for i, e in enumerate(edges):
            if val <= e:
                return i
        return len(edges) - 1

    @staticmethod
    def _make_rbf_bins(dists: List[int], B: int) -> Tuple[List[float], List[float]]:
        if B <= 0 or not dists:
            return [0.0], [1.0]
        xs = sorted(dists)
        N = len(xs)
        # Split into B contiguous bins by quantiles
        bins: List[List[int]] = []
        prev_idx = 0
        for b in range(1, B + 1):
            frac = b / B
            idx = int(round(frac * (N - 1))) + 1
            idx = min(max(idx, prev_idx + 1), N)
            bins.append(xs[prev_idx:idx])
            prev_idx = idx
        centers: List[float] = []
        sigmas: List[float] = []
        for seg in bins:
            if not seg:
                centers.append(0.0)
                sigmas.append(1.0)
            else:
                c = float(sum(seg) / len(seg))
                span = float(max(seg) - min(seg)) if len(seg) > 1 else 1.0
                centers.append(c)
                sigmas.append(max(0.5 * span, 0.5))
        return centers, sigmas

    @staticmethod
    def _make_uniform_rbf(B: int, d_max: int) -> Tuple[List[float], float]:
        if B <= 1:
            return [0.0], 1.0
        span = max(1.0, float(d_max))
        centers = [span * i / (B - 1.0) for i in range(B)]
        width = span / max(3.0, B - 1.0)
        return centers, width

    @staticmethod
    def _dct_modes(n: int, R: int) -> List[List[float]]:
        if n <= 0:
            return []
        modes: List[List[float]] = []
        for k in range(1, R + 1):
            vec: List[float] = []
            norm = math.sqrt(2.0 / n)
            for p in range(n):
                vec.append(norm * math.cos(math.pi * (p + 0.5) * k / n))
            modes.append(vec)
        return modes

    def _build_hybrid_matching(self, n_alpha: int, n_beta: int) -> List[Tuple[int, int]]:
        n_occ = min(n_alpha, n_beta)
        if self.n_spatial < 2:
            return []
        # Proxy energy window width (in orbitals)
        w = 1 if self.n_spatial <= 4 else 2
        C = list(range(max(0, n_occ - w), min(self.n_spatial, n_occ + w + 1)))
        if len(C) < 2:
            return []
        def w_p(p: int) -> float:
            d = abs(p - (n_occ - 0.5))
            return 1.0 / max(0.1 + d, 0.02)
        edges: List[Tuple[float, int, int]] = []
        for i in range(len(C)):
            for j in range(i + 1, len(C)):
                p, q = C[i], C[j]
                s = (1.0 / (1.0 + abs(p - q))) * w_p(p) * w_p(q)
                edges.append((s, p, q))
        edges.sort(key=lambda x: x[0], reverse=True)
        used: set[int] = set()
        match: List[Tuple[int, int]] = []
        for _, p, q in edges:
            if p not in used and q not in used:
                used.add(p)
                used.add(q)
                match.append((p, q))
        return match

    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    # -------------------------------- circuit --------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the AGP-POLAR-RBF-ANNEAL ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, shape (n_params,).
        """
        # RHF reference
        qml.BasisState(state=qml.numpy.array(self._hf_occ, dtype=int), wires=range(self.n_qubits))

        if self.n_spatial < 1:
            return

        idx = 0
        for _layer in range(self.L):
            # ---------------- Pair-first: Polar-RBF geminal ----------------
            mu = [params[idx + k] for k in range(self.R_g)]
            idx += self.R_g
            chi = [params[idx + k] for k in range(self.R_g)]
            idx += self.R_g
            alpha_loc = [params[idx + b] for b in range(self.B_g)]
            idx += self.B_g

            if self.pairs_spatial:
                # locality per pair via RBF scalers
                loc_pair = []  # sum_b alpha_b * rbf_b(d)
                for i_pair in range(len(self.pairs_spatial)):
                    s = 0.0
                    rbfs = self._gem_rbf_per_pair[i_pair]
                    for b in range(self.B_g):
                        s = s + alpha_loc[b] * rbfs[b]
                    loc_pair.append(s)
                # u_k(p)u_k(q) per k per pair
                ukpq: List[List[float]] = []
                for k in range(self.R_g):
                    vec: List[float] = []
                    uk = self._ug[k]
                    for (p, q) in self.pairs_spatial:
                        vec.append(uk[p] * uk[q])
                    ukpq.append(vec)
                # aggregate kappa and lambda per pair
                kappa_pair = [0.0 for _ in range(len(self.pairs_spatial))]
                lambda_pair = [0.0 for _ in range(len(self.pairs_spatial))]
                for i_pair in range(len(self.pairs_spatial)):
                    for k in range(self.R_g):
                        f_k = ukpq[k][i_pair] * loc_pair[i_pair]
                        mk = mu[k]
                        ck = qml.numpy.cos(chi[k])
                        sk = qml.numpy.sin(chi[k])
                        kappa_pair[i_pair] = kappa_pair[i_pair] + mk * ck * f_k
                        lambda_pair[i_pair] = lambda_pair[i_pair] + mk * sk * f_k
                # apply same-spin XY and singlet ZZ combination
                for i_pair, (p, q) in enumerate(self.pairs_spatial):
                    kap = kappa_pair[i_pair]
                    lam = lambda_pair[i_pair]
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wc = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    if self.n_qubits > max(wa, wb):
                        qml.IsingXY(phi=2.0 * kap, wires=[wa, wb])
                    if self.n_qubits > max(wc, wd):
                        qml.IsingXY(phi=2.0 * kap, wires=[wc, wd])
                    # + Z_pαZ_pβ and Z_qαZ_qβ
                    if self.n_qubits > max(wa, wc):
                        qml.IsingZZ(phi=-0.5 * lam, wires=[wa, wc])
                    if self.n_qubits > max(wb, wd):
                        qml.IsingZZ(phi=-0.5 * lam, wires=[wb, wd])
                    # - Z_pαZ_qβ and Z_pβZ_qα
                    if self.n_qubits > max(wa, wd):
                        qml.IsingZZ(phi=+0.5 * lam, wires=[wa, wd])
                    if self.n_qubits > max(wc, wb):
                        qml.IsingZZ(phi=+0.5 * lam, wires=[wc, wb])

            # ---------------- ZZ-Jastrow (distance RBF) ----------------
            gamma_same = [params[idx + b] for b in range(self.B_j)]
            idx += self.B_j
            gamma_cross = [params[idx + b] for b in range(self.B_j)]
            idx += self.B_j
            # same-spin over p<q
            for i_pair, (p, q) in enumerate(self.pairs_spatial):
                basis_vals = self._jj_basis_per_pair[i_pair]
                phi_s = 0.0
                for b in range(self.B_j):
                    phi_s = phi_s + gamma_same[b] * basis_vals[b]
                wa = self._alpha_wire(p)
                wb = self._alpha_wire(q)
                wc = self._beta_wire(p)
                wd = self._beta_wire(q)
                if self.n_qubits > max(wa, wb):
                    qml.IsingZZ(phi=-0.5 * phi_s, wires=[wa, wb])
                if self.n_qubits > max(wc, wd):
                    qml.IsingZZ(phi=-0.5 * phi_s, wires=[wc, wd])
            # cross-spin over all p,q including p==q
            for p in range(self.n_spatial):
                for q in range(self.n_spatial):
                    d = abs(q - p)
                    basis_vals = [math.exp(-0.5 * ((d - c) / (self._jj_width + 1e-9)) ** 2) for c in self._jj_centers]
                    phi_c = 0.0
                    for b in range(self.B_j):
                        phi_c = phi_c + gamma_cross[b] * basis_vals[b]
                    wa = self._alpha_wire(p)
                    wb = self._beta_wire(q)
                    if self.n_qubits > max(wa, wb):
                        qml.IsingZZ(phi=-0.5 * phi_c, wires=[wa, wb])

            # ---------------- Annealed Hybrid micro-layer ----------------
            xi = params[idx]
            a = params[idx + 1]
            b = params[idx + 2]
            idx += 3
            s = self.s_ann
            xi_eff = s * xi
            a_eff = s * a
            b_eff = s * b
            if len(self.P_star) > 0 and s > 0.0:
                # U_DAH proxy: XY over matched pairs
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wbw = self._alpha_wire(q)
                    wc = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    if self.n_qubits > max(wa, wbw):
                        qml.IsingXY(phi=2.0 * xi_eff, wires=[wa, wbw])
                    if self.n_qubits > max(wc, wd):
                        qml.IsingXY(phi=2.0 * xi_eff, wires=[wc, wd])
                # e^{i a_eff A*}
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wb = self._beta_wire(p)
                    wc = self._alpha_wire(q)
                    wd = self._beta_wire(q)
                    for (u, v) in [(wa, wc), (wa, wd), (wb, wc), (wb, wd)]:
                        if self.n_qubits > max(u, v):
                            qml.IsingZZ(phi=-0.5 * a_eff, wires=[u, v])
                # e^{i b_eff B*}
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wc = self._alpha_wire(q)
                    wb = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    if self.n_qubits > max(wa, wc):
                        qml.IsingXY(phi=2.0 * b_eff, wires=[wa, wc])
                    if self.n_qubits > max(wb, wd):
                        qml.IsingXY(phi=2.0 * b_eff, wires=[wb, wd])
                # e^{-i a_eff A*}
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wb = self._beta_wire(p)
                    wc = self._alpha_wire(q)
                    wd = self._beta_wire(q)
                    for (u, v) in [(wa, wc), (wa, wd), (wb, wc), (wb, wd)]:
                        if self.n_qubits > max(u, v):
                            qml.IsingZZ(phi=+0.5 * a_eff, wires=[u, v])

            # ---------------- XY_A spectral (DCT proxy) ----------------
            betaA = [params[idx + k] for k in range(self.R_xy)]
            idx += self.R_xy
            if self.pairs_spatial:
                wkpq: List[List[float]] = []
                for k in range(self.R_xy):
                    vec: List[float] = []
                    uk = self._uxy[k]
                    for (p, q) in self.pairs_spatial:
                        vec.append(uk[p] * uk[q])
                    wkpq.append(vec)
                thetaA_pair = [0.0 for _ in range(len(self.pairs_spatial))]
                for i_pair in range(len(self.pairs_spatial)):
                    th = 0.0
                    for k in range(self.R_xy):
                        th = th + betaA[k] * wkpq[k][i_pair]
                    thetaA_pair[i_pair] = th
                for i_pair, (p, q) in enumerate(self.pairs_spatial):
                    th = thetaA_pair[i_pair]
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wc = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    if self.n_qubits > max(wa, wb):
                        qml.IsingXY(phi=2.0 * th, wires=[wa, wb])
                    if self.n_qubits > max(wc, wd):
                        qml.IsingXY(phi=2.0 * th, wires=[wc, wd])

            # ---------------- XY_B feature-binned (distance) ----------------
            betaB = [params[idx + m] for m in range(self._xyb_effective_M)]
            idx += self._xyb_effective_M
            for i_pair, (p, q) in enumerate(self.pairs_spatial):
                bin_idx = self._xyb_bin_of_pair[i_pair]
                thetaB = 0.0
                if bin_idx < self._xyb_effective_M:
                    thetaB = thetaB + betaB[bin_idx]
                wa = self._alpha_wire(p)
                wb = self._alpha_wire(q)
                wc = self._beta_wire(p)
                wd = self._beta_wire(q)
                if self.n_qubits > max(wa, wb):
                    qml.IsingXY(phi=2.0 * thetaB, wires=[wa, wb])
                if self.n_qubits > max(wc, wd):
                    qml.IsingXY(phi=2.0 * thetaB, wires=[wc, wd])
        # End of circuit
