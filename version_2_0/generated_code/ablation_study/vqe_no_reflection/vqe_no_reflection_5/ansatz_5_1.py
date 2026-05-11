from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as _np


class AGP_POLAR_SEL(BaseVQEAnsatz):
    """Pair‑First AGP with Polar Geminals, Distance‑Binned Locality, and Selective Hybrid Micro‑layer (AGP‑POLAR‑SEL).

    This ansatz is auto-configured from molecule size only (no integrals needed) and scales to any number of qubits.
    It prepares an RHF reference and applies L macro-layers with the order: Pair -> ZZ -> Hybrid (optional) -> XY_A -> XY_B.

    Hyperparameters are automatically chosen from system size with defaults designed for strong accuracy across sizes.

    Args:
        device: execution device (provided by framework)
        hamiltonian: MolecularHamiltonian (only get_* methods are accessed)
        L (int, optional): number of macro-layers. Default decided automatically, but can be set.
        R_g (int, optional): geminal rank (2..4). If None, chosen automatically (2 if small, else 3; max 4).
        B_g (int, optional): number of distance bins for geminal locality (2 or 3). If None, chosen automatically.
        R_xy (int, optional): spectral XY rank (2..4). If None, chosen automatically from size.
        B_j (int, optional): number of ZZ-Jastrow radial basis functions (1..5). If None, chosen automatically.
        M_xyb (int, optional): number of feature-binned XY features. If None, chosen automatically.
        enable_hybrid (bool, optional): force enabling hybrid micro-layer; if None, enabled automatically when rank>2.

    Notes:
        - The ansatz assumes spin-orbital ordering (p_alpha, p_beta) = (2*p, 2*p+1).
        - Only uses PennyLane native operators and does not perform measurements.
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
        enable_hybrid: bool | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs = self.hamiltonian.get_spin_orbitals()
        self.n_spatial = max(1, int(self.n_spin_orbs // 2))
        self.n_electrons = int(self.hamiltonian.get_electrons())

        # Auto hyperparameters from size
        n = self.n_spatial
        # Geminal rank 2..4
        if R_g is None:
            self.R_g = 2 if n <= 4 else (3 if n <= 12 else 4)
        else:
            self.R_g = int(max(1, min(4, R_g)))
            if self.R_g == 1:  # keep at least 2 for AGP character
                self.R_g = 2
        # Geminal distance bins 2 or 3
        if B_g is None:
            self.B_g = 2 if n <= 3 else 3
        else:
            self.B_g = int(max(1, min(3, B_g)))
            if self.B_g == 1 and n >= 3:
                self.B_g = 2
        # Spectral XY rank 2..4
        if R_xy is None:
            self.R_xy = 2 if n <= 4 else (3 if n <= 12 else 4)
        else:
            self.R_xy = int(max(1, min(4, R_xy)))
            if self.R_xy == 1:
                self.R_xy = 2
        # ZZ-Jastrow basis (1..5)
        if B_j is None:
            self.B_j = max(1, min(5, int(math.ceil(math.sqrt(n)))))
        else:
            self.B_j = int(max(1, min(5, B_j)))
        # XY_B feature count
        if M_xyb is None:
            m_suggest = max(1, int(math.ceil(math.log2(max(2, n)))))
            self.M_xyb = min(6, max(1, min(m_suggest, max(1, n - 1))))
        else:
            self.M_xyb = int(max(1, min(6, M_xyb)))
        # Hybrid activation
        if enable_hybrid is None:
            self.enable_hybrid = bool(self.R_g > 2 and n >= 4)
        else:
            self.enable_hybrid = bool(enable_hybrid)
        # Macro-layers
        if L is None:
            self.L = 3 if (self.enable_hybrid and n >= 6) else 2
        else:
            self.L = int(max(1, L))

        # Precompute HF occupation (closed/open-shell heuristic)
        n_beta = self.n_electrons // 2
        n_alpha = self.n_electrons - n_beta
        self._hf_occ = _np.zeros(self.n_qubits, dtype=int)
        # alpha spins on wires 2*p
        for p in range(min(n_alpha, self.n_spatial)):
            w = 2 * p
            if w < self.n_qubits:
                self._hf_occ[w] = 1
        # beta spins on wires 2*p+1
        for p in range(min(n_beta, self.n_spatial)):
            w = 2 * p + 1
            if w < self.n_qubits:
                self._hf_occ[w] = 1

        # Spatial pairs and distances
        self.pairs_spatial: List[Tuple[int, int]] = []
        self.dists: List[int] = []
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                self.pairs_spatial.append((p, q))
                self.dists.append(q - p)
        self.max_dist = max(self.dists) if self.dists else 0

        # Distance bins for geminal locality (hard bins)
        self._geminal_bin_edges = self._make_bin_edges(self.dists, self.B_g)
        self._geminal_bin_of_pair = [self._which_bin(d, self._geminal_bin_edges) for d in self.dists]

        # XY_B feature bins (use up to M_xyb bins)
        self._xyb_bin_edges = self._make_bin_edges(self.dists, min(self.M_xyb, max(1, len(set(self.dists)))))
        self._xyb_bin_of_pair = [self._which_bin(d, self._xyb_bin_edges) for d in self.dists]
        self._xyb_effective_M = min(self.M_xyb, len(self._xyb_bin_edges))

        # ZZ-Jastrow radial basis on distances (Gaussian RBFs over [0..max_dist])
        self._jj_centers, self._jj_width = self._make_rbf_params(self.B_j, self.max_dist)
        # Precompute basis values per pair for speed
        self._jj_basis_per_pair = []  # shape: (num_pairs, B_j)
        for d in self.dists:
            self._jj_basis_per_pair.append(self._rbf_vals(d, self._jj_centers, self._jj_width))

        # Orthonormal spatial modes (DCT-II like) for geminal and XY_A
        self._ug = self._dct_modes(self.n_spatial, self.R_g)
        self._uxy = self._dct_modes(self.n_spatial, self.R_xy)

        # Hybrid matching P*: greedy max-weight near HOMO-LUMO window
        self.P_star: List[Tuple[int, int]] = []
        if self.enable_hybrid and self.n_spatial >= 2:
            self.P_star = self._build_hybrid_matching(n_alpha, n_beta)

        # Per-layer parameter accounting
        per_layer = 2 * self.R_g  # mu, chi
        per_layer += self.B_g  # alpha locality scalers shared across modes
        per_layer += 2 * self.B_j  # ZZ-Jastrow: same-spin tied + cross-spin
        if self.enable_hybrid:
            per_layer += 3  # xi, a, b
        per_layer += self.R_xy  # XY_A
        per_layer += self._xyb_effective_M  # XY_B
        self._per_layer_n_params = per_layer
        self.n_params = self.L * per_layer

    # ------------------------ utility builders ------------------------
    @staticmethod
    def _make_bin_edges(dists: List[int], B: int) -> List[float]:
        if B <= 1 or not dists:
            return [float('inf')]
        sorted_d = sorted(dists)
        edges: List[float] = []
        for b in range(1, B + 1):
            frac = b / B
            idx = int(round(frac * (len(sorted_d) - 1)))
            edges.append(float(sorted_d[idx]))
        # ensure nondecreasing and +inf tail-like behavior
        edges[-1] = float('inf')
        return edges

    @staticmethod
    def _which_bin(val: int, edges: List[float]) -> int:
        for i, e in enumerate(edges):
            if val <= e:
                return i
        return len(edges) - 1

    @staticmethod
    def _make_rbf_params(B: int, d_max: int) -> tuple[list[float], float]:
        if B <= 1:
            return [0.0], 1.0
        span = max(1.0, float(d_max))
        centers = [span * (i / (B - 1.0)) for i in range(B)]
        width = span / max(3.0, B - 1.0)
        return centers, width

    @staticmethod
    def _rbf_vals(d: int, centers: list[float], width: float) -> list[float]:
        return [math.exp(-0.5 * ((d - c) / (width + 1e-9)) ** 2) for c in centers]

    @staticmethod
    def _dct_modes(n: int, R: int) -> list[list[float]]:
        if n <= 0:
            return []
        modes: list[list[float]] = []
        for k in range(1, R + 1):
            vec = []
            norm = math.sqrt(2.0 / n)
            for p in range(n):
                val = norm * math.cos(math.pi * (p + 0.5) * k / n)
                vec.append(val)
            modes.append(vec)
        return modes

    def _build_hybrid_matching(self, n_alpha: int, n_beta: int) -> List[Tuple[int, int]]:
        # Candidate window around frontier; heuristic window size
        n_occ = min(n_alpha, n_beta)  # frontier index
        if self.n_spatial < 2:
            return []
        w = 1 if self.n_spatial <= 4 else 2
        C = list(range(max(0, n_occ - w), min(self.n_spatial, n_occ + w + 1)))
        if len(C) < 2:
            return []
        # weights S_pq = 1 / (1 + |p-q|) * frontier proximity weights
        def w_p(p: int) -> float:
            d = abs(p - (n_occ - 0.5))
            return 1.0 / max(0.1 + d, 0.02)

        edges: list[tuple[float, int, int]] = []
        for i, p in enumerate(C):
            for j in range(i + 1, len(C)):
                q = C[j]
                s = (1.0 / (1.0 + abs(p - q))) * w_p(p) * w_p(q)
                edges.append((s, p, q))
        edges.sort(key=lambda x: x[0], reverse=True)
        used: set[int] = set()
        matching: list[tuple[int, int]] = []
        for _, p, q in edges:
            if (p not in used) and (q not in used):
                used.add(p)
                used.add(q)
                matching.append((p, q))
        return matching

    # ----------------------------- wiring helpers -----------------------------
    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    # ------------------------------- circuit ---------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the AGP-POLAR-SEL ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Prepare RHF-like reference state
        qml.BasisState(state=qml.numpy.array(self._hf_occ, dtype=int), wires=range(self.n_qubits))

        if self.n_spatial < 1:
            return

        # Iterate over macro-layers
        idx = 0
        for _layer in range(self.L):
            # -------------------- Geminal Pair-first (AGP with polar mixing) --------------------
            # Extract parameters
            mu = [params[idx + k] for k in range(self.R_g)]
            idx += self.R_g
            chi = [params[idx + k] for k in range(self.R_g)]
            idx += self.R_g
            alpha_loc = [params[idx + b] for b in range(self.B_g)]
            idx += self.B_g

            # Precompute mode-separated kernels across pairs
            # For each pair, build f_k(p,q) = u_k(p) u_k(q) * sum_b alpha_b g_b(dist)
            # Then accumulate kappa, lambda via polar mixing
            if self.pairs_spatial:
                # locality factor per pair from bins
                loc_pair = [alpha_loc[self._geminal_bin_of_pair[i]] for i in range(len(self.pairs_spatial))]
                # u_k(p)u_k(q) per k per pair
                ukpq = []  # list of length R_g, each list length num_pairs
                for k in range(self.R_g):
                    vec = []
                    uk = self._ug[k]
                    for (p, q) in self.pairs_spatial:
                        vec.append(uk[p] * uk[q])
                    ukpq.append(vec)
                # total XY and ZZ amplitudes per pair
                kappa_pair = [0.0 for _ in range(len(self.pairs_spatial))]
                lam_pair = [0.0 for _ in range(len(self.pairs_spatial))]
                for i_pair in range(len(self.pairs_spatial)):
                    for k in range(self.R_g):
                        f_k = ukpq[k][i_pair] * loc_pair[i_pair]
                        mk = mu[k]
                        ck = qml.numpy.cos(chi[k])
                        sk = qml.numpy.sin(chi[k])
                        kappa_pair[i_pair] = kappa_pair[i_pair] + mk * ck * f_k
                        lam_pair[i_pair] = lam_pair[i_pair] + mk * sk * f_k
                # Apply pairwise gates over spins (commuting structure allows accumulation)
                for i_pair, (p, q) in enumerate(self.pairs_spatial):
                    kap = kappa_pair[i_pair]
                    lam = lam_pair[i_pair]
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wc = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    # XY same-spin with phi = 2*kappa (to realize i kappa/2 (XX+YY))
                    if self.n_qubits > max(wa, wb):
                        qml.IsingXY(phi=2.0 * kap, wires=[wa, wb])
                    if self.n_qubits > max(wc, wd):
                        qml.IsingXY(phi=2.0 * kap, wires=[wc, wd])
                    # ZZ singlet-correlating combination using IsingZZ(phi_pl=-lambda/2) per term
                    # + (pα,pβ) and (qα,qβ)
                    if self.n_qubits > max(wa, wc):
                        qml.IsingZZ(phi=-0.5 * lam, wires=[wa, wc])
                    if self.n_qubits > max(wb, wd):
                        qml.IsingZZ(phi=-0.5 * lam, wires=[wb, wd])
                    # - (pα,qβ) and (pβ,qα)
                    if self.n_qubits > max(wa, wd):
                        qml.IsingZZ(phi=+0.5 * lam, wires=[wa, wd])
                    if self.n_qubits > max(wc, wb):
                        qml.IsingZZ(phi=+0.5 * lam, wires=[wc, wb])

            # -------------------- Irrep-aware ZZ-Jastrow (proxy: distance-RBF) --------------------
            # gammas: same-spin tied (aa=bb) and cross-spin (ab)
            gamma_same = [params[idx + b] for b in range(self.B_j)]
            idx += self.B_j
            gamma_cross = [params[idx + b] for b in range(self.B_j)]
            idx += self.B_j
            # Apply over same-spin spatial pairs p<q
            for i_pair, (p, q) in enumerate(self.pairs_spatial):
                basis_vals = self._jj_basis_per_pair[i_pair]
                phi_target = 0.0
                for b in range(self.B_j):
                    phi_target = phi_target + gamma_same[b] * basis_vals[b]
                # same-spin alpha-alpha and beta-beta
                wa = self._alpha_wire(p)
                wb = self._alpha_wire(q)
                wc = self._beta_wire(p)
                wd = self._beta_wire(q)
                if self.n_qubits > max(wa, wb):
                    qml.IsingZZ(phi=-0.5 * phi_target, wires=[wa, wb])
                if self.n_qubits > max(wc, wd):
                    qml.IsingZZ(phi=-0.5 * phi_target, wires=[wc, wd])
            # cross-spin alpha-beta over all p,q (include p==q)
            for p in range(self.n_spatial):
                for q in range(self.n_spatial):
                    d = abs(q - p)
                    basis_vals = self._rbf_vals(d, self._jj_centers, self._jj_width)
                    phi_target = 0.0
                    for b in range(self.B_j):
                        phi_target = phi_target + gamma_cross[b] * basis_vals[b]
                    wa = self._alpha_wire(p)
                    wb = self._beta_wire(q)
                    if self.n_qubits > max(wa, wb):
                        qml.IsingZZ(phi=-0.5 * phi_target, wires=[wa, wb])

            # -------------------- Selective Hybrid micro-layer (optional) --------------------
            if self.enable_hybrid and len(self.P_star) > 0:
                xi = params[idx]
                a = params[idx + 1]
                b = params[idx + 2]
                idx += 3
                # Simplified DAH: XY with angle xi over matched pairs
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wb = self._alpha_wire(q)
                    wc = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    if self.n_qubits > max(wa, wb):
                        qml.IsingXY(phi=2.0 * xi, wires=[wa, wb])
                    if self.n_qubits > max(wc, wd):
                        qml.IsingXY(phi=2.0 * xi, wires=[wc, wd])
                # e^{i a A*}
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wb = self._beta_wire(p)
                    wc = self._alpha_wire(q)
                    wd = self._beta_wire(q)
                    for (u, v) in [(wa, wc), (wa, wd), (wb, wc), (wb, wd)]:
                        if self.n_qubits > max(u, v):
                            qml.IsingZZ(phi=-0.5 * a, wires=[u, v])
                # e^{i b B*}
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wc = self._alpha_wire(q)
                    wb = self._beta_wire(p)
                    wd = self._beta_wire(q)
                    if self.n_qubits > max(wa, wc):
                        qml.IsingXY(phi=2.0 * b, wires=[wa, wc])
                    if self.n_qubits > max(wb, wd):
                        qml.IsingXY(phi=2.0 * b, wires=[wb, wd])
                # e^{-i a A*}
                for (p, q) in self.P_star:
                    wa = self._alpha_wire(p)
                    wb = self._beta_wire(p)
                    wc = self._alpha_wire(q)
                    wd = self._beta_wire(q)
                    for (u, v) in [(wa, wc), (wa, wd), (wb, wc), (wb, wd)]:
                        if self.n_qubits > max(u, v):
                            qml.IsingZZ(phi=+0.5 * a, wires=[u, v])

            # -------------------- XY_A spectral pass --------------------
            betaA = [params[idx + k] for k in range(self.R_xy)]
            idx += self.R_xy
            if self.pairs_spatial:
                # precompute W_k(p,q) = u_k(p)u_k(q)
                wkpq = []
                for k in range(self.R_xy):
                    vec = []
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

            # -------------------- XY_B feature-binned pass --------------------
            betaB = [params[idx + m] for m in range(self._xyb_effective_M)]
            idx += self._xyb_effective_M
            for i_pair, (p, q) in enumerate(self.pairs_spatial):
                bin_idx = self._xyb_bin_of_pair[i_pair]
                # One-hot feature over bins up to effective M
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

        # End of circuit; no measurements here
