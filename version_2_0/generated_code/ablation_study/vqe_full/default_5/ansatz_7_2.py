from typing import List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class FSNONBSU2CollExLRJEchoTildeMetricOpt(BaseVQEAnsatz):
    """FSN-ONB-SU2-CollEx-LRJ-Echoρ̃-MetricOpt ansatz (number-of-qubits agnostic).

    Blocks per layer (symmetric Strang-like ordering for diagonal/exchange):
      - OO/VV pre-rotations (neighbor OrbitalRotation)
      - FSN-XY pass 1 with reparam (tanh(theta/theta0) scaled by per-bin ρ̃)
      - Diagonal Low-Rank Jastrow (spin-symmetric, no ancilla): exp(i α_k (∑_p c_{k,p} n_p)^2)
      - SU(2) exchange (IsingXY + ZZ) on top-K spatial pairs
      - Pair logical transport (DoubleExcitation) on parity-split neighbors
      - SU(2) exchange (same params, reverse order)
      - Diagonal Low-Rank Jastrow (same params, reverse order)
      - FSN-XY pass 2 (per-bin angles)

    Defaults target robust accuracy while keeping depth moderate via low-rank diagonal compression.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 1,
        include_local_su2: bool = True,
        include_pre_givens: bool = True,
        n_xy_bins: int = 4,
        r_xy: int = 4,
        include_exchange: bool = True,
        k_exchange: int = 8,
        include_pair_transport: bool = True,
        n_bands: int = 4,
        lrj_rank: int | None = None,
        lrj_prune_tau: float = 1e-4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem dimensions (use allowed API only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        if n_spin_orbs != self.n_qubits:
            n_spin_orbs = self.n_qubits
        self.M_spatial: int = max(1, n_spin_orbs // 2)
        ne_total: int = self.hamiltonian.get_electrons()
        self.M_occ: int = max(0, min(self.M_spatial, ne_total // 2))
        self.M_virt: int = max(0, self.M_spatial - self.M_occ)

        # Hyperparameters / toggles
        self.layers: int = max(1, int(layers))
        self.include_local_su2: bool = bool(include_local_su2)
        self.include_pre_givens: bool = bool(include_pre_givens)
        self.n_xy_bins: int = max(1, min(int(n_xy_bins), self.M_spatial))
        self.r_xy: int = max(1, int(r_xy))
        self.include_exchange: bool = bool(include_exchange)
        self.k_exchange_req: int = max(0, int(k_exchange))
        self.include_pair_transport: bool = bool(include_pair_transport)
        self.n_bands: int = max(1, min(int(n_bands), self.M_spatial))
        # Low-rank Jastrow rank default
        if lrj_rank is None:
            # K_default = min(6, max(2, ceil(0.12 * M)))
            lrj_rank = max(2, min(6, math.ceil(0.12 * self.M_spatial)))
        self.lrj_rank_req: int = max(1, int(lrj_rank))
        self.lrj_prune_tau: float = float(max(0.0, lrj_prune_tau))

        # Structural partitions
        self._bands: List[Tuple[int, int]] = self._partition_bands(self.M_spatial, self.n_bands)

        # Pre-rotations (neighbor Givens) inside occupied and virtual segments
        self._givens_pairs_occ: List[Tuple[int, int]] = []
        self._givens_pairs_virt: List[Tuple[int, int]] = []
        if self.include_pre_givens:
            if self.M_occ >= 2:
                self._givens_pairs_occ = [(i, i + 1) for i in range(self.M_occ - 1)]
            if self.M_virt >= 2:
                base = self.M_occ
                self._givens_pairs_virt = [(base + i, base + i + 1) for i in range(self.M_virt - 1)]

        # XY edges between occupied and virtual (same spin)
        self._xy_edges: List[Tuple[int, int, int, int]] = self._build_xy_edges()

        # Exchange pairs: choose nearest spatial pairs (top-K)
        self._exchange_pairs: List[Tuple[int, int]] = []
        if self.include_exchange and self.M_spatial >= 2:
            candidates: List[Tuple[int, int, int]] = []  # (dist, i, j)
            for i in range(self.M_spatial - 1):
                for j in range(i + 1, self.M_spatial):
                    candidates.append((j - i, i, j))
            candidates.sort(key=lambda x: x[0])
            k_eff = max(0, min(self.k_exchange_req, len(candidates)))
            self._exchange_pairs = [(i, j) for _, i, j in candidates[:k_eff]]

        # Parity-split pair transport pairs (i, i+2) inside bands by parity
        self._parity_transport_pairs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        if self.include_pair_transport and self.M_spatial >= 4:
            for b_idx, (b_start, b_end) in enumerate(self._bands):
                for parity in (0, 1):
                    plist: List[Tuple[int, int]] = []
                    i0 = b_start if (b_start % 2 == parity) else b_start + 1
                    for i in range(i0, b_end - 2, 2):
                        j = i + 2
                        if j < b_end:
                            plist.append((i, j))
                    self._parity_transport_pairs[(b_idx, parity)] = plist

        # Low-Rank Jastrow factor coefficient vectors (deterministic, locality-aware); fallback if rank too large
        self._lrj_coeffs: List[List[Tuple[int, float]]] = self._build_lrj_factors()

        # Parameter accounting per layer
        self._section_sizes: Dict[str, int] = {}
        per_layer = 0

        # Local SU(2)
        if self.include_local_su2:
            self._section_sizes["su2"] = 3 * self.n_qubits
            per_layer += self._section_sizes["su2"]
        else:
            self._section_sizes["su2"] = 0

        # Pre Givens
        n_giv = len(self._givens_pairs_occ) + len(self._givens_pairs_virt)
        if self.include_pre_givens and n_giv > 0:
            self._section_sizes["givens"] = n_giv
            per_layer += n_giv
        else:
            self._section_sizes["givens"] = 0

        # XY1 reparam: r_xy globals + n_bins deltas + n_bins rho + theta0 scalar
        self._section_sizes["xy1_globals"] = self.r_xy
        self._section_sizes["xy1_deltas"] = self.n_xy_bins
        self._section_sizes["xy1_rho"] = self.n_xy_bins
        self._section_sizes["xy1_theta0"] = 1
        per_layer += self.r_xy + self.n_xy_bins + self.n_xy_bins + 1

        # Diagonal LRJ: one amplitude per factor
        self._section_sizes["lrj_alphas"] = len(self._lrj_coeffs)
        per_layer += self._section_sizes["lrj_alphas"]

        # Exchange: single shared parameter if any pair exists
        if self.include_exchange and len(self._exchange_pairs) > 0:
            self._section_sizes["exchange_xi"] = 1
            per_layer += 1
        else:
            self._section_sizes["exchange_xi"] = 0

        # Pair transport: 2*n_bands
        if self.include_pair_transport:
            self._section_sizes["pair_kappa"] = 2 * self.n_bands
            per_layer += 2 * self.n_bands
        else:
            self._section_sizes["pair_kappa"] = 0

        # XY2 per-bin
        self._section_sizes["xy2_bins"] = self.n_xy_bins
        per_layer += self.n_xy_bins

        self.params_per_layer: int = per_layer
        self.n_params = self.layers * self.params_per_layer

    # ----- helpers -----
    def _partition_bands(self, m_spatial: int, n_bands: int) -> List[Tuple[int, int]]:
        bands: List[Tuple[int, int]] = []
        size = m_spatial // n_bands
        rem = m_spatial % n_bands
        start = 0
        for b in range(n_bands):
            extra = 1 if b < rem else 0
            end = start + size + extra
            bands.append((start, end))
            start = end
        return bands

    def _build_xy_edges(self) -> List[Tuple[int, int, int, int]]:
        edges: List[Tuple[int, int, int, int]] = []
        if self.M_occ == 0 or self.M_virt == 0:
            return edges
        for s in (0, 1):
            for i in range(self.M_occ):
                for j in range(self.M_occ, self.M_spatial):
                    dist = (j - i)
                    b = min(max(dist - 1, 0), self.n_xy_bins - 1)
                    u = 2 * i + s
                    v = 2 * j + s
                    if u < self.n_qubits and v < self.n_qubits:
                        edges.append((u, v, b, dist))
        return edges

    def _build_lrj_factors(self) -> List[List[Tuple[int, float]]]:
        # Deterministic low-rank factors c_{k,p} over spatial orbitals with pruning; fallback to block-local if rank large
        M = self.M_spatial
        K_req = self.lrj_rank_req
        K_fallback = max(10, math.ceil(0.25 * M))
        tau = self.lrj_prune_tau

        coeffs: List[List[Tuple[int, float]]] = []

        def normalized(vec: List[float]) -> List[float]:
            norm = math.sqrt(sum(v * v for v in vec)) if vec else 1.0
            if norm < 1e-12:
                return [0.0 for _ in vec]
            return [v / norm for v in vec]

        if K_req <= K_fallback:
            # Global cosine-localized modes centered uniformly
            centers = [int(round((k + 0.5) * M / K_req - 0.5)) for k in range(K_req)]
            sigma = max(1.5, 0.2 * max(1, M))
            for c in centers:
                vec = []
                for p in range(M):
                    # smooth localized profile (Gaussian * cosine)
                    g = math.exp(-0.5 * ((p - c) / sigma) ** 2)
                    w = math.cos(math.pi * (p - c) / max(1, M))
                    vec.append(g * w)
                vec = normalized(vec)
                sparse = [(p, v) for p, v in enumerate(vec) if abs(v) >= tau]
                if sparse:
                    coeffs.append(sparse)
        else:
            # Fallback: hierarchical block-local factors + small residual global modes
            bsize = min(12, max(2, int(math.ceil(math.sqrt(M)))))
            blocks: List[Tuple[int, int]] = [(i, min(i + bsize, M)) for i in range(0, M, bsize)]
            for (s, e) in blocks:
                vec = [0.0] * M
                L = e - s
                if L <= 0:
                    continue
                for p in range(s, e):
                    # Hamming-like window across block
                    phase = math.pi * (p - s + 0.5) / max(1, L)
                    vec[p] = (0.54 - 0.46 * math.cos(2 * phase))
                vec = normalized(vec)
                sparse = [(p, v) for p, v in enumerate(vec) if abs(v) >= tau]
                if sparse:
                    coeffs.append(sparse)
            # two residual global modes
            for k in range(2):
                vec = [math.cos((k + 1) * math.pi * (p + 0.5) / max(1, M)) for p in range(M)]
                vec = normalized(vec)
                sparse = [(p, v) for p, v in enumerate(vec) if abs(v) >= tau]
                if sparse:
                    coeffs.append(sparse)

        # Cap to requested rank if over-produced
        if len(coeffs) > self.lrj_rank_req:
            coeffs = coeffs[: self.lrj_rank_req]
        if len(coeffs) == 0:
            # ensure at least one trivial factor (uniform)
            vec = [1.0 / math.sqrt(max(1, self.M_spatial)) for _ in range(self.M_spatial)]
            coeffs = [[(p, vec[p]) for p in range(self.M_spatial) if abs(vec[p]) >= self.lrj_prune_tau]]
        return coeffs

    def _zz(self, phi: float, w0: int, w1: int) -> None:
        # exp(i phi Z⊗Z)
        qml.CNOT(wires=[w0, w1])
        qml.RZ(phi=phi, wires=w1)
        qml.CNOT(wires=[w0, w1])

    def _hf_prepare(self) -> None:
        ne_total = self.hamiltonian.get_electrons()
        bits = [1 if i < min(self.n_qubits, ne_total) else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(bits, requires_grad=False), wires=list(range(self.n_qubits)))

    # ----- circuit -----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the FSN-ONB-SU2-CollEx-LRJ-Echoρ̃-MetricOpt circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,)
        """
        self._hf_prepare()

        nQ = self.n_qubits
        M = self.M_spatial

        p_idx = 0
        for _layer in range(self.layers):
            # Local SU(2)
            if self._section_sizes["su2"] > 0:
                for q in range(nQ):
                    phi = params[p_idx + 0]
                    theta = params[p_idx + 1]
                    omega = params[p_idx + 2]
                    qml.Rot(phi=phi, theta=theta, omega=omega, wires=q)
                    p_idx += 3

            # OO/VV pre Givens (neighbor OrbitalRotation)
            if self._section_sizes["givens"] > 0:
                for (i, j) in self._givens_pairs_occ:
                    ang = params[p_idx]
                    p_idx += 1
                    wires = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                    if max(wires) < nQ:
                        qml.OrbitalRotation(phi=ang, wires=wires)
                for (i, j) in self._givens_pairs_virt:
                    ang = params[p_idx]
                    p_idx += 1
                    wires = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                    if max(wires) < nQ:
                        qml.OrbitalRotation(phi=ang, wires=wires)

            # XY1 reparam (θ_eff -> ζ = ρ̃_b * tanh(θ_eff / θ0))
            xy1_globals: List[float] = []
            for _ in range(self._section_sizes["xy1_globals"]):
                xy1_globals.append(params[p_idx])
                p_idx += 1
            xy1_deltas: List[float] = []
            for _ in range(self._section_sizes["xy1_deltas"]):
                xy1_deltas.append(params[p_idx])
                p_idx += 1
            xy1_rho: List[float] = []
            for _ in range(self._section_sizes["xy1_rho"]):
                xy1_rho.append(params[p_idx])
                p_idx += 1
            theta0 = params[p_idx]
            p_idx += 1
            # stabilize theta0 magnitude without breaking differentiability
            sign_theta0 = qml.numpy.where(theta0 >= 0.0, 1.0, -1.0)
            theta0 = sign_theta0 * qml.numpy.maximum(qml.numpy.abs(theta0), 1e-6)

            if len(self._xy_edges) > 0:
                denom = (M + 1)
                for (u, v, b, dist) in self._xy_edges:
                    theta_eff = 0.0
                    for j in range(self.r_xy):
                        theta_eff += xy1_globals[j] * qml.numpy.cos((j + 1) * math.pi * dist / denom)
                    theta_eff += xy1_deltas[b]
                    zeta = xy1_rho[b] * qml.numpy.tanh(theta_eff / theta0)
                    qml.IsingXY(phi=zeta, wires=[u, v])

            # Symmetric Strang core: Diagonal LRJ -> Exchange -> Pair -> Exchange -> Diagonal LRJ
            # Diagonal LRJ (factorized, spin-symmetric)
            def apply_lrj() -> None:
                for f_idx in range(self._section_sizes["lrj_alphas"]):
                    alpha_k = params[p_idx_base + f_idx]
                    # onsite terms: exp(i α c_p^2 n_p) -> RZ on both spins with phi=α c_p^2
                    for (p, c_p) in self._lrj_coeffs[f_idx]:
                        for s in (0, 1):
                            w = 2 * p + s
                            if w < nQ:
                                qml.RZ(phi=alpha_k * (c_p * c_p), wires=w)
                    # pair terms: for p<q over supports; implement via ZZ and single-qubit Z from n_a n_b decomposition
                    supp = self._lrj_coeffs[f_idx]
                    Ls = len(supp)
                    for a in range(Ls):
                        p, c_p = supp[a]
                        for b in range(a + 1, Ls):
                            q, c_q = supp[b]
                            gamma = alpha_k * c_p * c_q
                            for sa in (0, 1):
                                wa = 2 * p + sa
                                if wa >= nQ:
                                    continue
                                # RZ on wa with phi = gamma/2 (since exp(-i (gamma/4) Z) = RZ(gamma/2))
                                qml.RZ(phi=gamma / 2.0, wires=wa)
                                for sb in (0, 1):
                                    wb = 2 * q + sb
                                    if wb >= nQ:
                                        continue
                                    # RZ on wb (only once per (p,q) pair for each sb)
                                    qml.RZ(phi=gamma / 2.0, wires=wb)
                                    # ZZ entangler with phi = gamma/4 to implement exp(i (gamma/4) Z_a Z_b)
                                    self._zz(phi=gamma / 4.0, w0=wa, w1=wb)

            # Exchange block
            def apply_exchange(xi_val: float) -> None:
                if not (self.include_exchange and len(self._exchange_pairs) > 0):
                    return
                for (i, j) in self._exchange_pairs:
                    for s in (0, 1):
                        wa = 2 * i + s
                        wb = 2 * j + s
                        if max(wa, wb) < nQ:
                            qml.IsingXY(phi=xi_val, wires=[wa, wb])
                            self._zz(phi=xi_val, w0=wa, w1=wb)

            # Pair transport block
            def apply_pair_transport(kappa_vals: Dict[Tuple[int, int], float]) -> None:
                if not self.include_pair_transport:
                    return
                for b_idx, _rng in enumerate(self._bands):
                    for parity in (0, 1):
                        ang = kappa_vals.get((b_idx, parity), 0.0)
                        if False:
                            continue
                        for (i, j) in self._parity_transport_pairs.get((b_idx, parity), []):
                            wires = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
                            if max(wires) < nQ:
                                qml.DoubleExcitation(theta=ang, wires=wires)

            # Capture parameter indices for reusable sections inside the Strang core
            p_idx_base = p_idx
            # LRJ alphas occupy [p_idx, p_idx + n_lrj)
            n_lrj = self._section_sizes["lrj_alphas"]
            p_idx += n_lrj
            # exchange xi if any
            xi_val = 0.0
            if self._section_sizes["exchange_xi"] > 0:
                xi_val = params[p_idx]
                p_idx += 1
            # pair transport kappas
            kappa_vals: Dict[Tuple[int, int], float] = {}
            if self._section_sizes["pair_kappa"] > 0:
                for b_idx in range(self.n_bands):
                    for parity in (0, 1):
                        kappa_vals[(b_idx, parity)] = params[p_idx]
                        p_idx += 1

            # Apply: LRJ -> Exchange -> Pair -> Exchange -> LRJ (same params)
            apply_lrj()
            apply_exchange(xi_val)
            apply_pair_transport(kappa_vals)
            apply_exchange(xi_val)
            apply_lrj()

            # XY2 per-bin
            xy2_bins: List[float] = []
            for _ in range(self._section_sizes["xy2_bins"]):
                xy2_bins.append(params[p_idx])
                p_idx += 1
            if len(self._xy_edges) > 0:
                for (u, v, b, _dist) in self._xy_edges:
                    qml.IsingXY(phi=xy2_bins[b], wires=[u, v])
        # end layers; no measurements
