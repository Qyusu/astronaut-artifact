from typing import Dict, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class MSTBackboneDistanceBinnedDualMatchingV2(BaseVQEAnsatz):
    """MST‑Backbone + Distance‑Binned Dual‑Matching with Shared‑λ Double Rank‑3 ZZ,
    r=2 Geminals+Mixer, MI‑Weighted Cross‑Density, Dyadic/Brickwork Passes
    (placement‑hardened, ACA‑&‑DF‑aware).

    The architecture uses only a constant number of parameter scalars per block and ties
    angles across distance bins and symmetry orbits, keeping the ansatz independent of the
    number of qubits. Default structural choices follow the design principles for stability.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,              # number of dual-sandwich macro-layers (>=2)
        d_max: int = 4,          # brickwork max distance
        T: int = 3,              # number of global rank vectors for ZZ blocks (shared λ)
        k_max: int = 6,          # geminal support cap for channel-2
        include_bridges: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters (clipped to valid ranges based on n_qubits)
        self.L = max(2, int(L))
        self.d_max = max(1, int(d_max))
        self.T = max(1, int(T))
        self.k_max = max(1, int(k_max))
        self.include_bridges = bool(include_bridges)

        # Logical wires
        self.wires: List[int] = list(range(self.n_qubits))

        # Connectivity primitives
        self.mst_edges: List[Tuple[int, int]] = self._chain_edges(self.n_qubits)
        self.ring_edges: List[Tuple[int, int]] = self._ring_edges(self.n_qubits)

        # Distance bins: {1}, {2}, {>=3 up to d_max}
        self._effective_dmax = min(self.d_max, max(1, self.n_qubits // 2))
        self.edges_d1 = self._edges_at_distance(self.n_qubits, 1)
        self.edges_d2 = self._edges_at_distance(self.n_qubits, 2) if self._effective_dmax >= 2 else []
        self.edges_dge3 = []
        if self._effective_dmax >= 3:
            for d in range(3, self._effective_dmax + 1):
                self.edges_dge3.extend(self._edges_at_distance(self.n_qubits, d))
        # Matchings for d=1 (even/odd)
        self.match_even_d1 = self._matching_edges_distance(self.n_qubits, distance=1, offset=0)
        self.match_odd_d1 = self._matching_edges_distance(self.n_qubits, distance=1, offset=1)
        # Matchings for d=2 (even/odd) used in U_G^min and dual layers
        self.match_even_d2 = self._matching_edges_distance(self.n_qubits, distance=2, offset=0) if self._effective_dmax >= 2 else []
        self.match_odd_d2 = self._matching_edges_distance(self.n_qubits, distance=2, offset=1) if self._effective_dmax >= 2 else []

        # Dyadic distance(s)
        self.dyadic_distances: List[int] = []
        if self.n_qubits >= 4:
            half = self.n_qubits // 2
            if half > 1:
                self.dyadic_distances.append(half)

        # 2-bin partition for pair-density and cross-density
        self.bin0: List[int] = [i for i in self.wires if i < (self.n_qubits // 2)]
        self.bin1: List[int] = [i for i in self.wires if i not in self.bin0]

        # Rank-T vectors v^{(t)} (DF-inspired Fourier components; normalized)
        self.v_vectors: List[qml.numpy.ndarray] = self._rank_vectors_from_dft(T=self.T, n=self.n_qubits)
        # MI-weighted cross-density surrogate weights (normalized)
        self.w_cross: qml.numpy.ndarray = self._normalize_vector(
            qml.numpy.array(
                [1.0 / (1.0 + min(i, abs(self.n_qubits - i))) for i in range(self.n_qubits)],
                dtype=float,
            )
        )

        # Geminal channels: ch1 on d=1 even matching; ch2 on next-nearest capped
        self.geminal_ch1: List[Tuple[int, int]] = list(self.match_even_d1)
        self.geminal_ch2: List[Tuple[int, int]] = self._second_neighbor_pairs_cap(self.n_qubits, cap=self.k_max)

        # Parameter bookkeeping (constant w.r.t. n)
        self._param_slices: Dict[str, Tuple[int, int]] = {}
        p = 0
        # U_G^min: chi1 (d=1 even+odd), chi2 (d=2 even)
        self._param_slices["ugmin"] = (p, p + 2)
        p += 2
        # U_backbone: Theta0 shared, Lambda0 shared
        self._param_slices["backbone_theta0"] = (p, p + 1)
        p += 1
        self._param_slices["backbone_lambda0"] = (p, p + 1)
        p += 1
        # U_L1_full: exchanges per bin (1,2,>=3) + ZZ per bin (1,2,>=3)
        self._param_slices["l1_theta_bins"] = (p, p + 3)
        p += 3
        self._param_slices["l1_lambda_bins"] = (p, p + 3)
        p += 3
        # Rank-T shared lambdas
        self._param_slices["rankT"] = (p, p + self.T)
        p += self.T
        # Brickwork θ_d, d=1.._effective_dmax
        self._param_slices["brickwork"] = (p, p + self._effective_dmax)
        p += self._effective_dmax
        # Dyadic long-range
        self._param_slices["dyadic"] = (p, p + 1)
        p += 1
        # Pair-density stir (eta1, eta2, eps_b)
        self._param_slices["pair_density"] = (p, p + 3)
        p += 3
        # Cross-density (mu)
        self._param_slices["cross_density"] = (p, p + 1)
        p += 1
        # Geminals (kappa1, kappa2)
        self._param_slices["geminals"] = (p, p + 2)
        p += 2
        # Geminal mixer (rho)
        self._param_slices["geminal_mixer"] = (p, p + 1)
        p += 1
        # Ring (zetaA, zetaB)
        self._param_slices["ring"] = (p, p + 2)
        p += 2
        # Dual-sandwich layers for ℓ=2..L: per layer per bin (A_d, lambda_d, B_d) → 3*3 params
        dual_per_layer = 9
        self._param_slices["dualsand"] = (p, p + dual_per_layer * (self.L - 1))
        p += dual_per_layer * (self.L - 1)
        # Bridges (phi, mu_bridge) optional
        if self.include_bridges:
            self._param_slices["bridges"] = (p, p + 2)
            p += 2
        else:
            self._param_slices["bridges"] = (p, p)

        self.n_params = p

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the distance-binned dual-matching ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        n = self.n_qubits
        if n == 0:
            return

        # Prepare |HF> reference
        n_elec = self._active_electrons_or_total()
        hf = qml.numpy.zeros((n,), dtype=int)
        hf[: min(n, n_elec)] = 1
        qml.BasisState(state=hf, wires=self.wires)

        # U_backbone: MST with shared Theta0 and Lambda0
        bs, be = self._param_slices["backbone_theta0"]
        ls, le = self._param_slices["backbone_lambda0"]
        Theta0 = params[bs]
        Lambda0 = params[ls]
        for (i, j) in self.mst_edges:
            self._exchange_block(i, j, Theta0)
        for (i, j) in self.mst_edges:
            self._zz(i, j, 2.0 * Lambda0)

        # U_G^min: small entrance exchanges on matchings
        us, ue = self._param_slices["ugmin"]
        chi1, chi2 = params[us], params[us + 1]
        for (i, j) in self.match_even_d1:
            self._exchange_block(i, j, chi1)
        for (i, j) in self.match_odd_d1:
            self._exchange_block(i, j, chi1)
        for (i, j) in self.match_even_d2:
            self._exchange_block(i, j, chi2)

        # U_L1_full: distance-binned exchanges and ZZ
        t_s, t_e = self._param_slices["l1_theta_bins"]
        l_s, l_e = self._param_slices["l1_lambda_bins"]
        th_d1, th_d2, th_dge3 = params[t_s], params[t_s + 1], params[t_s + 2]
        la_d1, la_d2, la_dge3 = params[l_s], params[l_s + 1], params[l_s + 2]
        for (i, j) in self.edges_d1:
            self._exchange_block(i, j, th_d1)
            self._zz(i, j, 2.0 * la_d1)
        for (i, j) in self.edges_d2:
            self._exchange_block(i, j, th_d2)
            self._zz(i, j, 2.0 * la_d2)
        for (i, j) in self.edges_dge3:
            self._exchange_block(i, j, th_dge3)
            # scale long-range ZZ lightly to stabilize
            self._zz(i, j, 2.0 * la_dge3 / max(2, n))

        # Rank-T ZZ (placement #1)
        r_s, r_e = self._param_slices["rankT"]
        self._rankT_zz(params[r_s:r_e])

        # U_dyad: long-range exchange along dyadic distances
        dy_s, dy_e = self._param_slices["dyadic"]
        v_long = params[dy_s]
        for dist in self.dyadic_distances:
            for i in range(n):
                j = (i + dist) % n
                if i < j:
                    self._exchange_block(i, j, v_long / max(1, n))

        # U_BW: brickwork exchanges for distances 1..d_max
        bw_s, bw_e = self._param_slices["brickwork"]
        for d in range(1, self._effective_dmax + 1):
            angle = params[bw_s + (d - 1)]
            for (i, j) in self._edges_at_distance(n, d):
                self._exchange_block(i, j, angle)

        # Rank-T ZZ (placement #2) reuses the same shared lambdas
        self._rankT_zz(params[r_s:r_e])

        # Pair-density stirring: two-bin within and across
        pd_s, pd_e = self._param_slices["pair_density"]
        eta1, eta2, eps_b = params[pd_s], params[pd_s + 1], params[pd_s + 2]
        self._pair_density_stir(eta1, eta2, eps_b)

        # Cross-density Jastrow with MI-weighted weights
        cd_s, cd_e = self._param_slices["cross_density"]
        mu = params[cd_s]
        self._cross_density(mu)

        # Geminals r=2 on preconfigured channels + mixer
        g_s, g_e = self._param_slices["geminals"]
        k1, k2 = params[g_s], params[g_s + 1]
        for (i, j) in self.geminal_ch1:
            self._exchange_block(i, j, k1)
        for (i, j) in self.geminal_ch2:
            self._exchange_block(i, j, k2)
        mx_s, mx_e = self._param_slices["geminal_mixer"]
        rho = params[mx_s]
        for w in self.wires:
            qml.RX(phi=rho, wires=w)

        # Ring layer: exchange + weak ZZ around the ring
        r_sli, r_ele = self._param_slices["ring"]
        zA, zB = params[r_sli], params[r_sli + 1]
        for (i, j) in self.ring_edges:
            self._exchange_block(i, j, zA)
            self._zz(i, j, 2.0 * zB / max(1, n))

        # Dual-sandwich layers ℓ=2..L with distance bins
        ds_s, ds_e = self._param_slices["dualsand"]
        idx = 0
        for _layer in range(2, self.L + 1):
            # bins: d=1, d=2, d>=3
            # For each bin: (A_d, lambda_d, B_d)
            if ds_s + idx + 9 > ds_e:
                break
            A1, La1, B1 = params[ds_s + idx], params[ds_s + idx + 1], params[ds_s + idx + 2]
            A2, La2, B2 = params[ds_s + idx + 3], params[ds_s + idx + 4], params[ds_s + idx + 5]
            Ag, Lag, Bg = params[ds_s + idx + 6], params[ds_s + idx + 7], params[ds_s + idx + 8]
            idx += 9
            # d=1 bin
            for (i, j) in self.match_even_d1:
                self._exchange_block(i, j, A1)
            for (i, j) in self.edges_d1:
                self._zz(i, j, 2.0 * La1)
            for (i, j) in self.match_odd_d1:
                self._exchange_block(i, j, B1)
            # d=2 bin
            for (i, j) in self.match_even_d2:
                self._exchange_block(i, j, A2)
            for (i, j) in self.edges_d2:
                self._zz(i, j, 2.0 * La2)
            for (i, j) in self.match_odd_d2:
                self._exchange_block(i, j, B2)
            # d>=3 bin
            # Use even indices of edge starts as a surrogate matching; then ZZ; then odd starts
            even_ge3 = [(i, j) for (i, j) in self.edges_dge3 if (i % 2) == 0]
            odd_ge3 = [(i, j) for (i, j) in self.edges_dge3 if (i % 2) == 1]
            for (i, j) in even_ge3:
                self._exchange_block(i, j, Ag)
            for (i, j) in self.edges_dge3:
                self._zz(i, j, 2.0 * Lag / max(2, n))
            for (i, j) in odd_ge3:
                self._exchange_block(i, j, Bg)

        # Bridges (optional)
        b_s, b_e = self._param_slices["bridges"]
        if b_e > b_s and n >= 2:
            phi, mu_bridge = params[b_s], params[b_s + 1]
            self._exchange_block(0, n - 1, phi)
            half = n // 2
            if half > 0:
                pairs = [(i, (i + half) % n) for i in range(half)]
                norm_b = 1.0 / max(1, len(pairs))
                for (i, j) in pairs:
                    if i < j:
                        self._zz(i, j, 2.0 * mu_bridge * norm_b)

    # ---------------------- helpers ----------------------
    def _active_electrons_or_total(self) -> int:
        try:
            ae = int(self.hamiltonian.get_active_electrons())
            aso = int(self.hamiltonian.get_active_spin_orbitals())
            if ae > 0 and aso == self.n_qubits:
                return ae
        except Exception:
            pass
        try:
            return int(self.hamiltonian.get_electrons())
        except Exception:
            return min(self.n_qubits, 0)

    @staticmethod
    def _chain_edges(n: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(max(0, n - 1))]

    @staticmethod
    def _ring_edges(n: int) -> List[Tuple[int, int]]:
        if n < 2:
            return []
        return [(i, (i + 1) % n) for i in range(n)]

    @staticmethod
    def _edges_at_distance(n: int, d: int) -> List[Tuple[int, int]]:
        if n < 2 or d <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + d) % n
            if i < j:
                edges.append((i, j))
        return edges

    @staticmethod
    def _matching_edges_distance(n: int, distance: int, offset: int = 0) -> List[Tuple[int, int]]:
        if n < 2 or distance <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        start = offset % 2
        for i in range(start, n, 2):
            j = (i + distance) % n
            if i < j:
                edges.append((i, j))
        return edges

    @staticmethod
    def _second_neighbor_pairs_cap(n: int, cap: int) -> List[Tuple[int, int]]:
        if n < 3:
            return []
        pairs: List[Tuple[int, int]] = []
        for i in range(n):
            j = (i + 2) % n
            if i < j:
                pairs.append((i, j))
            if len(pairs) >= cap:
                break
        return pairs

    @staticmethod
    def _normalize_vector(v: qml.numpy.ndarray) -> qml.numpy.ndarray:
        v = qml.numpy.array(v, dtype=float)
        nrm = float(qml.numpy.linalg.norm(v))
        if nrm == 0.0:
            return qml.numpy.ones_like(v)
        return v / nrm

    def _rank_vectors_from_dft(self, T: int, n: int) -> List[qml.numpy.ndarray]:
        if n <= 1:
            return [qml.numpy.array([1.0]) for _ in range(T)]
        vecs: List[qml.numpy.ndarray] = []
        k = 1
        while len(vecs) < T:
            c = qml.numpy.cos(2.0 * math.pi * k * qml.numpy.arange(n) / float(n))
            s = qml.numpy.sin(2.0 * math.pi * k * qml.numpy.arange(n) / float(n))
            vecs.append(self._normalize_vector(c))
            if len(vecs) < T:
                vecs.append(self._normalize_vector(s))
            k += 1
        return vecs[:T]

    def _exchange_block(self, i: int, j: int, angle: float) -> None:
        if i == j:
            return
        qml.IsingXX(phi=angle, wires=[i, j])
        qml.IsingYY(phi=angle, wires=[i, j])

    def _zz(self, i: int, j: int, angle: float) -> None:
        if i == j:
            return
        qml.IsingZZ(phi=angle, wires=[i, j])

    def _rankT_zz(self, lambdas: qml.numpy.ndarray) -> None:
        n = self.n_qubits
        if n < 2:
            return
        T = min(len(lambdas), len(self.v_vectors))
        for t in range(T):
            lam_t = lambdas[t]
            v = self.v_vectors[t]
            for p in range(n):
                vp = float(v[p])
                if vp == 0.0:
                    continue
                for q in range(p + 1, n):
                    vq = float(v[q])
                    if vq == 0.0:
                        continue
                    self._zz(p, q, 2.0 * lam_t * vp * vq)

    def _pair_density_stir(self, eta1: float, eta2: float, eps_b: float) -> None:
        # within-bin: conjugate ZZ by small exchanges to stir
        for B in [self.bin0, self.bin1]:
            for a_idx in range(len(B)):
                for b_idx in range(a_idx + 1, len(B)):
                    i, j = B[a_idx], B[b_idx]
                    self._exchange_block(i, j, eps_b)
                    self._zz(i, j, 2.0 * eta1 / max(1, len(B)))
                    self._exchange_block(i, j, -eps_b)
        # across: bin0 to all (scaled)
        norm = 1.0 / max(1, len(self.bin0) * max(1, self.n_qubits))
        for i in self.bin0:
            for j in self.wires:
                if i < j:
                    self._zz(i, j, 2.0 * eta2 * norm)

    def _cross_density(self, mu: float) -> None:
        # Use bin0 as aggregator approx; apply ZZ with MI-weighted w_cross
        n = self.n_qubits
        if n < 2 or len(self.bin0) == 0:
            return
        coeff = mu / float(len(self.bin0))
        for i in self.bin0:
            for j in range(n):
                if i < j:
                    self._zz(i, j, 2.0 * coeff * float(self.w_cross[j]))
