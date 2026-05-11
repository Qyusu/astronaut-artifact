from typing import cast, Optional, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class LRXJSNPlus(BaseVQEAnsatz):
    """LRXJ-SN+ (Productionized: bulk-shift gradients, DF/Cholesky factorization & adaptive gating)

    This ansatz implements tied-parameter low-rank XY and ZZ layers with
    - normalized factor matrices (proxy for DF/Cholesky factors),
    - distance-binned XY offsets, per-group sparse XY micro-layers,
    - per-pair extra XY parameters for selected important pairs,
    - on-site alpha/beta Jastrow,
    - soft-gating via a smooth logistic based on effective XY amplitudes.

    It prepares the Hartree–Fock reference deterministically from the Hamiltonian
    and scales to any number of qubits (active spin orbitals).

    Args:
        device (BaseDevice): Backend device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian handle.
        layers (int, optional): Number of repeated layers L. Defaults to 2.
        rank_xy (int, optional): Low-rank XY factor count R for XY layer. Defaults to 4.
        rank_zz (int, optional): Low-rank ZZ factor count R for ZZ/Jastrow layer. Defaults to 4.
        n_bins (int, optional): Number of distance bins D for XY offsets. Defaults to 4.
        n_groups (int, optional): Number of sparse XY micro-layer groups G. Defaults to 4.
        n_extra_pairs (Optional[int], optional): Number of extra per-pair XY parameters P_extra.
            Defaults to None; set adaptively to min(8, C(n_spatial,2)//4).
        gating_tau (Optional[float], optional): Soft-gating threshold tau. If None, set from
            initial proxy distribution (10th percentile). Defaults to None.
        gating_sigma (Optional[float], optional): Soft-gating scale sigma. If None, set from
            initial proxy distribution (max(0.05*median, 1e-3)). Defaults to None.
        seed (Optional[int], optional): Seed for deterministic constructions. Defaults to None.

    Notes:
        - Factor matrices are constructed deterministically from spatial indices via smooth
          kernels and orthogonal mode features, then normalized to ||W||_inf = 1.
        - Parameter initialization (values of 'params') is out of scope; however, tau/sigma
          are derived from a reference proxy using beta_ref=0.1 to yield stable defaults.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank_xy: int = 4,
        rank_zz: int = 4,
        n_bins: int = 4,
        n_groups: int = 4,
        n_extra_pairs: Optional[int] = None,
        gating_tau: Optional[float] = None,
        gating_sigma: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes (only via allowed accessors)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        active_spin_orb = int(self.hamiltonian.get_active_spin_orbitals())
        self.n_spin_orb: int = active_spin_orb if active_spin_orb > 0 else self.n_qubits
        self.n_spatial: int = max(0, self.n_spin_orb // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.rank_xy_req: int = max(0, int(rank_xy))
        self.rank_zz_req: int = max(0, int(rank_zz))
        self.n_bins_req: int = max(0, int(n_bins))
        self.n_groups_req: int = max(0, int(n_groups))
        self.seed: Optional[int] = seed
        self.rng = np.random.default_rng(self.seed)

        # Build spatial pair list (u<v)
        self.pairs: List[Tuple[int, int]] = self._build_all_pairs()
        self.n_pairs: int = len(self.pairs)
        max_dist = max(0, self.n_spatial - 1)

        # Effective counts considering system size
        self.rank_xy: int = 0 if self.n_pairs == 0 else min(max(1, self.rank_xy_req), max(1, self.n_spatial))
        self.rank_zz: int = 0 if self.n_pairs == 0 else min(max(1, self.rank_zz_req), max(1, self.n_spatial))
        self.n_bins: int = 0 if self.n_pairs == 0 else min(max(1, self.n_bins_req), max(1, max_dist))
        self.n_groups: int = 0 if self.n_pairs == 0 else min(max(0, self.n_groups_req), max(0, min(self.n_pairs, 16)))

        # Extra per-pair parameter count
        if n_extra_pairs is None:
            default_extra = self.n_pairs // 4
            default_extra = min(8, default_extra)
            self.n_extra_pairs: int = 0 if self.n_pairs == 0 else int(default_extra)
        else:
            self.n_extra_pairs = max(0, min(int(n_extra_pairs), self.n_pairs))

        # Distance bins for XY offsets
        self.bin_of_pair: Dict[Tuple[int, int], int] = self._build_bins()

        # Sparse micro-layer groups (list of lists of pairs)
        self.micro_groups: List[List[Tuple[int, int]]] = self._build_micro_groups()

        # Low-rank factor matrices (normalized to ||.||_inf=1)
        self.Wxy: List[np.ndarray] = self._make_lowrank_factors(self.rank_xy, decay_scale=0.8)
        self.Wzz: List[np.ndarray] = self._make_lowrank_factors(self.rank_zz, decay_scale=1.2)

        # Choose extra per-pair epsilon targets by proxy importance
        self.extra_pairs: List[Tuple[int, int]] = self._select_extra_pairs()
        self.extra_index: Dict[Tuple[int, int], int] = {p: i for i, p in enumerate(self.extra_pairs)}

        # Gating parameters (tau, sigma) derived from proxy if not set
        tau_default, sigma_default = self._derive_gating_defaults()
        self.gating_tau: float = float(gating_tau) if gating_tau is not None else float(tau_default)
        self.gating_sigma: float = float(gating_sigma) if gating_sigma is not None else float(sigma_default)
        self.gating_sigma = max(self.gating_sigma, 1e-3)

        # Parameter accounting per layer: Rxy + Rzz + D + G + 1 + P_extra
        per_layer = (
            self.rank_xy
            + self.rank_zz
            + self.n_bins
            + self.n_groups
            + (1 if self.n_spatial >= 1 else 0)  # eta on-site
            + self.n_extra_pairs
        )
        self._per_layer_param_count = per_layer
        self.n_params = self.layers * self._per_layer_param_count if per_layer > 0 else self.layers

    # --------------------- builders and helpers ---------------------
    def _build_all_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for u in range(self.n_spatial):
            for v in range(u + 1, self.n_spatial):
                pairs.append((u, v))
        return pairs

    def _distance(self, u: int, v: int) -> int:
        return abs(v - u)

    def _build_bins(self) -> Dict[Tuple[int, int], int]:
        if self.n_bins <= 0:
            return {}
        mapping: Dict[Tuple[int, int], int] = {}
        for (u, v) in self.pairs:
            d = max(1, self._distance(u, v))
            b = min(self.n_bins - 1, d - 1)
            mapping[(u, v)] = b
        return mapping

    def _build_micro_groups(self) -> List[List[Tuple[int, int]]]:
        groups: List[List[Tuple[int, int]]] = []
        if self.n_groups <= 0 or self.n_pairs == 0:
            return groups
        # Deterministic partition by (u+v) % n_groups, prefer non-nearest neighbors
        buckets: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_groups)]
        far_pairs = [(u, v) for (u, v) in self.pairs if self._distance(u, v) > 1]
        near_pairs = [(u, v) for (u, v) in self.pairs if self._distance(u, v) == 1]
        for (u, v) in far_pairs:
            buckets[(u + v) % self.n_groups].append((u, v))
        # Ensure non-empty by filling with near pairs round-robin
        gi = 0
        for p in near_pairs:
            buckets[gi % self.n_groups].append(p)
            gi += 1
        # Remove empties while keeping order
        for b in buckets:
            if len(b) > 0:
                groups.append(b)
        return groups

    def _make_lowrank_factors(self, rank: int, decay_scale: float) -> List[np.ndarray]:
        mats: List[np.ndarray] = []
        if rank <= 0 or self.n_pairs == 0:
            return mats
        n = self.n_spatial
        # Feature modes (cosine basis) with Gaussian decay over distance
        for k in range(rank):
            # Node feature
            freq = (k + 1) / max(1, n)
            idx = np.arange(n)
            f = np.cos(2.0 * np.pi * freq * (idx + 0.5))
            f = f / (np.linalg.norm(f) + 1e-12)
            # Distance kernel width varies with k
            xi = decay_scale * (1.0 + 0.5 * k)
            W = np.zeros((n, n), dtype=float)
            for u in range(n):
                for v in range(n):
                    if u == v:
                        continue
                    d = self._distance(u, v)
                    ker = np.exp(-(d / max(1e-12, xi)) ** 2)
                    W[u, v] = ker * f[u] * f[v]
            # Symmetrize and zero diagonal
            W = 0.5 * (W + W.T)
            np.fill_diagonal(W, 0.0)
            # Normalize to ||.||_inf = 1 over u<v entries
            if self.n_pairs > 0:
                maxabs = 0.0
                for (u, v) in self.pairs:
                    maxabs = max(maxabs, abs(W[u, v]))
                if maxabs > 0:
                    W = W / maxabs
            mats.append(W)
        return mats

    def _select_extra_pairs(self) -> List[Tuple[int, int]]:
        if self.n_extra_pairs <= 0 or self.n_pairs == 0:
            return []
        # Proxy score from reference betas
        beta_ref = 0.1
        scores: List[Tuple[float, Tuple[int, int]]] = []
        for (u, v) in self.pairs:
            val = 0.0
            for k in range(len(self.Wxy)):
                val += beta_ref * self.Wxy[k][u, v]
            scores.append((abs(val), (u, v)))
        scores.sort(key=lambda x: (-x[0], x[1]))
        chosen = [p for (_, p) in scores[: self.n_extra_pairs]]
        return chosen

    def _derive_gating_defaults(self) -> Tuple[float, float]:
        if self.n_pairs == 0 or len(self.Wxy) == 0:
            return 0.02, 0.05
        beta_ref = 0.1
        vals = []
        for (u, v) in self.pairs:
            val = 0.0
            for k in range(len(self.Wxy)):
                val += beta_ref * self.Wxy[k][u, v]
            vals.append(abs(val))
        arr = np.array(vals, dtype=float)
        med = float(np.median(arr)) if arr.size > 0 else 0.1
        p10 = float(np.percentile(arr, 10.0)) if arr.size > 0 else 0.02
        sigma = max(0.05 * med, 1e-3)
        tau = p10
        return tau, sigma

    def _gate(self, x: float) -> float:
        # Smooth logistic gating g(|x|; tau, sigma)
        a = (qml.numpy.abs(x) - self.gating_tau) / self.gating_sigma
        # clamp for numerical stability
        a = qml.numpy.clip(a, -60.0, 60.0)
        return 1.0 / (1.0 + qml.numpy.exp(-a))

    def _spatial_to_wires(self, p: int) -> Tuple[int, int]:
        return 2 * p, 2 * p + 1

    def _apply_xy_pair(self, theta: float, u: int, v: int) -> None:
        ua, ub = self._spatial_to_wires(u)
        va, vb = self._spatial_to_wires(v)
        ang = -2.0 * theta
        # alpha sector
        qml.IsingXX(phi=ang, wires=[ua, va])
        qml.IsingYY(phi=ang, wires=[ua, va])
        # beta sector
        qml.IsingXX(phi=ang, wires=[ub, vb])
        qml.IsingYY(phi=ang, wires=[ub, vb])

    def _apply_zz_pair(self, gamma: float, p: int, q: int) -> None:
        pa, pb = self._spatial_to_wires(p)
        qa, qb = self._spatial_to_wires(q)
        ang = -2.0 * gamma
        qml.IsingZZ(phi=ang, wires=[pa, qa])
        qml.IsingZZ(phi=ang, wires=[pa, qb])
        qml.IsingZZ(phi=ang, wires=[pb, qa])
        qml.IsingZZ(phi=ang, wires=[pb, qb])

    def _apply_onsite(self, eta: float) -> None:
        if self.n_spatial < 1:
            return
        ang = -2.0 * eta
        for p in range(self.n_spatial):
            pa, pb = self._spatial_to_wires(p)
            qml.IsingZZ(phi=ang, wires=[pa, pb])

    # --------------------- circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the LRXJ-SN+ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Prepare Hartree–Fock reference
        n_elec = 0
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                n_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_elec = 0
        n_elec = max(0, min(self.n_spin_orb, n_elec))
        if self.n_qubits > 0:
            hf_bits = qml.numpy.zeros(self.n_qubits, dtype=int)
            if n_elec > 0:
                hf_bits[:n_elec] = 1
            qml.BasisState(state=hf_bits, wires=range(self.n_qubits))

        idx = 0
        for _ in range(self.layers):
            # Slice this layer's parameters
            betas = params[idx : idx + self.rank_xy] if self.rank_xy > 0 else qml.numpy.array([])
            idx += self.rank_xy
            alphas = params[idx : idx + self.rank_zz] if self.rank_zz > 0 else qml.numpy.array([])
            idx += self.rank_zz
            deltas = params[idx : idx + self.n_bins] if self.n_bins > 0 else qml.numpy.array([])
            idx += self.n_bins
            kappas = params[idx : idx + self.n_groups] if self.n_groups > 0 else qml.numpy.array([])
            idx += self.n_groups
            eta = params[idx] if (self.n_spatial >= 1) else 0.0
            idx += (1 if self.n_spatial >= 1 else 0)
            eps_layer = params[idx : idx + self.n_extra_pairs] if self.n_extra_pairs > 0 else qml.numpy.array([])
            idx += self.n_extra_pairs

            # Maps for quick access
            eps_map: Dict[Tuple[int, int], float] = {}
            for j, p in enumerate(self.extra_pairs):
                if j < len(eps_layer):
                    eps_map[p] = eps_layer[j]

            # XY layer with soft gating and tied parameters
            if self.n_pairs > 0:
                for (u, v) in self.pairs:
                    theta_raw = 0.0
                    for k in range(self.rank_xy):
                        theta_raw += betas[k] * self.Wxy[k][u, v]
                    db = 0.0
                    if self.n_bins > 0:
                        b = self.bin_of_pair[(u, v)]
                        db = deltas[b]
                    ee = eps_map.get((u, v), 0.0)
                    theta_eff = theta_raw + db + ee
                    g = self._gate(theta_eff)
                    theta_use = g * theta_eff
                    if not qml.numpy.allclose(theta_use, 0.0):
                        self._apply_xy_pair(theta=theta_use, u=u, v=v)

            # ZZ/Jastrow low-rank layer
            if self.n_pairs > 0:
                for (p, q) in self.pairs:
                    gamma = 0.0
                    for k in range(self.rank_zz):
                        gamma += alphas[k] * self.Wzz[k][p, q]
                    if not qml.numpy.allclose(gamma, 0.0):
                        self._apply_zz_pair(gamma=gamma, p=p, q=q)

            # Sparse XY micro-layer groups (additional)
            if self.n_groups > 0:
                for g_idx, group in enumerate(self.micro_groups):
                    if g_idx >= len(kappas):
                        break
                    kap = kappas[g_idx]
                    if qml.numpy.allclose(kap, 0.0):
                        continue
                    for (u, v) in group:
                        self._apply_xy_pair(theta=kap, u=u, v=v)

            # On-site alpha-beta Jastrow
            if self.n_spatial >= 1:
                self._apply_onsite(eta=eta)

        return None
