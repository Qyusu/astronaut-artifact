from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGELRJAnsatz(BaseVQEAnsatz):
    """SAGE-LRJ: Spin-Adapted Gaussian + Low-Rank Graph-Jastrow with Compact PEEL.

    - Layers of spin-adapted Gaussian exchange with per-orbital Z fields.
    - Low-rank spin-summed Jastrow factors using fixed orthonormal modes (hardware-efficient ZZ compilation).
    - Optional residual graph Jastrow on a sparse edge set.
    - Compact PEEL (pair-excitation emulation) as terminal block: composite K+Q by default, optional exact pair rotation.

    Defaults are chosen for strong accuracy with linear scaling in spatial orbitals.

    Args:
        device: Backend device wrapper.
        hamiltonian: MolecularHamiltonian. Only get_* methods are used.
        layers (int, optional): Number of (G+LRJ+resJ) blocks. Default 1.
        d_g (int, optional): Even degree for exchange (Gaussian) graph. Default 2 (nearest neighbour).
        d_res (int, optional): Even degree for residual Jastrow graph. Default 2.
        rank_r (int, optional): Low-rank Jastrow rank R. Default 2.
        k_pairs (Optional[int], optional): Number of prioritized PEEL pairs. If None, set to min(2, max(0, N_spatial-1)).
        use_exact_pair_layer (bool, optional): If True, use exact FermionicDoubleExcitation in PEEL. Else composite K+Q. Default False.
        periodic (bool, optional): If True, ring topology for graphs. Default False.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 1,
        d_g: int = 2,
        d_res: int = 2,
        rank_r: int = 2,
        k_pairs: Optional[int] = None,
        use_exact_pair_layer: bool = False,
        periodic: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Hyperparameters (sanitized)
        self.layers: int = max(1, int(layers))
        self.periodic: bool = bool(periodic)

        self.d_g: int = max(0, int(d_g))
        if self.d_g % 2 == 1:
            self.d_g += 1
        self.d_g = min(self.d_g, max(0, 2 * max(0, self.n_spatial - 1)))

        self.d_res: int = max(0, int(d_res))
        if self.d_res % 2 == 1:
            self.d_res += 1
        self.d_res = min(self.d_res, max(0, 2 * max(0, self.n_spatial - 1)))

        self.rank_r: int = max(1, int(rank_r))
        self.use_exact_pair_layer: bool = bool(use_exact_pair_layer)

        if k_pairs is None:
            k_auto_cap = min(8, max(0, self.n_spatial // 4))
            default_k = min(2, max(0, self.n_spatial - 1))
            self.k_pairs: int = min(default_k, k_auto_cap)
        else:
            self.k_pairs = max(0, int(k_pairs))
            self.k_pairs = min(self.k_pairs, max(0, self.n_spatial - 1))

        # Graphs
        self.sg_edges: List[Tuple[int, int]] = self._gen_open_neighbour_edges(
            n=self.n_spatial, degree=self.d_g, periodic=self.periodic
        )
        self.res_edges: List[Tuple[int, int]] = self._gen_open_neighbour_edges(
            n=self.n_spatial, degree=self.d_res, periodic=self.periodic
        )
        self.pk_pairs: List[Tuple[int, int]] = self._select_pair_edges(self.k_pairs)

        # Fixed low-rank factors (orthonormal-like DCT basis for robustness)
        self.lr_factors: List[List[float]] = self._default_lr_factors(self.rank_r, self.n_spatial)

        # Parameter count
        per_layer = len(self.sg_edges) + self.n_spatial + self.rank_r + len(self.res_edges)
        peel_params = (len(self.pk_pairs)) if self.use_exact_pair_layer else (2 * len(self.pk_pairs))
        self.n_params: int = self.layers * per_layer + peel_params

    # ---------------------- helpers: graphs and selections ----------------------
    @staticmethod
    def _gen_open_neighbour_edges(n: int, degree: int, periodic: bool = False) -> List[Tuple[int, int]]:
        if n <= 1 or degree <= 0:
            return []
        step_max = max(1, degree // 2)
        edges: List[Tuple[int, int]] = []
        for p in range(n):
            for s in range(1, step_max + 1):
                q = p + s
                if q < n:
                    edges.append((p, q))
                elif periodic:
                    q_wrap = (p + s) % n
                    if p < q_wrap:
                        edges.append((p, q_wrap))
        # deduplicate and sort
        edges = list(dict.fromkeys((min(a, b), max(a, b)) for a, b in edges))
        return edges

    def _select_pair_edges(self, k: int) -> List[Tuple[int, int]]:
        if k <= 0 or self.n_spatial <= 1:
            return []
        base = self._gen_open_neighbour_edges(self.n_spatial, degree=2, periodic=False)
        return base[:k]

    @staticmethod
    def _default_lr_factors(R: int, n: int) -> List[List[float]]:
        # DCT-II like modes, normalized
        import math

        factors: List[List[float]] = []
        for r in range(R):
            vec: List[float] = []
            for p in range(n):
                if r == 0:
                    val = 1.0
                else:
                    val = math.cos(math.pi * (p + 0.5) * r / float(n))
                vec.append(val)
            # normalize
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vec = [v / norm for v in vec]
            factors.append(vec)
        return factors

    # ---------------------- helpers: indexing and HF prep ----------------------
    @staticmethod
    def _alpha(spatial: int) -> int:
        return 2 * spatial

    @staticmethod
    def _beta(spatial: int) -> int:
        return 2 * spatial + 1

    @staticmethod
    def _path(i: int, j: int) -> List[int]:
        a, b = (i, j) if i <= j else (j, i)
        return list(range(a, b + 1))

    def _prepare_hf(self) -> None:
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))

        n_spatial = self.n_spatial
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2

        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        n_pairs = min(min(n_alpha, n_beta), n_spatial)
        for p in range(n_pairs):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.n_qubits:
                occ[a] = 1
            if b < self.n_qubits:
                occ[b] = 1
        if n_alpha > n_beta and n_pairs < n_spatial:
            a = self._alpha(n_pairs)
            if a < self.n_qubits:
                occ[a] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    # ---------------------- primitive blocks ----------------------
    def _apply_exchange(self, theta: float, p: int, q: int) -> None:
        i_a, j_a = self._alpha(p), self._alpha(q)
        i_b, j_b = self._beta(p), self._beta(q)
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(i_a, j_a))
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(i_b, j_b))

    @staticmethod
    def _apply_nn_phase(u: float, i: int, j: int) -> None:
        qml.RZ(phi=-u / 2.0, wires=i)
        qml.RZ(phi=-u / 2.0, wires=j)
        qml.IsingZZ(phi=u / 2.0, wires=[i, j])

    def _apply_np_nq(self, u: float, p: int, q: int) -> None:
        for i in (self._alpha(p), self._beta(p)):
            for j in (self._alpha(q), self._beta(q)):
                self._apply_nn_phase(u, i, j)

    def _apply_Q_phase(self, phi: float, p: int, q: int) -> None:
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        for s, i, j in (
            (+1.0, pa, pb),
            (+1.0, qa, qb),
            (-1.0, pa, qb),
            (-1.0, qa, pb),
        ):
            self._apply_nn_phase(phi * s / 4.0, i, j)

    def _apply_exact_pair_rotation(self, eta: float, p: int, q: int) -> None:
        wires1 = [min(self._alpha(p), self._beta(p)), max(self._alpha(p), self._beta(p))]
        wires2 = [min(self._alpha(q), self._beta(q)), max(self._alpha(q), self._beta(q))]
        qml.FermionicDoubleExcitation(weight=eta, wires1=wires1, wires2=wires2)

    def _apply_local_field(self, lam: float, p: int) -> None:
        # exp(-i lam (Z_{pa}+Z_{pb})/2) up to global: RZ(-lam) on each spin
        pa, pb = self._alpha(p), self._beta(p)
        qml.RZ(phi=-lam, wires=pa)
        qml.RZ(phi=-lam, wires=pb)

    def _apply_lr_factor(self, a_r: float, coeffs: List[float]) -> None:
        # Implements exp(-i a (sum_p c_p n_p)^2) with spin-summed n_p.
        # One-body contributions: sum_p a c_p^2 (n_{pa}+n_{pb})
        # On-site pair: 2 a c_p^2 n_{pa} n_{pb}
        # Cross: 2 a c_p c_q n_p n_q for p<q
        # One-body terms
        for p, c_p in enumerate(coeffs):
            b_p = a_r * (c_p * c_p)
            # n_{pa} and n_{pb}: RZ(-b_p) each (global phase ignored)
            i, j = self._alpha(p), self._beta(p)
            qml.RZ(phi=-b_p, wires=i)
            qml.RZ(phi=-b_p, wires=j)
            # on-site pair term
            self._apply_nn_phase(2.0 * a_r * (c_p * c_p), i, j)
        # cross terms
        n = len(coeffs)
        for p in range(n):
            c_p = coeffs[p]
            if c_p == 0.0:
                continue
            for q in range(p + 1, n):
                c_q = coeffs[q]
                if c_q == 0.0:
                    continue
                u = 2.0 * a_r * c_p * c_q
                self._apply_np_nq(u=u, p=p, q=q)

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SAGE-LRJ circuit.

        Args:
            params (qml.numpy.ndarray): Parameters of shape (n_params,).
        """
        self._prepare_hf()

        idx = 0
        for _ in range(self.layers):
            # Gaussian exchange over sparse graph + local fields
            for (p, q) in self.sg_edges:
                theta = params[idx]
                idx += 1
                self._apply_exchange(theta=theta, p=p, q=q)
            for p in range(self.n_spatial):
                lam = params[idx]
                idx += 1
                self._apply_local_field(lam=lam, p=p)
            # Low-rank Jastrow factors
            for r in range(self.rank_r):
                a_r = params[idx]
                idx += 1
                self._apply_lr_factor(a_r=a_r, coeffs=self.lr_factors[r])
            # Residual sparse Jastrow
            for (p, q) in self.res_edges:
                delta = params[idx]
                idx += 1
                self._apply_np_nq(u=delta, p=p, q=q)

        # Compact PEEL
        for (p, q) in self.pk_pairs:
            if self.use_exact_pair_layer:
                eta = params[idx]
                idx += 1
                self._apply_exact_pair_rotation(eta=eta, p=p, q=q)
            else:
                theta = params[idx]
                phi = params[idx + 1]
                idx += 2
                self._apply_exchange(theta=theta, p=p, q=q)
                self._apply_Q_phase(phi=phi, p=p, q=q)
        # no measurements here
