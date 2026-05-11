from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAGGPEELFinalAnsatz(BaseVQEAnsatz):
    """SAGG-PEEL (final): Spin-Adapted Gaussian + Graph-Jastrow with Pair-Excitation Emulation Layer.

    A compact number-conserving ansatz composed of:
      - C layers of graph-structured spin-summed exchange (Gaussian) evolutions and Z-diagonal graph-Jastrow phases.
      - A terminal Pair-Excitation Emulation Layer (PEEL), either composite (K+Q) or exact fermionic pair rotation.

    Design defaults target strong baseline accuracy while keeping linear scaling in the number of spatial orbitals.

    Args:
        device: Backend device wrapper.
        hamiltonian: MolecularHamiltonian (only documented get_* methods are used).
        layers (int, optional): Number of (Gaussian + Jastrow) layers C. Default 1.
        d_g (int, optional): Even degree for Gaussian exchange graph (open-chain neighbourhood). Default 2.
        d_j (int, optional): Even degree for Jastrow graph (open-chain neighbourhood). Default 2.
        k_pairs (Optional[int], optional): Number of prioritized spatial pairs in the PEEL block. If None, set to
            min(2, max(0, N_spatial-1)). Default None.
        use_exact_pair_layer (bool, optional): If True, use exact fermionic pair rotation via FermionicDoubleExcitation
            per selected pair. If False, use composite K+Q emulation. Default False.
        periodic (bool, optional): If True, graphs wrap around (ring). Default False (open chain).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 1,
        d_g: int = 2,
        d_j: int = 2,
        k_pairs: Optional[int] = None,
        use_exact_pair_layer: bool = False,
        periodic: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Derived sizes
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Hyperparameters (sanitized)
        self.layers: int = max(1, int(layers))
        self.periodic: bool = bool(periodic)

        # Ensure even degrees and clamp to valid range
        self.d_g: int = max(0, int(d_g))
        if self.d_g % 2 == 1:
            self.d_g += 1
        self.d_g = min(self.d_g, max(0, 2 * max(0, self.n_spatial - 1)))

        self.d_j: int = max(0, int(d_j))
        if self.d_j % 2 == 1:
            self.d_j += 1
        self.d_j = min(self.d_j, max(0, 2 * max(0, self.n_spatial - 1)))

        self.use_exact_pair_layer: bool = bool(use_exact_pair_layer)

        if k_pairs is None:
            self.k_pairs: int = min(2, max(0, self.n_spatial - 1))
        else:
            self.k_pairs = max(0, int(k_pairs))
            self.k_pairs = min(self.k_pairs, max(0, self.n_spatial - 1))

        # Precompute graph edges and prioritized pairs over spatial orbitals
        self.sg_edges: List[Tuple[int, int]] = self._gen_open_neighbour_edges(
            n=self.n_spatial, degree=self.d_g, periodic=self.periodic
        )
        self.j_edges: List[Tuple[int, int]] = self._gen_open_neighbour_edges(
            n=self.n_spatial, degree=self.d_j, periodic=self.periodic
        )
        self.pk_pairs: List[Tuple[int, int]] = self._select_pair_edges(self.k_pairs)

        # Total number of trainable parameters
        per_layer = len(self.sg_edges) + len(self.j_edges)
        peel_params = (len(self.pk_pairs)) if self.use_exact_pair_layer else (2 * len(self.pk_pairs))
        self.n_params: int = self.layers * per_layer + peel_params

    # ---------------------- helper: graph construction ----------------------
    @staticmethod
    def _gen_open_neighbour_edges(n: int, degree: int, periodic: bool = False) -> List[Tuple[int, int]]:
        if n <= 1 or degree <= 0:
            return []
        # degree is even; connect up to degree/2 forward neighbors
        max_step = max(1, degree // 2)
        edges: List[Tuple[int, int]] = []
        for p in range(n):
            for s in range(1, max_step + 1):
                q = p + s
                if q < n:
                    edges.append((p, q))
                elif periodic:
                    q_wrap = (p + s) % n
                    if p < q_wrap:
                        edges.append((p, q_wrap))
        # deduplicate
        edges = list(dict.fromkeys((min(a, b), max(a, b)) for a, b in edges))
        return edges

    def _select_pair_edges(self, k: int) -> List[Tuple[int, int]]:
        if k <= 0 or self.n_spatial <= 1:
            return []
        # Prefer nearest-neighbour open-chain pairs for stability
        candidate = self._gen_open_neighbour_edges(self.n_spatial, degree=2, periodic=False)
        return candidate[:k]

    # ---------------------- helper: indexing ----------------------
    @staticmethod
    def _alpha(spatial: int) -> int:
        return 2 * spatial

    @staticmethod
    def _beta(spatial: int) -> int:
        return 2 * spatial + 1

    @staticmethod
    def _path(i: int, j: int) -> List[int]:
        if i <= j:
            return list(range(i, j + 1))
        return list(range(j, i + 1))

    # ---------------------- helper: state prep ----------------------
    def _prepare_hf(self) -> None:
        # Prefer active electron count when available
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))

        # Closed-shell biased initialization; handle odd electron if present
        n_spatial = self.n_spatial
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)

        # Fill paired spatial orbitals first
        n_pairs = min(min(n_alpha, n_beta), n_spatial)
        for p in range(n_pairs):
            a = self._alpha(p)
            b = self._beta(p)
            if a < self.n_qubits:
                occ[a] = 1
            if b < self.n_qubits:
                occ[b] = 1
        # If one extra alpha electron (open-shell), place on next spatial orbital alpha
        if n_alpha > n_beta and n_pairs < n_spatial:
            a = self._alpha(n_pairs)
            if a < self.n_qubits:
                occ[a] = 1

        qml.BasisState(state=occ, wires=range(self.n_qubits))

    # ---------------------- helper: primitive blocks ----------------------
    def _apply_exchange(self, theta: float, p: int, q: int) -> None:
        i_a, j_a = self._alpha(p), self._alpha(q)
        i_b, j_b = self._beta(p), self._beta(q)
        # Spin-summed exchange: two single-excitation evolutions
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(i_a, j_a))
        qml.FermionicSingleExcitation(weight=theta, wires=self._path(i_b, j_b))

    @staticmethod
    def _apply_nn_phase(u: float, i: int, j: int) -> None:
        # Implements exp(-i u n_i n_j) via diagonal gates
        # n_i n_j = 1/4(1 - Z_i - Z_j + Z_i Z_j)
        # -> global phase * RZ_i(-u/2) * RZ_j(-u/2) * IsingZZ(u/2)
        qml.RZ(phi=-u / 2.0, wires=i)
        qml.RZ(phi=-u / 2.0, wires=j)
        qml.IsingZZ(phi=u / 2.0, wires=[i, j])

    def _apply_jastrow_np_nq(self, u: float, p: int, q: int) -> None:
        # spin-summed n_p n_q = sum_{sigma,tau} n_{p sigma} n_{q tau}
        for i in (self._alpha(p), self._beta(p)):
            for j in (self._alpha(q), self._beta(q)):
                self._apply_nn_phase(u, i, j)

    def _apply_Q_phase(self, phi: float, p: int, q: int) -> None:
        # Q_{pq} = 1/4( n_{pα}n_{pβ} + n_{qα}n_{qβ} - n_{pα}n_{qβ} - n_{qα}n_{pβ} )
        pa, pb = self._alpha(p), self._beta(p)
        qa, qb = self._alpha(q), self._beta(q)
        # Each term: exp(-i phi * (s/4) n_i n_j)
        s_terms = [
            (+1.0, pa, pb),
            (+1.0, qa, qb),
            (-1.0, pa, qb),
            (-1.0, qa, pb),
        ]
        for s, i, j in s_terms:
            self._apply_nn_phase(phi * s / 4.0, i, j)

    def _apply_exact_pair_rotation(self, eta: float, p: int, q: int) -> None:
        # Exact seniority-conserving pair rotation via double excitation between spatial orbitals p and q.
        # Wires are contiguous pairs [2p,2p+1] and [2q,2q+1] under (alpha,beta) mapping.
        wires1 = [min(self._alpha(p), self._beta(p)), max(self._alpha(p), self._beta(p))]
        wires2 = [min(self._alpha(q), self._beta(q)), max(self._alpha(q), self._beta(q))]
        qml.FermionicDoubleExcitation(weight=eta, wires1=wires1, wires2=wires2)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGG-PEEL circuit.

        Args:
            params (qml.numpy.ndarray): Parameters to be optimized, shape (n_params,).
                Note: params is updated externally; index into it but do not reassign it.
        """
        # 1) Prepare reference HF state
        self._prepare_hf()

        # 2) Layered Gaussian + Jastrow blocks
        idx = 0
        for _ in range(self.layers):
            # Gaussian (exchange) block over S_G
            for (p, q) in self.sg_edges:
                theta = params[idx]
                idx += 1
                self._apply_exchange(theta=theta, p=p, q=q)
            # Jastrow (density-density) block over E_J
            for (p, q) in self.j_edges:
                u = params[idx]
                idx += 1
                self._apply_jastrow_np_nq(u=u, p=p, q=q)

        # 3) Pair-Excitation Emulation Layer (PEEL): composite or exact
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
        # No measurements here; expectation evaluation handled externally.
