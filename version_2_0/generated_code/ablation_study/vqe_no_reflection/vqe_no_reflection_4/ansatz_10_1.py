from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EchoSyncESLSD(BaseVQEAnsatz):
    """EchoSync: Exact Single‑Echo with Layer‑Synchronized Diagonals (ES‑LSD).

    Hyperparameters and parameter layout (flat params):
    - For k in [0..Kref-1]: [gamma_k, delta_k] (2*Kref)
    - Jastrow bins: [lambda_1, ..., lambda_B] (B)
    - For each layer ell in [0..L-1]: UB phi over M_B^(ell) pairs (|M_B^(ell)|)
    - For each layer ell in [0..L-1]: Upair2 angles [eta1_ell, zeta1_ell, eta2_ell, zeta2_ell] (4*L)
    - Bridges per CAS orbital P in order cas_spatial: [Theta_P, Lambda_P] (2*mCAS)
    - For each layer ell in [0..L-1]: UA theta over M_A^(ell) pairs (|M_A^(ell)|)

    Circuit ordering per layer ell:
        UB(phi_ell) -> UJ(lambda; P_J^(ell)) -> Upair2(eta_{1,2,ell}, zeta_{1,2,ell}) ->
        Ubridge(Theta_P, Lambda_P) -> UA(theta_ell) -> UJ(lambda; P_J^(ell))

    Initialization:
        - RHF reference |Phi_RHF> prepared via BasisState.
        - CAS window selected around Fermi level; nearest and next-nearest CAS shells.
        - Layer matchings alternate even/odd bonds along spatial chain.
        - Bridges select k_bridge environment neighbors with distance-decay weights, normalized per CAS orbital.
        - Jastrow bins partition chain distances.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        jastrow_bins: int = 3,
        k_bridge: int = 3,
        Kref: int = 2,
        sigma: float = 1.5,
        cas_size: Optional[int] = None,
        cas_orbitals: Optional[List[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.n_qubits
        if n_spin_orb % 2 != 0:
            raise ValueError("ES-LSD requires an even number of spin orbitals.")
        self.m_spatial: int = n_spin_orb // 2

        # electrons and HF state (prefer active space if available)
        try:
            n_e = self.hamiltonian.get_active_electrons()
            n_so = self.hamiltonian.get_active_spin_orbitals()
            if n_so == self.n_qubits:
                pass
        except Exception:
            n_e = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(n_e)
        occ_pairs = max(0, self.n_electrons // 2)

        # RHF bitstring: fill alpha/beta pairs from the lowest spatial orbitals
        hf = [0] * self.n_qubits
        for p in range(min(occ_pairs, self.m_spatial)):
            hf[2 * p] = 1  # alpha
            hf[2 * p + 1] = 1  # beta
        self.hf_state = qml.numpy.array(hf, dtype=int)

        # hyperparameters
        self.L = max(1, int(L))
        self.B = max(1, int(jastrow_bins))
        self.k_bridge = max(0, int(k_bridge))
        self.Kref = max(0, int(Kref))
        self.sigma = float(sigma)

        # CAS selection
        if cas_orbitals is not None:
            cas_list = sorted([int(x) for x in cas_orbitals if 0 <= x < self.m_spatial])
        else:
            if cas_size is None:
                # heuristic CAS: around Fermi, bounded by [1, m//2], prefer >=4 when possible
                target = min(max(occ_pairs + 2, 4), max(1, self.m_spatial // 2))
            else:
                target = int(cas_size)
                target = min(max(1, target), max(1, self.m_spatial // 2))
            start = max(0, occ_pairs - target // 2)
            end = min(self.m_spatial, start + target)
            start = max(0, end - target)
            cas_list = list(range(start, end))
        self.cas_spatial: List[int] = cas_list
        self.mCAS: int = len(self.cas_spatial)

        # layer matchings along spatial chain
        # even bonds: (0,1),(2,3),...; odd bonds: (1,2),(3,4),...
        def pairing(pattern_even: bool) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            start = 0 if pattern_even else 1
            for p in range(start, self.m_spatial - 1, 2):
                pairs.append((p, p + 1))
            return pairs

        self.layer_pairs_A: List[List[Tuple[int, int]]] = []
        self.layer_pairs_B: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            # alternate which matching A/B takes each layer
            use_even_for_A = (ell % 2 == 0)
            self.layer_pairs_A.append(pairing(pattern_even=use_even_for_A))
            self.layer_pairs_B.append(pairing(pattern_even=not use_even_for_A))

        # CAS shells for Upair2 (same for all layers): nearest and next-nearest within CAS window order
        cas_sorted = sorted(self.cas_spatial)
        shell1: List[Tuple[int, int]] = []
        shell2: List[Tuple[int, int]] = []
        for i in range(len(cas_sorted) - 1):
            shell1.append((cas_sorted[i], cas_sorted[i + 1]))
        for i in range(len(cas_sorted) - 2):
            shell2.append((cas_sorted[i], cas_sorted[i + 2]))
        self.cas_shell1 = shell1
        self.cas_shell2 = shell2

        # Environment set for bridges
        env_spatial = [p for p in range(self.m_spatial) if p not in self.cas_spatial]

        # Bridge neighbors and normalized weights per CAS orbital
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_spatial:
            candidates = env_spatial if len(env_spatial) > 0 else [q for q in range(self.m_spatial) if q != P]
            scored: List[Tuple[int, float]] = []
            for Q in candidates:
                d = abs(P - Q)
                # heuristic weight based on index-distance
                w = 1.0 / (abs(d) + 1e-3) + 0.3 * math.exp(-d / max(1e-6, self.sigma))
                scored.append((Q, float(w)))
            scored.sort(key=lambda x: x[1], reverse=True)
            take = min(self.k_bridge, len(scored))
            chosen = scored[:take]
            s = sum(w for _, w in chosen) if take > 0 else 1.0
            normed = [(q, (w / s) if s > 0 else 0.0) for (q, w) in chosen]
            self.bridge_neighbors[P] = normed

        # Jastrow bins by spatial distance (1..max_d). Uniform bins
        max_d = max(1, self.m_spatial - 1)
        # edges: [1..max_d] split into B bins as integers
        # map distance d>=1 to bin index in [0..B-1]
        self.j_edges: List[int] = []  # upper edge (inclusive) per bin except last which is max_d
        # create approximately equal-size integer bins
        step = max_d / float(self.B)
        edges = [int(round(step * (i + 1))) for i in range(self.B)]
        # ensure nondecreasing and at least 1
        edges = [max(1, min(max_d, e)) for e in edges]
        for i in range(1, len(edges)):
            edges[i] = max(edges[i], edges[i - 1])
        self.j_edges = edges

        # Layer-synchronized Jastrow pair sets P_J^(ell)
        self.layer_J_pairs: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            S = set()
            for (p, q) in self.layer_pairs_A[ell]:
                S.add((min(p, q), max(p, q)))
            for (p, q) in self.layer_pairs_B[ell]:
                S.add((min(p, q), max(p, q)))
            for (p, q) in self.cas_shell1:
                S.add((min(p, q), max(p, q)))
            for (p, q) in self.cas_shell2:
                S.add((min(p, q), max(p, q)))
            self.layer_J_pairs.append(sorted(list(S)))

        # Geminal reference pairs: top Kref occupied-virtual spatial pairs near Fermi
        virt_start = occ_pairs
        O_list = list(range(max(0, occ_pairs - self.Kref), occ_pairs))
        V_list = list(range(virt_start, min(self.m_spatial, virt_start + self.Kref)))
        ref_pairs: List[Tuple[int, int]] = []
        for k in range(min(len(O_list), len(V_list))):
            ref_pairs.append((O_list[-1 - k], V_list[k]))
        self.ref_pairs: List[Tuple[int, int]] = ref_pairs

        # parameter counts
        self.n_gem = 2 * len(self.ref_pairs)
        self.n_lambda = self.B
        self.n_phi = sum(len(x) for x in self.layer_pairs_B)  # UB
        self.n_pair2 = 4 * self.L
        self.n_bridge = 2 * self.mCAS
        self.n_theta = sum(len(x) for x in self.layer_pairs_A)  # UA

        self.n_params = (
            self.n_gem
            + self.n_lambda
            + self.n_phi
            + self.n_pair2
            + self.n_bridge
            + self.n_theta
        )

    def _alpha(self, P: int) -> int:
        return 2 * P

    def _beta(self, P: int) -> int:
        return 2 * P + 1

    def _apply_xy_pair(self, P: int, Q: int, angle: float) -> None:
        # spin-restricted XY (SingleExcitation) on alpha and beta
        if P == Q:
            return
        qml.SingleExcitation(phi=angle, wires=[self._alpha(P), self._alpha(Q)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(P), self._beta(Q)])

    def _apply_pairlock(self, P: int, zeta: float) -> None:
        # e^{i zeta n_Pa n_Pb} = RZ(Pa, zeta/2) RZ(Pb, zeta/2) IsingZZ(Pa,Pb, -zeta/2) up to global phase
        a = self._alpha(P)
        b = self._beta(P)
        qml.RZ(phi=zeta / 2.0, wires=a)
        qml.RZ(phi=zeta / 2.0, wires=b)
        qml.IsingZZ(phi=-zeta / 2.0, wires=[a, b])

    def _apply_nPnQ(self, P: int, Q: int, lam: float) -> None:
        if P == Q:
            # n_P n_P diagonal only contributes local phases; skip to keep minimal
            return
        for s in (self._alpha(P), self._beta(P)):
            for t in (self._alpha(Q), self._beta(Q)):
                qml.RZ(phi=lam / 2.0, wires=s)
                qml.RZ(phi=lam / 2.0, wires=t)
                qml.IsingZZ(phi=-lam / 2.0, wires=[s, t])

    def _bin_index(self, d: int) -> int:
        # distance d>=1 to bin 0..B-1
        for idx, edge in enumerate(self.j_edges):
            if d <= edge:
                return idx
        return self.B - 1

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define ES-LSD ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Prepare RHF reference
        qml.BasisState(state=self.hf_state, wires=list(range(self.n_qubits)))

        ptr = 0
        # Geminal seed
        for (O, V) in self.ref_pairs:
            if ptr + 1 >= len(params):
                break
            gamma_k = params[ptr]
            delta_k = params[ptr + 1]
            ptr += 2
            # XY on O<->V (alpha and beta)
            self._apply_xy_pair(O, V, gamma_k)
            # diagonal n_O n_V
            self._apply_nPnQ(O, V, delta_k)

        # Shared Jastrow bins (layer-synchronized pairs select where to apply)
        lambdas: List[object] = []
        for b in range(self.B):
            if ptr >= len(params):
                lambdas.append(0.0)
            else:
                lambdas.append(params[ptr])
                ptr += 1

        # Per-layer UB, UJ, Upair2, Ubridge, UA, UJ
        # UB(phi)
        for ell in range(self.L):
            # UB over M_B^(ell)
            for (P, Q) in self.layer_pairs_B[ell]:
                phi_pq = params[ptr]
                ptr += 1
                self._apply_xy_pair(P, Q, phi_pq)

            # UJ(lambda; P_J^(ell))
            for (P, Q) in self.layer_J_pairs[ell]:
                d = abs(P - Q)
                if d == 0:
                    continue
                bidx = self._bin_index(d)
                lam = lambdas[bidx]
                if not qml.math.allclose(lam, 0.0):
                    self._apply_nPnQ(P, Q, lam)  # type: ignore[arg-type]

            # Upair2 per layer
            eta1 = params[ptr]
            zeta1 = params[ptr + 1]
            eta2 = params[ptr + 2]
            zeta2 = params[ptr + 3]
            ptr += 4
            for (P, Q) in self.cas_shell1:
                self._apply_xy_pair(P, Q, eta1)
                # pair-lock on both endpoints
                self._apply_pairlock(P, zeta1)
                self._apply_pairlock(Q, zeta1)
            for (P, Q) in self.cas_shell2:
                self._apply_xy_pair(P, Q, eta2)
                self._apply_pairlock(P, zeta2)
                self._apply_pairlock(Q, zeta2)

            # Ubridge (shared across layers)
            # read bridge parameters once (first layer), then reuse cached values for subsequent layers
            if ell == 0:
                # store for reuse within this call
                bridge_params: Dict[int, Tuple[object, object]] = {}
                for P in self.cas_spatial:
                    Theta_P = params[ptr]
                    Lambda_P = params[ptr + 1]
                    ptr += 2
                    bridge_params[P] = (Theta_P, Lambda_P)
                self._bridge_params_cached = bridge_params  # type: ignore[attr-defined]
            else:
                bridge_params = getattr(self, "_bridge_params_cached")  # type: ignore[attr-defined]

            for P in self.cas_spatial:
                Theta_P, Lambda_P = bridge_params[P]
                for (Q, w) in self.bridge_neighbors.get(P, []):
                    if w == 0.0:
                        continue
                    self._apply_xy_pair(P, Q, Theta_P * w)  # type: ignore[operator]
                    self._apply_nPnQ(P, Q, Lambda_P * w)  # type: ignore[operator]

            # UA(theta)
            for (P, Q) in self.layer_pairs_A[ell]:
                theta_pq = params[ptr]
                ptr += 1
                self._apply_xy_pair(P, Q, theta_pq)

            # UJ(lambda; P_J^(ell)) again
            for (P, Q) in self.layer_J_pairs[ell]:
                d = abs(P - Q)
                if d == 0:
                    continue
                bidx = self._bin_index(d)
                lam = lambdas[bidx]
                if not qml.math.allclose(lam, 0.0):
                    self._apply_nPnQ(P, Q, lam)  # type: ignore[arg-type]

        # End of ansatz (no measurements here)
        return
