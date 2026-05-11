from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Optional, Tuple
import math


class EchoSyncADJ(BaseVQEAnsatz):
    """EchoSync‑ADJ: Exact Single‑Echo with Layer‑Synchronized Diagonals and Asymmetric Double‑Jastrow (ES‑LSD‑ADJ).

    Parameter layout (flat vector params):
      - Geminal (per reference pair): [gamma_k, delta_k]  for k in 0..Kref-1
      - Jastrow-pre (shared across layers): [lambda_pre_1..lambda_pre_B]
      - For each layer ell in [0..L-1]:
          * UB over matching M_B^(ell): one angle per spatial pair
          * Upair2 angles: [eta1_ell, zeta1_ell, eta2_ell, zeta2_ell]
          * Ubridge (shared across layers; read once at ell=0): for each CAS orbital P: [Theta_P, Lambda_P]
          * UA over matching M_A^(ell): one angle per spatial pair
          * Jastrow-post (shared across layers): [lambda_post_1..lambda_post_B] (read once after layers or before; here read before loop like pre)

    Circuit per layer ell:
        UB(φ_ell) → UJpre(λ_pre; P_J^(ell)) → Upair2(η_ell, ζ_ell) →
        Ubridge(Θ_P, Λ_P) → UA(θ_ell) → UJpost(λ_post; P_J^(ell))

    Notes:
      - All operations are particle-number conserving and spin-restricted.
      - Identity at zero parameters.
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

        # sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        if self.n_qubits % 2 != 0:
            raise ValueError("EchoSync-ADJ requires an even number of spin orbitals (qubits).")
        self.m_spatial: int = self.n_qubits // 2

        # electrons (prefer active if provided)
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
            if n_so != self.n_qubits:
                # fall back to full space electrons if mismatch
                n_e = int(self.hamiltonian.get_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = n_e
        occ_pairs = max(0, self.n_electrons // 2)

        # RHF reference bitstring (alpha/beta interleaved)
        hf = [0] * self.n_qubits
        for P in range(min(occ_pairs, self.m_spatial)):
            hf[2 * P] = 1
            hf[2 * P + 1] = 1
        self.hf_state = qml.numpy.array(hf, dtype=int)

        # hyperparameters
        self.L = max(1, int(L))
        self.B = max(1, int(jastrow_bins))
        self.k_bridge = max(0, int(k_bridge))
        self.Kref = max(0, int(Kref))
        self.sigma = float(sigma)

        # CAS selection (heuristic if not provided)
        if cas_orbitals is not None and len(cas_orbitals) > 0:
            cas_list = sorted({int(p) for p in cas_orbitals if 0 <= int(p) < self.m_spatial})
        else:
            if cas_size is None:
                target = min(max(occ_pairs + 2, 4), max(1, self.m_spatial // 2))
            else:
                target = min(max(1, int(cas_size)), max(1, self.m_spatial // 2))
            start = max(0, occ_pairs - target // 2)
            end = min(self.m_spatial, start + target)
            start = max(0, end - target)
            cas_list = list(range(start, end))
        self.cas_spatial: List[int] = cas_list
        self.mCAS: int = len(self.cas_spatial)

        # Layer matchings over spatial chain (even/odd bonds)
        def chain_matching(even: bool) -> List[Tuple[int, int]]:
            pairs: List[Tuple[int, int]] = []
            start = 0 if even else 1
            for p in range(start, self.m_spatial - 1, 2):
                pairs.append((p, p + 1))
            return pairs

        self.layer_pairs_A: List[List[Tuple[int, int]]] = []
        self.layer_pairs_B: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            # alternate which sublattice A/B uses
            use_even_for_A = (ell % 2 == 0)
            self.layer_pairs_A.append(chain_matching(even=use_even_for_A))
            self.layer_pairs_B.append(chain_matching(even=not use_even_for_A))

        # CAS shells for Upair2: nearest (shell1) and next-nearest (shell2) within CAS ordering
        cas_sorted = sorted(self.cas_spatial)
        shell1: List[Tuple[int, int]] = []
        shell2: List[Tuple[int, int]] = []
        for i in range(len(cas_sorted) - 1):
            shell1.append((cas_sorted[i], cas_sorted[i + 1]))
        for i in range(len(cas_sorted) - 2):
            shell2.append((cas_sorted[i], cas_sorted[i + 2]))
        self.cas_shell1 = shell1
        self.cas_shell2 = shell2

        # Environment for bridges
        env_spatial = [p for p in range(self.m_spatial) if p not in self.cas_spatial]

        # Bridge neighbors per CAS orbital with normalized heuristic weights
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_spatial:
            candidates = env_spatial if env_spatial else [q for q in range(self.m_spatial) if q != P]
            scored: List[Tuple[int, float]] = []
            for Q in candidates:
                d = abs(P - Q)
                w = 1.0 / (d + 1e-3) + 0.3 * math.exp(-d / max(1e-6, self.sigma))
                scored.append((Q, float(w)))
            scored.sort(key=lambda x: x[1], reverse=True)
            take = min(self.k_bridge, len(scored))
            chosen = scored[:take]
            s = sum(w for _, w in chosen) if take > 0 else 1.0
            normed = [(q, (w / s) if s > 0 else 0.0) for (q, w) in chosen]
            self.bridge_neighbors[P] = normed

        # Jastrow bin edges for integer distances d in [1..max_d]
        max_d = max(1, self.m_spatial - 1)
        step = max_d / float(self.B)
        edges = [int(round(step * (i + 1))) for i in range(self.B)]
        edges = [max(1, min(max_d, e)) for e in edges]
        for i in range(1, len(edges)):
            edges[i] = max(edges[i], edges[i - 1])
        self.j_edges: List[int] = edges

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

        # Geminal reference occupied-virtual pairs near Fermi
        virt_start = occ_pairs
        O_list = list(range(max(0, occ_pairs - self.Kref), occ_pairs))
        V_list = list(range(virt_start, min(self.m_spatial, virt_start + self.Kref)))
        ref_pairs: List[Tuple[int, int]] = []
        for k in range(min(len(O_list), len(V_list))):
            ref_pairs.append((O_list[-1 - k], V_list[k]))
        self.ref_pairs: List[Tuple[int, int]] = ref_pairs

        # parameter counts
        self.n_gem = 2 * len(self.ref_pairs)
        self.n_lambda_pre = self.B
        self.n_phi = sum(len(x) for x in self.layer_pairs_B)
        self.n_pair2 = 4 * self.L
        self.n_bridge = 2 * self.mCAS
        self.n_theta = sum(len(x) for x in self.layer_pairs_A)
        self.n_lambda_post = self.B

        self.n_params = (
            self.n_gem
            + self.n_lambda_pre
            + self.n_phi
            + self.n_pair2
            + self.n_bridge
            + self.n_theta
            + self.n_lambda_post
        )

    # wire helpers
    def _alpha(self, P: int) -> int:
        return 2 * P

    def _beta(self, P: int) -> int:
        return 2 * P + 1

    # primitive blocks
    def _apply_xy_pair(self, P: int, Q: int, angle: float) -> None:
        if P == Q:
            return
        qml.SingleExcitation(phi=angle, wires=[self._alpha(P), self._alpha(Q)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(P), self._beta(Q)])

    def _apply_pairlock(self, P: int, zeta: float) -> None:
        a = self._alpha(P)
        b = self._beta(P)
        qml.RZ(phi=zeta / 2.0, wires=a)
        qml.RZ(phi=zeta / 2.0, wires=b)
        qml.IsingZZ(phi=-zeta / 2.0, wires=[a, b])

    def _apply_nPnQ(self, P: int, Q: int, lam: float) -> None:
        if P == Q:
            return
        for s in (self._alpha(P), self._beta(P)):
            for t in (self._alpha(Q), self._beta(Q)):
                qml.RZ(phi=lam / 2.0, wires=s)
                qml.RZ(phi=lam / 2.0, wires=t)
                qml.IsingZZ(phi=-lam / 2.0, wires=[s, t])

    def _bin_index(self, d: int) -> int:
        for idx, edge in enumerate(self.j_edges):
            if d <= edge:
                return idx
        return self.B - 1

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply ES‑LSD‑ADJ ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector with length n_params.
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
            self._apply_xy_pair(O, V, gamma_k)
            self._apply_nPnQ(O, V, delta_k)

        # Jastrow-pre shared across layers
        lambdas_pre: List[float] = []
        for _ in range(self.B):
            lambdas_pre.append(params[ptr] if ptr < len(params) else 0.0)
            ptr += 1

        # cache bridge params upon first encounter
        bridge_params: Dict[int, Tuple[float, float]] = {}

        # We also read Jastrow-post parameters here (shared across layers)
        # but to follow the declared layout, we place reading after UA in code; for simplicity, read now.
        # However, to match n_params ordering, lambdas_post should be read after UA contributions are counted.
        # We therefore defer the pointer consumption until after looping UB/Upair2/Ubridge/UA per layer when applying gates.
        # To keep the function single-pass, we read here and store values without using them until needed.
        # Consume later at the end by reusing stored list.
        # Instead, we will read them right after finishing UA of all layers, then apply post-Jastrow for each layer.

        # Per-layer: UB → UJpre → Upair2 → Ubridge → UA
        # We first collect UA angles count to ensure pointer aligns with declared order; we will actually apply
        # Jastrow-post after UA in-place per layer, so we must fetch lambdas_post before use.

        # For simplicity and correct ordering, we read per-layer groups and apply immediately, and
        # read lambdas_post before first use (once) when needed.
        lambdas_post: Optional[List[float]] = None

        for ell in range(self.L):
            # UB over M_B^(ell)
            for (P, Q) in self.layer_pairs_B[ell]:
                phi_pq = params[ptr]
                ptr += 1
                self._apply_xy_pair(P, Q, phi_pq)

            # UJpre with synchronized pairs
            for (P, Q) in self.layer_J_pairs[ell]:
                d = abs(P - Q)
                if d == 0:
                    continue
                bidx = self._bin_index(d)
                lam = lambdas_pre[bidx]
                self._apply_nPnQ(P, Q, lam)

            # Upair2 for this layer
            eta1 = params[ptr]
            zeta1 = params[ptr + 1]
            eta2 = params[ptr + 2]
            zeta2 = params[ptr + 3]
            ptr += 4
            for (P, Q) in self.cas_shell1:
                self._apply_xy_pair(P, Q, eta1)
                self._apply_pairlock(P, zeta1)
                self._apply_pairlock(Q, zeta1)
            for (P, Q) in self.cas_shell2:
                self._apply_xy_pair(P, Q, eta2)
                self._apply_pairlock(P, zeta2)
                self._apply_pairlock(Q, zeta2)

            # Ubridge shared across layers: read once
            if ell == 0:
                for P in self.cas_spatial:
                    Theta_P = params[ptr]
                    Lambda_P = params[ptr + 1]
                    ptr += 2
                    bridge_params[P] = (Theta_P, Lambda_P)
            for P in self.cas_spatial:
                Theta_P, Lambda_P = bridge_params.get(P, (0.0, 0.0))
                for (Q, w) in self.bridge_neighbors.get(P, []):
                    if w == 0.0:
                        continue
                    self._apply_xy_pair(P, Q, Theta_P * w)
                    self._apply_nPnQ(P, Q, Lambda_P * w)

            # UA over M_A^(ell)
            for (P, Q) in self.layer_pairs_A[ell]:
                theta_pq = params[ptr]
                ptr += 1
                self._apply_xy_pair(P, Q, theta_pq)

            # UJpost: ensure lambdas_post are read once before first application
            if lambdas_post is None:
                lambdas_post = []
                for _ in range(self.B):
                    lambdas_post.append(params[ptr] if ptr < len(params) else 0.0)
                    ptr += 1
            for (P, Q) in self.layer_J_pairs[ell]:
                d = abs(P - Q)
                if d == 0:
                    continue
                bidx = self._bin_index(d)
                lam = lambdas_post[bidx]
                self._apply_nPnQ(P, Q, lam)

        return
