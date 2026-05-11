from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SCPCAAAnsatz(BaseVQEAnsatz):
    """Sparse Coulomb-Weighted Particle-Conserving Alternating Ansatz (SC-PCAA).

    Structure (per layer ℓ):
      U_Givens^(S_ℓ)(tau_{ℓ,s}) → U_XY_even(β_{ℓ,even}) → U_XY_odd(β_{ℓ,odd}) → U_ZZ(γ_ℓ, {α_{ℓ,e}})
    with α_{ℓ,e} ≈ sum_{r=1..R} u_{ℓ,r} v_{e,r} and w_e (fixed) distance-based weights.

    Key features:
    - Hartree–Fock reference preparation under JW.
    - Initial per-orbital phase block U_rot (RZ per qubit) for robust alignment.
    - Particle-conserving XY mixers via SingleExcitation on even/odd brickwork.
    - Sparse nonlocal fermionic-mode Givens (SingleExcitation with fswap routing) on selected spatial pairs.
    - Diagonal ZZ Jastrow block using identity exp(-i η n_p n_q) = RZ_p(-η/2) RZ_q(-η/2) · ZZ(η/2),
      with factorized parameters α_{ℓ,e} and robust distance-based weights w_e.

    Defaults are chosen to balance accuracy and cost and are independent of qubit count.

    Args:
        device: Backend device (managed by framework).
        hamiltonian: MolecularHamiltonian (accessed via allowed getters only).
        layers: number of alternating layers p.
        zz_range: include ZZ edges with |p-q| ≤ zz_range (O(N) edges). Default 2.
        rank: factorization rank R for α_{ℓ,e} ≈ Σ_r u_{ℓ,r} v_{e,r}. Default 2.
        kappa_s: spatial sparsity factor controlling number of sparse Givens spatial pairs S ≈ round(0.25*kappa_s*ns_spatial). Default 2.0.
        givens_range: maximum spatial distance |i-j| for sparse Givens selection (≥2). Default 3.
        include_rot: include initial per-qubit RZ phases U_rot. Default True.
        alpha_scale: scaling used in tanh normalization of distance scores for ZZ weights. Default 1.0.
        epsilon_profile: profile for per-qubit Z-field coefficients ε_p in U_ZZ linear term; one of {"linear","cosine"}. Default "linear".
        fswap_move_angle: angle used for routing fermionic swaps (π for full swap). Default π.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 4,
        zz_range: int = 2,
        rank: int = 2,
        kappa_s: float = 2.0,
        givens_range: int = 3,
        include_rot: bool = True,
        alpha_scale: float = 1.0,
        epsilon_profile: str = "linear",
        fswap_move_angle: float = 3.141592653589793,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())

        # Hyperparameters (sanitized)
        self.layers: int = max(1, int(layers))
        self.rank: int = max(1, int(rank))
        self.zz_range: int = max(1, int(min(zz_range, max(1, self.n_qubits - 1))))
        self.kappa_s: float = float(max(0.0, kappa_s))
        self.givens_range: int = max(2, int(min(givens_range, max(2, self.n_qubits - 1))))
        self.include_rot: bool = bool(include_rot)
        self.alpha_scale: float = float(max(1e-8, alpha_scale))
        self.epsilon_profile: str = epsilon_profile if epsilon_profile in ("linear", "cosine") else "linear"
        self.fswap_move_angle: float = float(fswap_move_angle)

        # Derived sizes
        self.N: int = self.n_qubits
        self.ns_spatial: int = max(1, self.N // 2)

        # Precompute topology and parameter mapping
        self._build_topology()
        self._index_parameters()

    # ---- Topology helpers ----
    def _edge_list_within_range(self, r: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for d in range(1, r + 1):
            for p in range(0, self.N - d):
                q = p + d
                edges.append((p, q))
        return edges

    def _compute_edge_weights(self, edges: List[Tuple[int, int]]) -> List[float]:
        # Distance-based proxy scores s_e, then robust tanh scaling to (0,1)
        scores = []
        for (p, q) in edges:
            d = abs(q - p)
            s = 1.0 / float(d)
            scores.append(s)
        if len(scores) == 0:
            return []
        # robust scale σ_s ≈ median(scores)
        scores_sorted = sorted(scores)
        med = scores_sorted[len(scores_sorted) // 2]
        if med <= 0.0:
            med = 1.0
        weights = [float(qml.numpy.tanh(self.alpha_scale * (s / med))) for s in scores]
        return weights

    def _spatial_pairs_for_givens(self, max_pairs: int, max_dist: int) -> List[Tuple[int, int]]:
        # Choose spatial pairs with distance ≥ 2 up to givens_range, fill until max_pairs
        pairs: List[Tuple[int, int]] = []
        for d in range(2, max_dist + 1):
            for i in range(0, self.ns_spatial - d):
                j = i + d
                pairs.append((i, j))
                if len(pairs) >= max_pairs:
                    return pairs
        return pairs

    def _build_topology(self) -> None:
        # ZZ edge set across all spin-orbitals within zz_range (O(N))
        self.edges_zz: List[Tuple[int, int]] = self._edge_list_within_range(self.zz_range)
        self.edge_weights: List[float] = self._compute_edge_weights(self.edges_zz)

        # Sparse Givens: select spatial pairs; default count S ≈ round(0.25 * kappa_s * ns_spatial)
        target_spatial = max(1, int(round(0.25 * self.kappa_s * self.ns_spatial)))
        self.givens_spatial_pairs: List[Tuple[int, int]] = self._spatial_pairs_for_givens(
            max_pairs=target_spatial, max_dist=self.givens_range
        )

        # Precompute epsilon profile per qubit for linear Z field in U_ZZ
        if self.N <= 1:
            self.epsilon: List[float] = [0.0] * self.N
        else:
            if self.epsilon_profile == "linear":
                scale = (self.N - 1) / 2.0
                self.epsilon = [((w - scale) / scale) for w in range(self.N)]
            else:  # cosine
                import math

                self.epsilon = [math.cos(2.0 * math.pi * (w / max(1, self.N))) for w in range(self.N)]

    # ---- Parameter indexing ----
    def _index_parameters(self) -> None:
        idx = 0
        self.rot_base: Optional[int] = None
        if self.include_rot:
            self.rot_base = idx
            idx += self.N  # one RZ per qubit

        # Per-layer scalars and u-factors
        self.gamma_idx: List[int] = []
        self.beta_even_idx: List[int] = []
        self.beta_odd_idx: List[int] = []
        self.u_idx: List[List[int]] = []  # [layer][r]
        self.tau_idx: List[List[int]] = []  # sparse Givens per layer over spatial pairs

        for _ in range(self.layers):
            # scalars: gamma, beta_even, beta_odd
            self.gamma_idx.append(idx)
            idx += 1
            self.beta_even_idx.append(idx)
            idx += 1
            self.beta_odd_idx.append(idx)
            idx += 1
            # u-factors
            u_layer: List[int] = []
            for _r in range(self.rank):
                u_layer.append(idx)
                idx += 1
            self.u_idx.append(u_layer)
            # tau for sparse Givens (spatial pairs count)
            tau_layer: List[int] = []
            for _s in range(len(self.givens_spatial_pairs)):
                tau_layer.append(idx)
                idx += 1
            self.tau_idx.append(tau_layer)

        # v-factors: shared across layers, per-edge per-rank
        self.v_idx: Dict[Tuple[int, int], int] = {}
        for r in range(self.rank):
            for e in range(len(self.edges_zz)):
                self.v_idx[(e, r)] = idx
                idx += 1

        self.n_params = idx

    # ---- Routing helper for sparse Givens between non-adjacent qubits ----
    def _fswap_move_and_apply(self, a: int, b: int, angle: float) -> None:
        if a == b:
            return
        # Ensure a < b for a left target
        left, right = (a, b) if a < b else (b, a)
        # Move "right" towards left+1
        for pos in range(right, left + 1, -1):
            qml.FermionicSWAP(phi=self.fswap_move_angle, wires=[pos - 1, pos])
        # Apply Givens (SingleExcitation) on adjacent wires [left, left+1]
        qml.SingleExcitation(phi=angle, wires=[left, left + 1])
        # Undo moves (restore original ordering)
        for pos in range(left + 1, right):
            qml.FermionicSWAP(phi=self.fswap_move_angle, wires=[pos, pos + 1])

    # ---- Circuit ----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SC-PCAA ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
        """
        N = self.N

        # Prepare Hartree–Fock |HF> with active electrons if available, else total electrons
        nelec = self.hamiltonian.get_active_electrons()
        if nelec is None or int(nelec) <= 0:
            nelec = self.hamiltonian.get_electrons()
        nelec = int(nelec)
        nelec = max(0, min(nelec, N))
        if nelec > 0:
            occ = qml.numpy.zeros(N, dtype=int)
            occ[:nelec] = 1
            qml.BasisState(state=occ, wires=range(N))

        # Initial per-qubit phases U_rot
        if self.include_rot and self.rot_base is not None:
            for w in range(N):
                qml.RZ(phi=params[self.rot_base + w], wires=w)

        # Pre-fetch constants
        eps = self.epsilon
        edges = self.edges_zz
        w_e = self.edge_weights

        # Layers
        for L in range(self.layers):
            # 1) Sparse fermionic Givens (selected spatial pairs, expanded to spin pairs)
            if len(self.givens_spatial_pairs) > 0:
                for s_idx, (i_sp, j_sp) in enumerate(self.givens_spatial_pairs):
                    tau = params[self.tau_idx[L][s_idx]]
                    a_alpha = 2 * i_sp
                    b_alpha = 2 * j_sp
                    a_beta = 2 * i_sp + 1
                    b_beta = 2 * j_sp + 1
                    if b_alpha < N:
                        self._fswap_move_and_apply(a=a_alpha, b=b_alpha, angle=tau)
                    if b_beta < N:
                        self._fswap_move_and_apply(a=a_beta, b=b_beta, angle=tau)

            # 2) XY mixer (even pairs)
            beta_even = params[self.beta_even_idx[L]]
            for i in range(0, N - 1, 2):
                qml.SingleExcitation(phi=beta_even, wires=[i, i + 1])

            # 3) XY mixer (odd pairs)
            beta_odd = params[self.beta_odd_idx[L]]
            for i in range(1, N - 1, 2):
                qml.SingleExcitation(phi=beta_odd, wires=[i, i + 1])

            # 4) ZZ block: linear Z field + density-density per edge using factorized parameters
            gamma_L = params[self.gamma_idx[L]]
            # linear field exp(-i gamma Σ ε_p Z_p) = ∏ RZ(2*gamma*ε_p)
            for p in range(N):
                qml.RZ(phi=2.0 * gamma_L * eps[p], wires=p)

            # Factorized α_{L,e}
            uL: List[float] = [params[self.u_idx[L][r]] for r in range(self.rank)]
            for e_idx, (p, q) in enumerate(edges):
                acc = 0.0
                for r in range(self.rank):
                    acc = acc + uL[r] * params[self.v_idx[(e_idx, r)]]
                alpha_eff = w_e[e_idx] * acc
                # Implement exp(-i alpha n_p n_q) via two RZ and one ZZ (global phase ignored)
                qml.RZ(phi=-0.5 * alpha_eff, wires=p)
                qml.RZ(phi=-0.5 * alpha_eff, wires=q)
                qml.IsingZZ(phi=0.5 * alpha_eff, wires=[p, q])
