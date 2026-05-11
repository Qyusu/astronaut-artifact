from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CITEDSPRefinedV2Ansatz(BaseVQEAnsatz):
    """Chirped Irrep-Tree Doubles Emulator with Shared-Plaquette Angles and Butterfly pFSWAP (CITED-SP) — refined v2.

    Design highlights per layer (fixed L, no adaptive growth during a run):
      - Spin-adapted Givens rotations on a spanning chain (tree) of spatial orbitals with bucket tying
      - Backbone echoed micro-Jastrow (JZZ) around a sparse XY mixer on alternating matchings
      - Disjoint plaquette-echo blocks with shared angles per group (conservative grouping by default)
      - Two-level butterfly FermionicSWAP mixing; parameters can be per-layer or globally shared
      - Chirped schedule: s_l = r^(l-1), with tanh-bounded zeta phases

    Interleaved spin ordering is assumed: wires [2k]=alpha_k, [2k+1]=beta_k.

    Args:
        device: execution device wrapper
        hamiltonian: molecular hamiltonian wrapper (get_* methods only)
        layers: number of layers L; if None, set heuristically from system size
        chirp_r: geometric decay factor r in s_l = r^(l-1); default 0.8
        zeta_cap: soft cap for zeta via tanh; default 0.8
        tree_buckets: number of Givens buckets B; if None, auto in [1,3]
        plaquette_groups: number of shared plaquette groups G; if None, auto in [1,3]
        rho_m: mixer sparsity density in (0,1]; determines how many matching edges are used; default 0.5
        pfswap_mode: 'auto'|'per_layer'|'global'; default 'auto' -> per_layer if N<=14 else global
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        chirp_r: float = 0.8,
        zeta_cap: float = 0.8,
        tree_buckets: Optional[int] = None,
        plaquette_groups: Optional[int] = None,
        rho_m: float = 0.5,
        pfswap_mode: str = "auto",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = max(self.n_qubits // 2, 0)

        # Default layer count (no adaptive growth during a run)
        if layers is None:
            if self.n_spatial <= 2:
                layers = 2
            elif self.n_spatial <= 6:
                layers = 3
            else:
                layers = 4
        self.layers: int = max(int(layers), 0)

        # Hyperparameters
        self.chirp_r: float = float(chirp_r)
        self.zeta_cap: float = float(zeta_cap)
        self.rho_m: float = float(max(min(rho_m, 1.0), 0.0))

        # Auto bucketization for Givens tree
        if tree_buckets is None:
            if self.n_spatial <= 6:
                tree_buckets = 1
            elif self.n_spatial <= 14:
                tree_buckets = 2
            else:
                tree_buckets = 3
        self.tree_buckets: int = int(max(tree_buckets, 0)) if self.n_spatial >= 2 else 0

        # Auto grouping for plaquettes
        # Number of disjoint plaquettes is floor(n_spatial/2) for a given parity choice
        max_plaq_possible = self.n_spatial // 2
        if plaquette_groups is None:
            if self.n_spatial <= 8:
                plaquette_groups = 1
            elif self.n_spatial <= 16:
                plaquette_groups = 2
            else:
                plaquette_groups = 3
        plaquette_groups = int(max(plaquette_groups, 0))
        self.plaquette_groups: int = (
            min(plaquette_groups, max_plaq_possible) if max_plaq_possible > 0 else 0
        )

        # pFSWAP parameter sharing mode
        if pfswap_mode not in {"auto", "per_layer", "global"}:
            pfswap_mode = "auto"
        if pfswap_mode == "auto":
            pfswap_mode = "per_layer" if self.n_qubits <= 14 else "global"
        self.pfswap_mode: str = pfswap_mode

        # Precomputed structures (deterministic)
        self.neighbor_pairs: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(self.n_spatial - 1, 0))
        ]
        # Alternating matchings
        self.match_even: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(0, max(self.n_spatial - 1, 0), 2)
        ]
        self.match_odd: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(1, max(self.n_spatial - 1, 0), 2)
        ]
        # Plaquettes per parity (disjoint) reuse matchings of length-2 blocks
        self.plaq_even: List[Tuple[int, int]] = list(self.match_even)
        self.plaq_odd: List[Tuple[int, int]] = list(self.match_odd)
        # Butterfly levels (two-level)
        self.pfswap_lvl1: List[Tuple[int, int]] = list(self.match_even)
        self.pfswap_lvl2: List[Tuple[int, int]] = list(self.match_odd)

        # Assign tree edges to buckets (round-robin over edges)
        self.tree_bucket_index: List[int] = []
        if self.tree_buckets > 0:
            for e_idx, _ in enumerate(self.neighbor_pairs):
                self.tree_bucket_index.append(e_idx % self.tree_buckets)

        # Determine if mixer is active
        self._mixer_active: bool = len(self.neighbor_pairs) > 0

        # Parameter accounting per layer
        self._num_tree_buckets = self.tree_buckets  # may be 0
        self._num_backbone_zeta = 1 if self.n_spatial >= 1 else 0
        self._num_mixer = 1 if self._mixer_active else 0
        # Shared plaquette groups per layer: each contributes (zeta_g, eta_g)
        # Active if at least one plaquette exists for some parity
        any_plaq = (len(self.plaq_even) + len(self.plaq_odd)) > 0
        self._num_plaq_groups = self.plaquette_groups if any_plaq else 0
        self._num_plaq_group_params = 2 * self._num_plaq_groups
        # pFSWAP parameters
        if self.pfswap_mode == "per_layer":
            self._num_pfswap_layer = 2  # eta1, eta2 per layer
            self._num_pfswap_global = 0
        elif self.pfswap_mode == "global":
            self._num_pfswap_layer = 0
            self._num_pfswap_global = 2
        else:
            self._num_pfswap_layer = 0
            self._num_pfswap_global = 0

        params_per_layer = (
            self._num_tree_buckets
            + self._num_backbone_zeta
            + self._num_mixer
            + self._num_plaq_group_params
            + self._num_pfswap_layer
        )
        self._params_per_layer = params_per_layer
        self.n_params = self.layers * params_per_layer + self._num_pfswap_global

    # --------------- utility: wire helpers ---------------
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    # --------------- utility: primitive blocks ---------------
    def _apply_orbital_rotation(self, a: int, b: int, phi: float) -> None:
        wa, wb, wc, wd = self._alpha(a), self._beta(a), self._alpha(b), self._beta(b)
        if wd < self.n_qubits:
            qml.OrbitalRotation(phi=phi, wires=[wa, wb, wc, wd])

    def _xy(self, i: int, j: int, theta: float) -> None:
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _jzz(self, i: int, j: int, zeta: float) -> None:
        # exp[-i zeta (Z_i Z_j - Z_i - Z_j)/4] = ZZ(zeta/2) * RZ(-zeta/2) on each
        qml.IsingZZ(phi=zeta / 2.0, wires=[i, j])
        qml.RZ(phi=-zeta / 2.0, wires=i)
        qml.RZ(phi=-zeta / 2.0, wires=j)

    def _prepare_hf(self) -> None:
        n_q = self.n_qubits
        if n_q == 0:
            return
        # Prefer active electrons if available
        n_e = int(self.hamiltonian.get_active_electrons())
        if n_e <= 0:
            n_e = int(self.hamiltonian.get_electrons())
        n_e = max(min(n_e, n_q), 0)
        bits = [0] * n_q
        filled = 0
        s = 0
        while filled < n_e and s < self.n_spatial:
            a, b = self._alpha(s), self._beta(s)
            if filled < n_e and a < n_q:
                bits[a] = 1
                filled += 1
            if filled < n_e and b < n_q:
                bits[b] = 1
                filled += 1
            s += 1
        qml.BasisState(state=qml.numpy.array(bits, dtype=int), wires=range(n_q))

    # --------------- main circuit ---------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """CITED-SP refined v2 circuit.

        Args:
            params (qml.numpy.ndarray): flat array of shape (n_params,)
        """
        self._prepare_hf()
        if self.layers == 0 or self._params_per_layer == 0 and self._num_pfswap_global == 0:
            return

        n_spatial = self.n_spatial
        if n_spatial <= 0:
            return

        # If global pFSWAP mode, fetch global etas from the tail once
        eta1_global = None
        eta2_global = None
        if self._num_pfswap_global == 2:
            eta1_global = params[self.layers * self._params_per_layer + 0]
            eta2_global = params[self.layers * self._params_per_layer + 1]

        for layer in range(self.layers):
            base = layer * self._params_per_layer
            idx = base

            # Chirp factor
            s_l = (self.chirp_r ** layer) if self.chirp_r != 1.0 else 1.0

            # 1) Givens tree with bucket tying
            if self._num_tree_buckets > 0:
                # params for buckets
                tree_bucket_params = [params[idx + b] for b in range(self._num_tree_buckets)]
                idx += self._num_tree_buckets
                for e_idx, (a, b) in enumerate(self.neighbor_pairs):
                    bkt = self.tree_bucket_index[e_idx]
                    phi = s_l * tree_bucket_params[bkt]
                    self._apply_orbital_rotation(a=a, b=b, phi=phi)

            # 2) Backbone JZZ echo pre
            zeta_back_eff = 0.0
            if self._num_backbone_zeta == 1:
                zeta_raw = params[idx]
                idx += 1
                # soft-bounded with tanh, scaled by chirp
                zeta_back_eff = s_l * self.zeta_cap * qml.numpy.tanh(zeta_raw / self.zeta_cap)
                for s in range(n_spatial):
                    ai, bi = self._alpha(s), self._beta(s)
                    if bi < self.n_qubits:
                        self._jzz(i=ai, j=bi, zeta=zeta_back_eff)

            # 3) Sparse XY mixer on alternating matching
            if self._num_mixer == 1:
                theta_raw = params[idx]
                idx += 1
                theta_eff = s_l * theta_raw
                matching = self.match_even if (layer % 2 == 0) else self.match_odd
                # select top-k edges (deterministic left-to-right since we avoid weights here)
                k = int(qml.numpy.ceil(self.rho_m * len(matching))) if len(matching) > 0 else 0
                for m_i, (a, b) in enumerate(matching):
                    if m_i >= k:
                        break
                    aa, ab = self._alpha(a), self._beta(a)
                    ba, bb = self._alpha(b), self._beta(b)
                    if ba < self.n_qubits:
                        self._xy(i=aa, j=ba, theta=theta_eff)
                    if bb < self.n_qubits:
                        self._xy(i=ab, j=bb, theta=theta_eff)

            # 4) Backbone JZZ echo post (inverse)
            if self._num_backbone_zeta == 1:
                for s in range(n_spatial):
                    ai, bi = self._alpha(s), self._beta(s)
                    if bi < self.n_qubits:
                        self._jzz(i=ai, j=bi, zeta=-zeta_back_eff)

            # 5) Plaquette echo blocks with shared group angles
            if self._num_plaq_groups > 0:
                # groups: for each group g, we have (zeta_g, eta_g)
                # extract group params now
                zetas_g = []
                etas_g = []
                for g in range(self._num_plaq_groups):
                    z_raw = params[idx]
                    idx += 1
                    e_raw = params[idx]
                    idx += 1
                    z_eff = s_l * self.zeta_cap * qml.numpy.tanh(z_raw / self.zeta_cap)
                    e_eff = s_l * e_raw
                    zetas_g.append(z_eff)
                    etas_g.append(e_eff)
                # choose plaquettes parity alternating across layers
                plaqs = self.plaq_even if (layer % 2 == 0) else self.plaq_odd
                if len(plaqs) > 0:
                    group_count = self._num_plaq_groups
                    for p_idx, (i, j) in enumerate(plaqs):
                        g = p_idx % group_count
                        p_w, q_w = self._alpha(i), self._alpha(j)
                        r_w, s_w = self._beta(i), self._beta(j)
                        if s_w < self.n_qubits:
                            # echo in
                            self._jzz(i=p_w, j=r_w, zeta=zetas_g[g])
                            self._jzz(i=q_w, j=s_w, zeta=zetas_g[g])
                            # XY mixers on spin channels
                            self._xy(i=p_w, j=q_w, theta=etas_g[g])
                            self._xy(i=r_w, j=s_w, theta=etas_g[g])
                            # echo out
                            self._jzz(i=p_w, j=r_w, zeta=-zetas_g[g])
                            self._jzz(i=q_w, j=s_w, zeta=-zetas_g[g])

            # 6) Two-level butterfly pFSWAP mixing
            # per-layer mode uses layer-local params; global mode uses shared ones
            if self._num_pfswap_layer == 2:
                eta1 = params[idx]
                idx += 1
                eta2 = params[idx]
                idx += 1
                eta1_eff = s_l * eta1
                eta2_eff = s_l * eta2
                # level 1
                for a, b in self.pfswap_lvl1:
                    aa, ba = self._alpha(a), self._alpha(b)
                    ab, bb = self._beta(a), self._beta(b)
                    if ba < self.n_qubits:
                        qml.FermionicSWAP(phi=eta1_eff, wires=[aa, ba])
                    if bb < self.n_qubits:
                        qml.FermionicSWAP(phi=eta1_eff, wires=[ab, bb])
                # level 2
                for a, b in self.pfswap_lvl2:
                    aa, ba = self._alpha(a), self._alpha(b)
                    ab, bb = self._beta(a), self._beta(b)
                    if ba < self.n_qubits:
                        qml.FermionicSWAP(phi=eta2_eff, wires=[aa, ba])
                    if bb < self.n_qubits:
                        qml.FermionicSWAP(phi=eta2_eff, wires=[ab, bb])
            elif self._num_pfswap_global == 2 and eta1_global is not None and eta2_global is not None:
                # level 1
                for a, b in self.pfswap_lvl1:
                    aa, ba = self._alpha(a), self._alpha(b)
                    ab, bb = self._beta(a), self._beta(b)
                    if ba < self.n_qubits:
                        qml.FermionicSWAP(phi=eta1_global, wires=[aa, ba])
                    if bb < self.n_qubits:
                        qml.FermionicSWAP(phi=eta1_global, wires=[ab, bb])
                # level 2
                for a, b in self.pfswap_lvl2:
                    aa, ba = self._alpha(a), self._alpha(b)
                    ab, bb = self._beta(a), self._beta(b)
                    if ba < self.n_qubits:
                        qml.FermionicSWAP(phi=eta2_global, wires=[aa, ba])
                    if bb < self.n_qubits:
                        qml.FermionicSWAP(phi=eta2_global, wires=[ab, bb])

        # end circuit
