from typing import cast, Dict, List, Optional, Sequence, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IPiPXYSP(BaseVQEAnsatz):
    """Identity-Preserving Interleaved Paired-XY with Smooth Per-Orbital Profiles and Trainable Geminal Seed (IP-iPXY-SP).

    - Echoed exchange blocks (UB/UA) with identity-preserving fermionic SWAP permutations.
    - Shared Jastrow with BJ distance bins (tied across layers and echoes).
    - Interleaved CAS paired-XY immediately after Jastrow: angles scaled by per-layer, per-orbital nonnegative
      profile kappa_P^(ell) and sqrt of normalized weights.
    - Per-orbital weighted CAS–environment bridges (XY + density) with smooth weights.
    - Trainable geminal seed over Kref occupied–virtual pairs.

    All operations conserve N and Sz (spin-restricted) and the circuit adapts to any number of qubits.

    Args:
        device: qxmt device wrapper
        hamiltonian: MolecularHamiltonian (only allowed getters are used)
        L: number of macro-layers (default 3)
        BJ: number of Jastrow distance bins (default 3)
        Kref: number of geminal occupied→virtual pairs (default 2)
        kbridge: number of environment neighbors per CAS orbital for bridges (default 3)
        pair_shells: number of CAS shells for paired-XY composite (default 2)
        n_cas: explicit CAS size in spatial orbitals; if None, auto-select
        use_active_space: prefer active-space sizes if available (default True)
        kappa_scale: positive scale multiplying softplus for kappa to keep small defaults (default 0.1)
        layer_scalers_A: optional per-layer scalers for UA angles (not trainable), default all-ones
        layer_scalers_B: optional per-layer scalers for UB angles (not trainable), default all-ones
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        Kref: int = 2,
        kbridge: int = 3,
        pair_shells: int = 2,
        n_cas: Optional[int] = None,
        use_active_space: bool = True,
        kappa_scale: float = 0.1,
        layer_scalers_A: Optional[Sequence[float]] = None,
        layer_scalers_B: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.m_spatial: int = max(0, self.n_qubits // 2)

        # Electron counts and active-space queries (allowed getters only)
        n_el_total: int = int(self.hamiltonian.get_electrons())
        n_el_active: int = int(self.hamiltonian.get_active_electrons())
        n_orb_active: int = int(self.hamiltonian.get_active_orbitals())
        nelec = n_el_active if (use_active_space and n_el_active > 0) else n_el_total
        self.nelec: int = max(0, nelec)
        self.n_occ_spatial: int = min(self.m_spatial, self.nelec // 2)

        # Auto CAS selection (spatial orbitals)
        if n_cas is not None:
            mCAS = max(1, min(int(n_cas), self.m_spatial))
        elif use_active_space and n_orb_active > 0:
            mCAS = max(1, min(int(n_orb_active), self.m_spatial))
        else:
            if self.m_spatial <= 4:
                mCAS = max(1, self.m_spatial)
            else:
                cap = max(2, self.m_spatial // 2)
                # center near HOMO-LUMO; ensure at least 4 when possible
                proposal = max(4, min(cap, self.n_occ_spatial + 1))
                mCAS = max(2, min(proposal, cap))
        self.mCAS: int = mCAS

        # CAS window around HOMO-LUMO
        start = 0
        if self.m_spatial > 0:
            start = max(0, min(self.m_spatial - self.mCAS, self.n_occ_spatial - self.mCAS // 2))
        self.cas: List[int] = list(range(start, min(self.m_spatial, start + self.mCAS)))
        self.env: List[int] = [p for p in range(self.m_spatial) if p not in self.cas]

        # Geminal reference occupied->virtual pairs (HOMO-k, LUMO+k)
        self.Kref: int = max(0, int(Kref))
        pairs: List[Tuple[int, int]] = []
        for k in range(self.Kref):
            o = self.n_occ_spatial - 1 - k
            v = self.n_occ_spatial + k
            if 0 <= o < self.m_spatial and 0 <= v < self.m_spatial:
                pairs.append((o, v))
        self.gem_pairs: List[Tuple[int, int]] = pairs
        self.Kref = len(self.gem_pairs)

        # Weight model and neighbor sets
        self.kbridge: int = max(0, int(kbridge))
        beta = 0.5
        sigma = 1.5

        def raw_weight(P: int, Q: int) -> float:
            if P == Q:
                return 0.0
            d = abs(P - Q)
            return 1.0 / float(d) + beta * qml.numpy.exp(-float(d) / sigma)

        # Normalized weights within CAS (for shells)
        self.cas_weights: Dict[int, Dict[int, float]] = {}
        for P in self.cas:
            raws = {Q: raw_weight(P, Q) for Q in self.cas if Q != P}
            s = sum(raws.values())
            self.cas_weights[P] = {Q: (w / s if s > 0 else 0.0) for Q, w in raws.items()}

        # Bridge neighbors (env) and normalized weights per CAS orbital
        self.bridge_neighbors: Dict[int, List[int]] = {}
        self.bridge_weights: Dict[int, List[float]] = {}
        for P in self.cas:
            if not self.env or self.kbridge == 0:
                self.bridge_neighbors[P] = []
                self.bridge_weights[P] = []
                continue
            ranked_env = sorted(self.env, key=lambda Q: -raw_weight(P, Q))
            sel = ranked_env[: min(self.kbridge, len(ranked_env))]
            rws = [raw_weight(P, Q) for Q in sel]
            s = sum(rws)
            w_norm = [rw / s for rw in rws] if s > 0 else [0.0 for _ in rws]
            self.bridge_neighbors[P] = sel
            self.bridge_weights[P] = w_norm

        # Layer permutation shifts (identity-preserving reach)
        self.L: int = max(0, int(L))
        if self.m_spatial > 0:
            self.A_shifts: List[int] = [int(ell % self.m_spatial) for ell in range(self.L)]
            self.B_shifts: List[int] = [int((2 * ell + 1) % self.m_spatial) for ell in range(self.L)]
        else:
            self.A_shifts = [0 for _ in range(self.L)]
            self.B_shifts = [0 for _ in range(self.L)]

        # Jastrow bins
        self.BJ: int = max(1, int(BJ))

        # Paired-XY shells
        self.pair_shells: int = max(0, int(pair_shells))

        # Kappa profile scale (keeps softplus small near zero)
        self.kappa_scale: float = float(kappa_scale) if kappa_scale > 0 else 0.1

        # Optional non-trainable per-layer scalers for exchange blocks
        self.layer_scalers_A: List[float] = (
            list(layer_scalers_A) if layer_scalers_A is not None else [1.0 for _ in range(self.L)]
        )
        self.layer_scalers_B: List[float] = (
            list(layer_scalers_B) if layer_scalers_B is not None else [1.0 for _ in range(self.L)]
        )
        if len(self.layer_scalers_A) < self.L:
            self.layer_scalers_A = self.layer_scalers_A + [1.0] * (self.L - len(self.layer_scalers_A))
        if len(self.layer_scalers_B) < self.L:
            self.layer_scalers_B = self.layer_scalers_B + [1.0] * (self.L - len(self.layer_scalers_B))

        # Parameter counting
        even_pairs = self.m_spatial // 2
        odd_pairs = max(0, (self.m_spatial - 1) // 2)
        exch_pairs_per_block = even_pairs + odd_pairs
        exch_pairs_per_layer = 2 * exch_pairs_per_block  # UB + UA
        n_exch_total = self.L * exch_pairs_per_layer

        n_jastrow = self.BJ
        n_pair_shell_globals = 2 * self.pair_shells  # (eta_s, zeta_s)
        n_kappa = self.L * len(self.cas)  # per layer per CAS orbital
        n_bridges = 2 * len(self.cas)  # (gamma_P, delta_P)
        n_gem = 2 * self.Kref

        self.n_params = int(n_exch_total + n_jastrow + n_pair_shell_globals + n_kappa + n_bridges + n_gem)

    # ----------------------------- wire helpers -----------------------------------
    def _up(self, P: int) -> int:
        return 2 * P

    def _dn(self, P: int) -> int:
        return 2 * P + 1

    # ----------------------------- primitives -------------------------------------
    def _xy_spin_restricted(self, P: int, Q: int, angle) -> None:
        # Use IsingXY with phi = -2*angle to implement exp(-i*angle/2*(XX+YY))
        phi = -2.0 * angle
        qml.IsingXY(phi=phi, wires=[self._up(P), self._up(Q)])
        qml.IsingXY(phi=phi, wires=[self._dn(P), self._dn(Q)])

    def _pair_lock_phase(self, P: int, coeff) -> None:
        # exp(i * coeff * n_up n_dn) via single-Z and ZZ terms
        qml.RZ(phi=coeff / 2.0, wires=self._up(P))
        qml.RZ(phi=coeff / 2.0, wires=self._dn(P))
        qml.IsingZZ(phi=-coeff / 2.0, wires=[self._up(P), self._dn(P)])

    def _density_density_phase(self, P: int, Q: int, lam) -> None:
        # exp(i lam n_P n_Q) with spin-summed expansion
        for w in [self._up(P), self._dn(P), self._up(Q), self._dn(Q)]:
            qml.RZ(phi=lam / 2.0, wires=w)
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._up(P), self._up(Q)])
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._up(P), self._dn(Q)])
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn(P), self._up(Q)])
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn(P), self._dn(Q)])

    def _fswap_spatial(self, P: int, Q: int) -> None:
        qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._up(P), self._up(Q)])
        qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._dn(P), self._dn(Q)])

    def _perm_swaps_for_shift(self, shift: int) -> List[Tuple[int, int]]:
        swaps: List[Tuple[int, int]] = []
        if self.m_spatial <= 1:
            return swaps
        s = int(shift % self.m_spatial)
        for _ in range(s):
            for i in range(self.m_spatial - 1, 0, -1):
                swaps.append((i - 1, i))
        return swaps

    def _apply_perm(self, swaps: List[Tuple[int, int]]) -> None:
        for a, b in swaps:
            self._fswap_spatial(a, b)

    def _apply_inv_perm(self, swaps: List[Tuple[int, int]]) -> None:
        for a, b in reversed(swaps):
            self._fswap_spatial(a, b)

    # ----------------------------- circuit ----------------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the IP-iPXY-SP ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized (shape: (n_params,))
        """
        m = self.m_spatial
        # RHF reference (paired electrons in lowest spatial orbitals)
        for P in range(self.n_occ_spatial):
            qml.PauliX(wires=self._up(P))
            qml.PauliX(wires=self._dn(P))

        # Parameter stream
        idx = 0

        # Geminal seed parameters
        gem_gammas: List = []
        gem_deltas: List = []
        for _ in range(self.Kref):
            gem_gammas.append(params[idx])
            idx += 1
            gem_deltas.append(params[idx])
            idx += 1

        # Apply geminal seed
        for (o, v), g, d in zip(self.gem_pairs, gem_gammas, gem_deltas):
            self._xy_spin_restricted(o, v, g)
            self._pair_lock_phase(o, d)
            self._pair_lock_phase(v, d)

        # Shared Jastrow (store bins)
        jastrow_lams: List = []
        for _ in range(self.BJ):
            jastrow_lams.append(params[idx])
            idx += 1

        # Bridge parameters per CAS orbital (gamma_P, delta_P)
        gammaP: Dict[int, float] = {}
        deltaP: Dict[int, float] = {}
        for P in self.cas:
            gammaP[P] = params[idx]
            idx += 1
            deltaP[P] = params[idx]
            idx += 1

        # Paired-XY shell-global angles (eta_s, zeta_s)
        eta_shells: List = []
        zeta_shells: List = []
        for _ in range(self.pair_shells):
            eta_shells.append(params[idx])
            idx += 1
            zeta_shells.append(params[idx])
            idx += 1

        # Per-layer, per-orbital kappa (nonnegative via softplus)
        # Store as list over layers of dict P->kappa
        kappa_layers: List[Dict[int, object]] = []
        for ell in range(self.L):
            kappas: Dict[int, object] = {}
            for P in self.cas:
                rho = params[idx]
                idx += 1
                # softplus to enforce >=0, and scale down for stable start
                kappa_val = self.kappa_scale * qml.numpy.log1p(qml.numpy.exp(rho))
                kappas[P] = kappa_val
            kappa_layers.append(kappas)

        # Helper: apply shared Jastrow phases binned by distance
        def apply_jastrow() -> None:
            if m <= 1:
                return
            max_dist = max(1, m - 1)
            for P in range(m):
                for Q in range(P + 1, m):
                    d = abs(P - Q)
                    b = min(self.BJ - 1, (d - 1) * self.BJ // max_dist)
                    lam = jastrow_lams[b]
                    self._density_density_phase(P, Q, lam)

        # Helper: interleaved paired-XY within CAS shells for a given layer
        def apply_pairX_layer(ell: int) -> None:
            if not self.cas or self.pair_shells == 0:
                return
            # Schedule: for shell s (stride = s), do two parities to avoid conflicts
            for s_idx in range(self.pair_shells):
                stride = s_idx + 1
                eta_s = eta_shells[s_idx]
                zeta_s = zeta_shells[s_idx]
                for parity in (0, 1):
                    for i in range(parity, len(self.cas) - stride, 2):
                        P = self.cas[i]
                        Q = self.cas[i + stride]
                        wPQ = self.cas_weights.get(P, {}).get(Q, 0.0)
                        if wPQ == 0.0:
                            continue
                        scale = kappa_layers[ell][P] * qml.numpy.sqrt(wPQ)
                        angle_xy = eta_s * scale
                        angle_pl = zeta_s * scale
                        self._xy_spin_restricted(P, Q, angle_xy)
                        self._pair_lock_phase(P, angle_pl)
                        self._pair_lock_phase(Q, angle_pl)

        # Helper: per-orbital bridges to environment
        def apply_bridges() -> None:
            for P in self.cas:
                gP = gammaP[P]
                dP = deltaP[P]
                neigh = self.bridge_neighbors.get(P, [])
                wts = self.bridge_weights.get(P, [])
                for Q, w in zip(neigh, wts):
                    if w == 0.0:
                        continue
                    scale = qml.numpy.sqrt(w)
                    self._xy_spin_restricted(P, Q, gP * scale)
                    self._density_density_phase(P, Q, dP * scale)

        # Exchange block with identity-preserving permutation
        def apply_exchange_block(shift: int, scale: float) -> None:
            swaps = self._perm_swaps_for_shift(shift)
            self._apply_perm(swaps)
            # even matching
            for i in range(0, m - 1, 2):
                ang = params.__getitem__(idx) * scale
                # advance idx after using
                nonlocal_idx[0] += 1
                self._xy_spin_restricted(i, i + 1, ang)
            # odd matching
            for i in range(1, m - 1, 2):
                ang = params.__getitem__(idx) * scale
                nonlocal_idx[0] += 1
                self._xy_spin_restricted(i, i + 1, ang)
            self._apply_inv_perm(swaps)

        # Workaround to mutate idx inside nested function in Python
        nonlocal_idx = [idx]

        # Layered echoed structure with interleaved pair-X before UA
        for ell in range(self.L):
            # UB
            apply_exchange_block(self.B_shifts[ell], float(self.layer_scalers_B[ell]))
            # Jastrow
            apply_jastrow()
            # Interleaved paired-XY in CAS
            apply_pairX_layer(ell)
            # Bridges
            apply_bridges()
            # UA
            apply_exchange_block(self.A_shifts[ell], float(self.layer_scalers_A[ell]))
            # Jastrow again
            apply_jastrow()

        # sync back idx from nonlocal_idx to keep accounting consistent (optional)
        # not strictly needed; no further params used beyond this point
        return
