from typing import cast, Dict, List, Optional, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IPePXYTGS(BaseVQEAnsatz):
    """Identity-Preserving Echoed Paired-XY with Trainable Geminal Seed and Local Bridges (IP-ePXY-TGS).

    This ansatz preserves particle number and Sz via spin-restricted XY (SingleExcitation) gates,
    applies identity-preserving echoed exchange blocks around a shared Jastrow, includes a
    trainable geminal seed over top occupied-virtual pairs, CAS paired-XY composites in shells,
    and localized CAS-environment bridges with normalized weights.

    Hyperparameters have robust defaults and the circuit adapts to any number of qubits.

    Args:
        device: qxmt device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed getters)
        L: number of echoed macro-layers (default 3)
        BJ: number of distance bins for the shared Jastrow (default 3)
        Kref: number of geminal occupied->virtual reference pairs (default 2)
        kbridge: number of environment neighbors per CAS orbital for bridges (default 3)
        cas_shells: number of CAS shells for paired-XY composite (default 2)
        n_cas: explicit CAS size (spatial orbitals). If None, auto-selected.
        use_active_space: if True, prefer active-space counts from the Hamiltonian when available
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        Kref: int = 2,
        kbridge: int = 3,
        cas_shells: int = 2,
        n_cas: Optional[int] = None,
        use_active_space: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.m_spatial: int = max(0, self.n_qubits // 2)

        # Electrons and (active) orbital counts (using only allowed getters)
        nelec_all: int = int(self.hamiltonian.get_electrons())
        nelec_act: int = int(self.hamiltonian.get_active_electrons())
        nelec: int = nelec_act if (use_active_space and nelec_act > 0) else nelec_all
        self.nelec: int = max(0, nelec)
        self.n_occ_spatial: int = min(self.m_spatial, self.nelec // 2)

        # Auto CAS size (spatial orbitals)
        n_act_orb: int = int(self.hamiltonian.get_active_orbitals())
        if n_cas is not None:
            mCAS = max(1, min(int(n_cas), self.m_spatial))
        elif use_active_space and n_act_orb > 0:
            mCAS = max(1, min(n_act_orb, self.m_spatial))
        else:
            # Heuristic window around HOMO-LUMO boundary; clamp to [min(self.m,2), floor(m/2)]
            if self.m_spatial <= 4:
                mCAS = max(1, self.m_spatial)
            else:
                upper = max(2, self.m_spatial // 2)
                proposal = max(4, min(upper, self.n_occ_spatial + 1))
                mCAS = max(2, min(proposal, upper))
        self.mCAS: int = mCAS

        # CAS indices: centered window at the HOMO/LUMO boundary
        start = 0
        if self.m_spatial > 0:
            start = max(0, min(self.m_spatial - self.mCAS, self.n_occ_spatial - self.mCAS // 2))
        self.cas: List[int] = list(range(start, min(self.m_spatial, start + self.mCAS)))
        self.env: List[int] = [p for p in range(self.m_spatial) if p not in self.cas]

        # Geminal reference pairs: (HOMO-k, LUMO+k)
        self.Kref: int = max(0, int(Kref))
        self.gem_pairs: List[Tuple[int, int]] = []
        for k in range(self.Kref):
            o = self.n_occ_spatial - 1 - k
            v = self.n_occ_spatial + k
            if 0 <= o < self.m_spatial and 0 <= v < self.m_spatial:
                self.gem_pairs.append((o, v))
        # Adjust to actual available pairs
        self.Kref = len(self.gem_pairs)

        # Bridge neighbors and weights (distance-based proxy, normalized per CAS orbital)
        self.kbridge: int = max(0, int(kbridge))
        self.bridge_neighbors: Dict[int, List[int]] = {}
        self.bridge_weights: Dict[int, List[float]] = {}
        for P in self.cas:
            if not self.env or self.kbridge == 0:
                self.bridge_neighbors[P] = []
                self.bridge_weights[P] = []
                continue
            candidates = sorted(self.env, key=lambda Q: abs(P - Q))
            selected = candidates[: min(self.kbridge, len(candidates))]
            raw_w = [1.0 / float(max(1, abs(P - Q))) for Q in selected]
            s = sum(raw_w)
            w = [rw / s for rw in raw_w] if s > 0 else [0.0 for _ in raw_w]
            self.bridge_neighbors[P] = selected
            self.bridge_weights[P] = w

        # Layered scheduling
        self.L: int = max(0, int(L))
        # Identity-preserving Pi shifts (cyclic shifts implemented via fSWAP chains)
        if self.m_spatial > 0:
            self.A_shifts: List[int] = [int(ell % self.m_spatial) for ell in range(self.L)]
            self.B_shifts: List[int] = [int((2 * ell + 1) % self.m_spatial) for ell in range(self.L)]
        else:
            self.A_shifts = [0 for _ in range(self.L)]
            self.B_shifts = [0 for _ in range(self.L)]

        # Jastrow bins
        self.BJ: int = max(1, int(BJ))

        # CAS paired-XY shells
        self.cas_shells: int = max(0, int(cas_shells))

        # Parameter counting
        even_pairs = self.m_spatial // 2
        odd_pairs = max(0, (self.m_spatial - 1) // 2)
        exch_pairs_per_block = even_pairs + odd_pairs
        exch_pairs_per_layer = 2 * exch_pairs_per_block  # UA + UB
        n_exch_total = self.L * exch_pairs_per_layer

        n_jastrow = self.BJ  # shared across all layers (reused)
        n_pair2 = self.L * (2 * self.cas_shells)  # (eta, zeta) per shell per layer
        n_bridges = 2 * len(self.cas)  # (Theta_P, Lambda_P) per CAS orbital
        n_geminal = 2 * self.Kref  # (gamma_k, delta_k)

        self.n_params = int(n_exch_total + n_jastrow + n_pair2 + n_bridges + n_geminal)

    # ----------------------------- helper mapping ---------------------------------
    def _up(self, P: int) -> int:
        return 2 * P

    def _dn(self, P: int) -> int:
        return 2 * P + 1

    # ----------------------------- primitive ops ----------------------------------
    def _xy_spin_restricted(self, P: int, Q: int, angle) -> None:
        # Spin-restricted XY using two SingleExcitation gates
        qml.SingleExcitation(phi=angle, wires=[self._up(P), self._up(Q)])
        qml.SingleExcitation(phi=angle, wires=[self._dn(P), self._dn(Q)])

    def _pair_lock_phase(self, P: int, zeta) -> None:
        # exp(i zeta n_{P↑} n_{P↓}) = RZ(zeta/2) on both + ZZ(-zeta/2)
        qml.RZ(phi=zeta / 2.0, wires=self._up(P))
        qml.RZ(phi=zeta / 2.0, wires=self._dn(P))
        qml.IsingZZ(phi=-zeta / 2.0, wires=[self._up(P), self._dn(P)])

    def _density_density_phase(self, P: int, Q: int, lam) -> None:
        # exp(i lam n_P n_Q), n_P = nPu + nPd, same for Q
        # Single-Z terms: coefficient -lam/4 -> RZ(phi = lam/2)
        for w in [self._up(P), self._dn(P), self._up(Q), self._dn(Q)]:
            qml.RZ(phi=lam / 2.0, wires=w)
        # ZZ terms: +lam/4 on each spin combination -> IsingZZ(phi = -lam/2)
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._up(P), self._up(Q)])
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._up(P), self._dn(Q)])
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn(P), self._up(Q)])
        qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn(P), self._dn(Q)])

    def _fswap(self, P: int, Q: int) -> None:
        # Full fermionic SWAP (phi=pi) for both spins
        qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._up(P), self._up(Q)])
        qml.FermionicSWAP(phi=qml.numpy.pi, wires=[self._dn(P), self._dn(Q)])

    def _perm_swaps_for_shift(self, shift: int) -> List[Tuple[int, int]]:
        # Build adjacent swap sequence to realize a cyclic right shift by `shift` on spatial chain
        swaps: List[Tuple[int, int]] = []
        if self.m_spatial <= 1:
            return swaps
        s = int(shift % self.m_spatial)
        for _ in range(s):
            for i in range(self.m_spatial - 1, 0, -1):
                swaps.append((i - 1, i))
        return swaps

    def _apply_perm(self, swaps: List[Tuple[int, int]]) -> None:
        for (a, b) in swaps:
            self._fswap(a, b)

    def _apply_inv_perm(self, swaps: List[Tuple[int, int]]) -> None:
        for (a, b) in reversed(swaps):
            self._fswap(a, b)

    # ----------------------------- main circuit -----------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IP-ePXY-TGS ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,)
        """
        m = self.m_spatial
        # Prepare RHF reference state (closed-shell, paired in the lowest spatial orbitals)
        for P in range(self.n_occ_spatial):
            qml.PauliX(wires=self._up(P))
            qml.PauliX(wires=self._dn(P))

        # Parameter iterator
        idx = 0

        # Geminal seed (per occupied->virtual pair)
        for (o, v) in self.gem_pairs:
            gamma_k = params[idx]
            idx += 1
            # Paired XY for the ov pair
            self._xy_spin_restricted(o, v, gamma_k)
            delta_k = params[idx]
            idx += 1
            # Pair-lock phases on both orbitals
            self._pair_lock_phase(o, delta_k)
            self._pair_lock_phase(v, delta_k)

        # Shared Jastrow parameters (bins), reused across all layers and both echoes
        jastrow_lams: List = []
        for _ in range(self.BJ):
            jastrow_lams.append(params[idx])
            idx += 1

        # Bridge parameters (per CAS orbital): Theta_P, Lambda_P
        Theta_P_map: Dict[int, float] = {}
        Lambda_P_map: Dict[int, float] = {}
        for P in self.cas:
            Theta_P_map[P] = params[idx]
            idx += 1
            Lambda_P_map[P] = params[idx]
            idx += 1

        # Helper: apply Jastrow with distance bins over spatial orbitals
        def apply_jastrow() -> None:
            if m <= 1:
                return
            max_dist = max(1, m - 1)
            for P in range(m):
                for Q in range(P + 1, m):
                    d = abs(P - Q)
                    # bin in 1..max_dist -> 0..BJ-1
                    b = min(self.BJ - 1, (d - 1) * self.BJ // max_dist)
                    lam = jastrow_lams[b]
                    self._density_density_phase(P, Q, lam)

        # Helper: CAS paired-XY composite for given layer
        def apply_pair2(etas: List, zetas: List) -> None:
            if not self.cas:
                return
            # For each shell distance s=1..cas_shells
            for s_idx in range(self.cas_shells):
                eta_s = etas[s_idx]
                zeta_s = zetas[s_idx]
                # Two disjoint matchings within this shell to avoid conflicts
                for parity in (0, 1):
                    for i in range(parity, len(self.cas) - (s_idx + 1), 2):
                        j = i + (s_idx + 1)
                        if j < len(self.cas):
                            P = self.cas[i]
                            Q = self.cas[j]
                            self._xy_spin_restricted(P, Q, eta_s)
                            self._pair_lock_phase(P, zeta_s)
                            self._pair_lock_phase(Q, zeta_s)

        # Helper: CAS-environment bridges using per-orbital parameters and normalized weights
        def apply_bridges() -> None:
            for P in self.cas:
                thetaP = Theta_P_map[P]
                lambdaP = Lambda_P_map[P]
                neigh = self.bridge_neighbors.get(P, [])
                weights = self.bridge_weights.get(P, [])
                for Q, w in zip(neigh, weights):
                    if w == 0.0:
                        continue
                    self._xy_spin_restricted(P, Q, thetaP * w)
                    self._density_density_phase(P, Q, lambdaP * w)

        # Exchange block (UA/UB) with identity-preserving reach via fSWAP permutation
        def apply_exchange_block(shift: int) -> int:
            nonlocal idx
            swaps = self._perm_swaps_for_shift(shift)
            self._apply_perm(swaps)
            # two disjoint matchings across the linear chain
            # even pairs (0,1), (2,3), ...
            for i in range(0, m - 1, 2):
                angle = params[idx]
                idx += 1
                self._xy_spin_restricted(i, i + 1, angle)
            # odd pairs (1,2), (3,4), ...
            for i in range(1, m - 1, 2):
                angle = params[idx]
                idx += 1
                self._xy_spin_restricted(i, i + 1, angle)
            self._apply_inv_perm(swaps)
            return idx

        # Layered echoed structure
        for ell in range(self.L):
            # UB block
            apply_exchange_block(self.B_shifts[ell])
            # Shared Jastrow
            apply_jastrow()
            # Paired-XY composite in CAS shells (etas, zetas per shell)
            etas_ell: List = []
            zetas_ell: List = []
            for _ in range(self.cas_shells):
                etas_ell.append(params[idx])
                idx += 1
                zetas_ell.append(params[idx])
                idx += 1
            apply_pair2(etas_ell, zetas_ell)
            # Local bridges (shared across layers)
            apply_bridges()
            # UA block
            apply_exchange_block(self.A_shifts[ell])
            # Shared Jastrow again (echoed around UA)
            apply_jastrow()

        # Note: no measurements here; energy evaluation is handled by the VQE driver.
        return
