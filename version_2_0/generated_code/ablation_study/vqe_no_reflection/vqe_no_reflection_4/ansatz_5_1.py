from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class RETDBB(BaseVQEAnsatz):
    """Reverted Echo with Toggled Diagonals and Mandatory Bond Backbone (RETDBB).

    Identity-preserving exchange layers with toggled diagonal generators, a mandatory
    bond dimer backbone, CAS paired-XY composites, and CAS–environment bridges.

    The ansatz is independent of device size; it configures schedules from the
    Hamiltonian's reported qubit count and electron number only.

    Args:
        device: backend device
        hamiltonian: MolecularHamiltonian
        layers (int, optional): number of macro-layers L. Defaults to 2.
        beta (float, optional): fixed toggle XY angle in radians. Defaults to None (set to pi/4).
        n_jastrow_bins (int, optional): number of short-range Jastrow bins. Defaults to 3.
        kbridge (int, optional): number of environment neighbors per CAS orbital. Defaults to 3.
        num_shells (int, optional): number of CAS shell pairings in Upair2. Defaults to 2.
        Kref (Optional[int], optional): number of geminal seed occupied–virtual pairs. Defaults to None (auto).
        include_backbone_dimers (bool, optional): include bond backbone dimers. Defaults to True.

    Notes:
        - Initialization of trainable parameters is handled externally by the optimizer.
          This class sets up the parameter count and gate layout. Default choices here
          are designed to be chemically sensible heuristics given limited Hamiltonian API.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        beta: Optional[float] = None,
        n_jastrow_bins: int = 3,
        kbridge: int = 3,
        num_shells: int = 2,
        Kref: Optional[int] = None,
        include_backbone_dimers: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.nelec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.beta: float = (qml.numpy.pi / 4.0) if beta is None else float(beta)
        self.n_jastrow_bins: int = max(1, int(n_jastrow_bins))
        self.kbridge: int = max(0, int(kbridge))
        self.num_shells: int = max(1, int(num_shells))
        self.include_backbone_dimers: bool = bool(include_backbone_dimers)

        # Helper lambdas for spin-wire mapping
        self._up = lambda P: 2 * P
        self._dn = lambda P: 2 * P + 1

        # Occupied/virtual partition (RHF ordering assumption: spin-orbitals 0..nelec-1 occupied)
        n_occ_spin = min(self.nelec, self.n_spin_orb)
        self.n_occ_spatial: int = max(0, n_occ_spin // 2)

        # Active-space (CAS) selection: frontier window around HOMO-LUMO, 4 <= mCAS <= floor(m/2)
        m = self.n_spatial
        lower = 4
        upper = max(1, m // 2)
        target = max(lower, m // 4)
        mCAS = min(max(target, lower), upper)
        mCAS = min(mCAS, m)
        if mCAS % 2 == 1:
            mCAS = max(2, mCAS - 1)
        if m <= 2:
            mCAS = m  # small systems: take all
        self.mCAS: int = max(2, min(mCAS, m))

        # Build CAS orbitals: mix last occupieds and first virtuals
        occ_spat = list(range(self.n_occ_spatial))
        virt_spat = list(range(self.n_occ_spatial, m))
        n_from_occ = min(len(occ_spat), self.mCAS // 2)
        n_from_virt = self.mCAS - n_from_occ
        occ_sel = occ_spat[-n_from_occ:] if n_from_occ > 0 else []
        virt_sel = virt_spat[:n_from_virt] if n_from_virt > 0 else []
        self.cas_orbitals: List[int] = sorted(list(dict.fromkeys(occ_sel + virt_sel)))
        # If we undershoot due to tiny partitions, pad from edges
        while len(self.cas_orbitals) < self.mCAS:
            cand = len(self.cas_orbitals)
            if cand < m and cand not in self.cas_orbitals:
                self.cas_orbitals.append(cand)
            else:
                break
        self.cas_orbitals = sorted(self.cas_orbitals)[: self.mCAS]

        # Environment orbitals (outside CAS)
        env_set = [p for p in range(m) if p not in self.cas_orbitals]
        self.env_orbitals: List[int] = env_set

        # Geminal seed pairs at frontier
        n_virt_spatial = max(0, m - self.n_occ_spatial)
        auto_Kref = min(2, n_virt_spatial, self.n_occ_spatial)
        self.Kref: int = int(auto_Kref if Kref is None else max(0, min(int(Kref), auto_Kref if auto_Kref > 0 else 0)))
        self.ref_pairs: List[Tuple[int, int]] = []
        for k in range(self.Kref):
            o = self.n_occ_spatial - 1 - k
            v = self.n_occ_spatial + k
            if 0 <= o < m and 0 <= v < m and o < v:
                self.ref_pairs.append((o, v))

        # Backbone dimers (enforce HOMO-LUMO and neighbors when disjoint)
        self.bonds: List[Tuple[int, int]] = []
        if self.include_backbone_dimers and m >= 2:
            used: set = set()
            candidates: List[Tuple[int, int]] = []
            # Primary frontier bond
            if 0 <= self.n_occ_spatial - 1 < m and 0 <= self.n_occ_spatial < m:
                candidates.append((self.n_occ_spatial - 1, self.n_occ_spatial))
            # Neighbors if available
            if self.n_occ_spatial - 2 >= 0 and self.n_occ_spatial - 1 >= 0:
                candidates.append((self.n_occ_spatial - 2, self.n_occ_spatial - 1))
            if self.n_occ_spatial + 1 < m and self.n_occ_spatial < m:
                candidates.append((self.n_occ_spatial, self.n_occ_spatial + 1))
            for (a, b) in candidates:
                if a < 0 or b < 0 or a >= m or b >= m:
                    continue
                if a in used or b in used:
                    continue
                if a != b:
                    self.bonds.append((min(a, b), max(a, b)))
                    used.add(a)
                    used.add(b)
                if len(self.bonds) >= 3:
                    break

        # XY matchings (two disjoint matchings per spin): even and odd neighbors in spatial chain
        def even_pairs(n: int) -> List[Tuple[int, int]]:
            return [(i, i + 1) for i in range(0, n - 1, 2)]

        def odd_pairs(n: int) -> List[Tuple[int, int]]:
            return [(i, i + 1) for i in range(1, n - 1, 2)]

        self.xy_pairs: List[Tuple[int, int]] = even_pairs(m) + odd_pairs(m)

        # Permutations Pi_A and Pi_B as fSWAP brickwork (identity-preserving when inverted)
        # Use different orderings to diversify partner exposure
        self.perm_B: List[Tuple[int, int]] = even_pairs(m) + odd_pairs(m)
        self.perm_A: List[Tuple[int, int]] = odd_pairs(m) + even_pairs(m)

        # Jastrow bins by spatial distance on 1D chain
        def j_bin(distance: int) -> int:
            if self.n_jastrow_bins == 1:
                return 0
            if self.n_jastrow_bins == 2:
                return 0 if distance == 1 else 1
            # 3+ bins: [1], [2-3], [>=4] and additional bins collapse into the last
            if distance == 1:
                return 0
            if distance in (2, 3):
                return 1
            return min(2, self.n_jastrow_bins - 1)

        self.jastrow_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_jastrow_bins)]
        for P in range(m):
            for Q in range(P + 1, m):
                b = j_bin(Q - P)
                self.jastrow_bins[b].append((P, Q))

        # CAS shell pairs for Upair2 (num_shells shells: start at offsets 0,1,...)
        self.cas_shells: List[List[Tuple[int, int]]] = []
        for s in range(self.num_shells):
            pairs: List[Tuple[int, int]] = []
            for i in range(s, len(self.cas_orbitals) - 1, 2):
                P = self.cas_orbitals[i]
                Q = self.cas_orbitals[i + 1]
                if P != Q:
                    pairs.append((min(P, Q), max(P, Q)))
            self.cas_shells.append(pairs)

        # Bridges: for each P in CAS select up to kbridge env neighbors by simple distance-based weights
        self.bridges: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_orbitals:
            candidates: List[Tuple[int, float]] = []
            for Q in self.env_orbitals:
                d = abs(P - Q)
                # Decaying heuristic weight; add small bias to closer neighbors
                w = 1.0 / float(d + 1) + 0.3 * qml.numpy.exp(-float(d))
                candidates.append((Q, float(w)))
            # Select top-k by weight and normalize per-P
            candidates.sort(key=lambda t: t[1], reverse=True)
            selected = candidates[: self.kbridge] if self.kbridge > 0 else []
            norm = sum(w for _, w in selected) if selected else 1.0
            if norm == 0.0:
                norm = 1.0
            self.bridges[P] = [(Q, w / norm) for Q, w in selected]

        # Count parameters
        n_xy_pairs = len(self.xy_pairs)
        n_bonds = len(self.bonds)
        n_shell_params = 2 * self.num_shells  # (eta_s, zeta_s) per layer
        per_layer = 2 * n_xy_pairs + n_shell_params  # UB(phi_ij) + UA(theta_ij) + Upair2

        n_geminal = 2 * len(self.ref_pairs)  # (gamma_k, delta_k)
        n_jastrow = self.n_jastrow_bins  # lambda per bin (shared)
        n_dimers = 2 * n_bonds  # (chi_B, upsilon_B)
        n_bridges = 2 * len(self.cas_orbitals)  # (Theta_P, Lambda_P)

        self.n_params = n_geminal + n_jastrow + n_dimers + n_bridges + self.layers * per_layer

    # --------------------- Helper primitives ---------------------
    def _xy_two_spin(self, P: int, Q: int, angle) -> None:
        """Spin-restricted XY (fermionic single excitation) on spatial pair (P,Q)."""
        if P == Q:
            return
        qml.FermionicSingleExcitation(weight=angle, wires=[self._up(P), self._up(Q)])
        qml.FermionicSingleExcitation(weight=angle, wires=[self._dn(P), self._dn(Q)])

    def _toggle_two_spin(self, P: int, Q: int, sign: int = +1) -> None:
        """Apply toggle frame T_{PQ}(beta) on both spins; sign=+1 for forward, -1 for inverse."""
        ang = self.beta if sign >= 0 else -self.beta
        self._xy_two_spin(P, Q, ang)

    def _density_density(self, p: int, q: int, lam) -> None:
        """Implement exp(i lam n_p n_q) via PhaseShift and ZZ PauliRot (global phases ignored)."""
        qml.PhaseShift(phi=lam / 2.0, wires=p)
        qml.PhaseShift(phi=lam / 2.0, wires=q)
        qml.PauliRot(theta=-lam / 2.0, pauli_word="ZZ", wires=[p, q])

    def _pairlock(self, P: int, lam) -> None:
        """Implement exp(i lam n_{P_up} n_{P_dn})."""
        self._density_density(self._up(P), self._dn(P), lam)

    def _apply_perm(self, perm_pairs: List[Tuple[int, int]], forward: bool = True) -> None:
        """Apply fermionic SWAP network for a given permutation setup over spatial pairs on both spins."""
        seq = perm_pairs if forward else list(reversed(perm_pairs))
        phi = qml.numpy.pi if forward else -qml.numpy.pi
        for (P, Q) in seq:
            if P == Q:
                continue
            qml.FermionicSWAP(phi=phi, wires=[self._up(P), self._up(Q)])
            qml.FermionicSWAP(phi=phi, wires=[self._dn(P), self._dn(Q)])

    # --------------------- Circuit ---------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the RETDBB ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params
        """
        # Prepare RHF reference |Phi_RHF>
        n_occ_spin = min(self.nelec, self.n_spin_orb)
        for w in range(n_occ_spin):
            qml.X(wires=w)

        # Unpack parameter groups
        idx = 0
        # Geminal seed
        n_geminal = 2 * len(self.ref_pairs)
        gem = params[idx : idx + n_geminal]
        idx += n_geminal
        # Jastrow (shared across layers)
        lams = params[idx : idx + self.n_jastrow_bins]
        idx += self.n_jastrow_bins
        # Dimers
        Nb = len(self.bonds)
        chis = params[idx : idx + Nb]
        idx += Nb
        ups = params[idx : idx + Nb]
        idx += Nb
        # Bridges
        nP = len(self.cas_orbitals)
        Thetas = params[idx : idx + nP]
        idx += nP
        Lambdas = params[idx : idx + nP]
        idx += nP

        # Seed block U_gem
        for k, (o, v) in enumerate(self.ref_pairs):
            gamma_k = gem[2 * k + 0]
            delta_k = gem[2 * k + 1]
            self._xy_two_spin(o, v, gamma_k)
            # Toggled pair-lock diagonal on o and v
            self._toggle_two_spin(o, v, sign=+1)
            self._pairlock(o, delta_k)
            self._pairlock(v, delta_k)
            self._toggle_two_spin(o, v, sign=-1)

        # Precompute counts
        n_xy_pairs = len(self.xy_pairs)

        # Macro-layers
        for ell in range(self.layers):
            # UB(phi): Pi_B, XY matchings, Pi_B^{-1}
            self._apply_perm(self.perm_B, forward=True)
            phis = params[idx : idx + n_xy_pairs]
            idx += n_xy_pairs
            for j, (P, Q) in enumerate(self.xy_pairs):
                self._xy_two_spin(P, Q, phis[j])
            self._apply_perm(self.perm_B, forward=False)

            # Toggled short-range Jastrow UJ(lambda)
            for b in range(self.n_jastrow_bins):
                lam_b = lams[b]
                for (P, Q) in self.jastrow_bins[b]:
                    self._toggle_two_spin(P, Q, sign=+1)
                    # same-spin density couplings
                    self._density_density(self._up(P), self._up(Q), lam_b)
                    self._density_density(self._dn(P), self._dn(Q), lam_b)
                    self._toggle_two_spin(P, Q, sign=-1)

            # Bond-local dimers U_dimer(chi, upsilon)
            for ii, (bP, aP) in enumerate(self.bonds):
                chi = chis[ii]
                upsilon = ups[ii]
                self._xy_two_spin(bP, aP, chi)
                self._toggle_two_spin(bP, aP, sign=+1)
                self._pairlock(bP, upsilon)
                self._pairlock(aP, upsilon)
                self._toggle_two_spin(bP, aP, sign=-1)

            # CAS paired-XY composite Upair2(eta, zeta) per shell
            for s, shell_pairs in enumerate(getattr(self, "cas_shells", [])):
                # One eta and one zeta per shell per layer
                eta_s = params[idx]
                zeta_s = params[idx + 1]
                idx += 2
                for (P, Q) in shell_pairs:
                    self._xy_two_spin(P, Q, eta_s)
                    self._toggle_two_spin(P, Q, sign=+1)
                    self._pairlock(P, zeta_s)
                    self._pairlock(Q, zeta_s)
                    self._toggle_two_spin(P, Q, sign=-1)

            # Localized CAS–environment bridges U_bridge({Theta_P, Lambda_P})
            for p_idx, P in enumerate(self.cas_orbitals):
                Theta_P = Thetas[p_idx]
                Lambda_P = Lambdas[p_idx]
                for (Q, w) in self.bridges.get(P, []):
                    ang = Theta_P * w
                    lam = Lambda_P * w
                    self._xy_two_spin(P, Q, ang)
                    self._toggle_two_spin(P, Q, sign=+1)
                    # same-spin density couplings between P and Q
                    self._density_density(self._up(P), self._up(Q), lam)
                    self._density_density(self._dn(P), self._dn(Q), lam)
                    self._toggle_two_spin(P, Q, sign=-1)

            # UA(theta): Pi_A, XY matchings, Pi_A^{-1}
            self._apply_perm(self.perm_A, forward=True)
            thetas = params[idx : idx + n_xy_pairs]
            idx += n_xy_pairs
            for j, (P, Q) in enumerate(self.xy_pairs):
                self._xy_two_spin(P, Q, thetas[j])
            self._apply_perm(self.perm_A, forward=False)

            # Toggled short-range Jastrow UJ(lambda) again
            for b in range(self.n_jastrow_bins):
                lam_b = lams[b]
                for (P, Q) in self.jastrow_bins[b]:
                    self._toggle_two_spin(P, Q, sign=+1)
                    self._density_density(self._up(P), self._up(Q), lam_b)
                    self._density_density(self._dn(P), self._dn(Q), lam_b)
                    self._toggle_two_spin(P, Q, sign=-1)

        # No measurements here; expectation is handled by the VQE driver
        return None
