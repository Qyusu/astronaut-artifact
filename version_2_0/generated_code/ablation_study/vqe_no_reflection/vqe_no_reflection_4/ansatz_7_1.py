from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ERL1AttnLD(BaseVQEAnsatz):
    """EchoRevert with Layer-1 Diagonal Attenuation and Layer-Specific Bond Dimers (ER-L1Attn-LD).

    Identity-preserving single-echo macro-layer per iteration:
        UB -> UJ -> Upair2 -> Ubridge -> Udimer -> UA -> UJ
    preceded by a geminal seed and prepared from an RHF reference configuration.

    Number-, Sz- and S^2-preserving via spin-adapted XY (qml.OrbitalRotation) and diagonal density terms.

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Defaults to 3.
        BJ (int, optional): number of Jastrow distance bins. Defaults to 3 (|i-j| in {1,2,>=3}).
        kbridge (int, optional): number of environment neighbors per CAS orbital for bridges. Defaults to 3.
        Kref (int, optional): number of geminal occupied-virtual reference pairs. Defaults to 3.
        max_bonds (int, optional): maximum number of bond dimers. Defaults to 3.
        cas_size (Optional[int], optional): number of spatial orbitals in the CAS window (even). If None, chosen
            automatically from Hamiltonian size to balance accuracy and cost. Defaults to None.

    Notes:
        - All diagonal (density) angles in layer 1 are attenuated by a learned scalar s1 in [0,1], enforced by a sigmoid.
        - Exchange, XY and bridge-XY parts are never attenuated.
        - Jastrow parameters are shared across layers; layer 1 uses s1 * lambda.
        - Dimer angles are per-layer and per-bond.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        kbridge: int = 3,
        Kref: int = 3,
        max_bonds: int = 3,
        cas_size: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orbs = self.hamiltonian.get_spin_orbitals()
        if spin_orbs is not None and spin_orbs > 0:
            self.n_qubits = min(self.n_qubits, spin_orbs)
        self.n_spatial: int = max(1, self.n_qubits // 2)
        self.nelec: int = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.BJ: int = max(1, int(BJ))
        self.kbridge: int = max(0, int(kbridge))
        self.Kref_req: int = max(0, int(Kref))
        self.max_bonds: int = max(0, int(max_bonds))

        # Derived reference quantities
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.nelec // 2))
        self.homo: int = max(0, self.n_occ_spatial - 1)
        self.lumo: int = min(self.n_spatial - 1, self.n_occ_spatial)

        # Choose CAS size (even) around the HOMO-LUMO boundary
        if cas_size is None:
            # Aim ~20% of spatial orbitals, clipped to [4, m/2]
            guess = max(4, 2 * max(1, self.n_spatial // 5))
            cas_n = min(max(2, guess), max(2, self.n_spatial // 2))
        else:
            cas_n = max(2, min(int(cas_size), self.n_spatial))
        if cas_n % 2 == 1:
            cas_n -= 1
        cas_n = max(2, min(cas_n, self.n_spatial))
        self.cas_size: int = cas_n

        # CAS index window centered at the homo-lumo boundary
        start = max(0, self.homo - (self.cas_size // 2 - 1))
        end = min(self.n_spatial, start + self.cas_size)
        start = max(0, end - self.cas_size)
        self.cas_spatial: List[int] = list(range(start, end))
        self.env_spatial: List[int] = [i for i in range(self.n_spatial) if i not in self.cas_spatial]

        # Exchange matchings (disjoint neighbor pairs) per layer
        # UB: offset = layer % 2; UA: complement offset = (layer+1) % 2
        self.MB_layers: List[List[Tuple[int, int]]] = []
        self.MA_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            off_b = ell % 2
            off_a = (ell + 1) % 2
            self.MB_layers.append(self._neighbor_matching(offset=off_b))
            self.MA_layers.append(self._neighbor_matching(offset=off_a))

        # CAS shells (two disjoint neighbor matchings) used in every layer
        self.shell1_pairs: List[Tuple[int, int]] = self._pairs_in_list(self.cas_spatial, offset=0)
        self.shell2_pairs: List[Tuple[int, int]] = self._pairs_in_list(self.cas_spatial, offset=1)

        # Bridge neighbors per CAS orbital using index-distance heuristic weights
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_spatial:
            if not self.env_spatial or self.kbridge <= 0:
                self.bridge_neighbors[P] = []
                continue
            ranked = sorted(
                self.env_spatial,
                key=lambda Q: abs(P - Q),
            )
            chosen = ranked[: min(self.kbridge, len(ranked))]
            # weight: inverse of distance with smoothing
            neigh = []
            for Q in chosen:
                d = abs(P - Q)
                w = 1.0 / (1.0 + float(d))
                neigh.append((Q, w))
            self.bridge_neighbors[P] = neigh

        # Dimer bonds around HOMO/LUMO: (HOMO-k, LUMO+k)
        bonds: List[Tuple[int, int]] = []
        k = 0
        while len(bonds) < self.max_bonds:
            b = self.homo - k
            a = self.lumo + k
            if b >= 0 and a < self.n_spatial and b < a:
                # ensure disjoint
                used = set()
                for (x, y) in bonds:
                    used.add(x)
                    used.add(y)
                if b not in used and a not in used:
                    bonds.append((b, a))
            k += 1
            if b < 0 and a >= self.n_spatial:
                break
        self.dimer_pairs: List[Tuple[int, int]] = bonds

        # Geminal reference pairs: favor occupied-virtual near boundary
        gem_pairs: List[Tuple[int, int]] = []
        oi = list(range(self.n_occ_spatial - 1, -1, -1))  # HOMO downwards
        vi = list(range(self.n_occ_spatial, self.n_spatial))  # LUMO upwards
        for o, v in zip(oi, vi):
            if o < 0 or v >= self.n_spatial:
                continue
            gem_pairs.append((o, v))
        # If still empty, fall back to dimers
        if not gem_pairs:
            gem_pairs = list(self.dimer_pairs)
        self.Kref: int = min(self.Kref_req, len(gem_pairs))
        self.geminal_pairs: List[Tuple[int, int]] = gem_pairs[: self.Kref]

        # Jastrow binning by spatial index distance
        self._bins: List[Tuple[int, int]] = self._make_bins(self.BJ)

        # Parameter accounting
        #  s1: 1
        #  Jastrow bins: BJ
        #  Geminal: 2*Kref
        #  Bridges: per CAS orbital (Theta_P, Lambda_P): 2*|CAS|
        #  Per layer:
        #    UB: |MB_l|
        #    Upair2: 4
        #    Udimer: 2*|bonds|
        #    UA: |MA_l|
        n_params = 0
        n_params += 1  # s1
        n_params += self.BJ
        n_params += 2 * self.Kref
        n_params += 2 * len(self.cas_spatial)
        self._UB_counts: List[int] = [len(x) for x in self.MB_layers]
        self._UA_counts: List[int] = [len(x) for x in self.MA_layers]
        for ell in range(self.L):
            n_params += self._UB_counts[ell]
            n_params += 4  # pair2: (eta1,zeta1,eta2,zeta2)
            n_params += 2 * len(self.dimer_pairs)
            n_params += self._UA_counts[ell]
        self.n_params = n_params

    # ----------------------------
    # Circuit definition
    # ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ER-L1Attn-LD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters shaped (n_params,). Do not reassign.
        """
        # Prepare RHF reference state |Phi_RHF>
        self._prepare_rhf()

        # Parameter reader
        idx = 0
        # s1 in [0,1]
        s1 = 0.5 * (qml.math.tanh(params[idx] / 2.0) + 1.0)
        idx += 1

        # Jastrow shared bin angles
        lambda_bins: List = [params[idx + i] for i in range(self.BJ)]
        idx += self.BJ

        # Geminal seed
        for k in range(self.Kref):
            gamma_k = params[idx]
            delta_k = params[idx + 1]
            idx += 2
            o, v = self.geminal_pairs[k]
            self._orbital_rotation(i=o, j=v, phi=gamma_k)
            # spin-summed onsite density on both orbitals
            self._onsite_density(orb=o, lam=delta_k)
            self._onsite_density(orb=v, lam=delta_k)

        # Bridge parameters (layer-independent, but Lambda attenuated at layer 1)
        theta_P: List = []
        lambda_P: List = []
        for _ in self.cas_spatial:
            theta_P.append(params[idx])
            idx += 1
        for _ in self.cas_spatial:
            lambda_P.append(params[idx])
            idx += 1

        # Main layers
        for ell in range(self.L):
            # UB
            for pair_i in range(self._UB_counts[ell]):
                phi = params[idx]
                idx += 1
                p, q = self.MB_layers[ell][pair_i]
                self._orbital_rotation(i=p, j=q, phi=phi)

            # UJ (bin-based, diagonal). Layer-1 diagonal is attenuated by s1
            self._apply_jastrow(lambda_bins=lambda_bins, scale=(s1 if ell == 0 else 1.0))

            # Upair2: two shells inside CAS
            eta1 = params[idx]
            zeta1 = params[idx + 1]
            eta2 = params[idx + 2]
            zeta2 = params[idx + 3]
            idx += 4
            zeta1_eff = s1 * zeta1 if ell == 0 else zeta1
            zeta2_eff = s1 * zeta2 if ell == 0 else zeta2

            for (P, Q) in self.shell1_pairs:
                self._orbital_rotation(i=P, j=Q, phi=eta1)
                self._onsite_density(orb=P, lam=zeta1_eff)
                self._onsite_density(orb=Q, lam=zeta1_eff)
            for (P, Q) in self.shell2_pairs:
                self._orbital_rotation(i=P, j=Q, phi=eta2)
                self._onsite_density(orb=P, lam=zeta2_eff)
                self._onsite_density(orb=Q, lam=zeta2_eff)

            # Ubridge: per CAS orbital P to kbridge neighbors in env
            for idxP, P in enumerate(self.cas_spatial):
                thetaP = theta_P[idxP]
                lambdaP_eff = (s1 * lambda_P[idxP]) if ell == 0 else lambda_P[idxP]
                for (Q, w) in self.bridge_neighbors.get(P, []):
                    if w == 0.0:
                        continue
                    # XY bridge
                    self._orbital_rotation(i=P, j=Q, phi=thetaP * w)
                    # density bridge, spin-summed n_P n_Q
                    self._spin_summed_density(P=P, Q=Q, lam=lambdaP_eff * w)

            # Udimer: per layer, per bond
            for b_idx, (b, a) in enumerate(self.dimer_pairs):
                chi = params[idx]
                ups = params[idx + 1]
                idx += 2
                self._orbital_rotation(i=b, j=a, phi=chi)
                self._onsite_density(orb=b, lam=ups)
                self._onsite_density(orb=a, lam=ups)

            # UA
            for pair_i in range(self._UA_counts[ell]):
                theta = params[idx]
                idx += 1
                p, q = self.MA_layers[ell][pair_i]
                self._orbital_rotation(i=p, j=q, phi=theta)

            # Echo Jastrow again
            self._apply_jastrow(lambda_bins=lambda_bins, scale=(s1 if ell == 0 else 1.0))

        # No measurement here
        return None

    # ----------------------------
    # Helpers
    # ----------------------------
    def _wire_a(self, orb: int) -> int:
        return 2 * orb

    def _wire_b(self, orb: int) -> int:
        return 2 * orb + 1

    def _prepare_rhf(self) -> None:
        # Fill lowest spin orbitals with electrons
        for w in range(min(self.nelec, self.n_qubits)):
            qml.X(wires=w)

    def _neighbor_matching(self, offset: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = max(0, int(offset) % 2)
        for i in range(start, self.n_spatial - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _pairs_in_list(self, items: List[int], offset: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = max(0, int(offset) % 2)
        for k in range(start, len(items) - 1, 2):
            pairs.append((items[k], items[k + 1]))
        return pairs

    def _orbital_rotation(self, i: int, j: int, phi: float) -> None:
        # Spin-adapted XY between spatial orbitals i and j
        wires = [self._wire_a(i), self._wire_b(i), self._wire_a(j), self._wire_b(j)]
        qml.OrbitalRotation(phi=phi, wires=wires)

    def _apply_jastrow(self, lambda_bins: List[float], scale: float) -> None:
        # Spin-summed density-density by distance bin along spatial chain
        for p in range(self.n_spatial - 1):
            for q in range(p + 1, self.n_spatial):
                d = abs(p - q)
                b = self._which_bin(d)
                lam = scale * lambda_bins[b]
                if lam == 0:
                    continue
                # n_P_total n_Q_total = sum over spins s,t of n_{Ps} n_{Qt}
                for s in (0, 1):
                    for t in (0, 1):
                        wP = self._wire_a(p) if s == 0 else self._wire_b(p)
                        wQ = self._wire_a(q) if t == 0 else self._wire_b(q)
                        self._npnq(wP, wQ, lam)

    def _onsite_density(self, orb: int, lam: float) -> None:
        # e^{i lam n_alpha n_beta} on one spatial orbital
        a = self._wire_a(orb)
        b = self._wire_b(orb)
        self._npnq(a, b, lam)

    def _spin_summed_density(self, P: int, Q: int, lam: float) -> None:
        # e^{i lam (nPalpha+nPbeta)(nQalpha+nQbeta)}
        for s in (0, 1):
            for t in (0, 1):
                wP = self._wire_a(P) if s == 0 else self._wire_b(P)
                wQ = self._wire_a(Q) if t == 0 else self._wire_b(Q)
                self._npnq(wP, wQ, lam)

    def _npnq(self, wa: int, wb: int, lam: float) -> None:
        # Implements e^{i lam n_a n_b} up to a global phase:
        #   = RZ(lam/2.0)_a RZ(lam/2.0)_b MultiRZ(lam/2.0)_{a,b}
        qml.RZ(phi=lam / 2.0, wires=wa)
        qml.RZ(phi=lam / 2.0, wires=wb)
        qml.MultiRZ(theta=lam / 2.0, wires=[wa, wb])

    def _which_bin(self, d: int) -> int:
        # bin definition: BJ=3 => {1},{2},{>=3}; general BJ>3: last bin collects tail
        if self.BJ <= 1:
            return 0
        if d <= self.BJ - 1:
            return d - 1  # d in [1, BJ-1]
        return self.BJ - 1

    def _make_bins(self, BJ: int) -> List[Tuple[int, int]]:
        # Not used explicitly beyond indexing helper; kept for completeness
        return [(k, k) for k in range(1, max(2, BJ))] + [(BJ, 999999)]
