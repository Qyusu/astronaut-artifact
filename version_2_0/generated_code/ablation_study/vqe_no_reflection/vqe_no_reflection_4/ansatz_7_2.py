from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 deprecation warnings originating from external libraries
warnings.filterwarnings(
    "ignore",
    message=".*__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class ER3AttnLD(BaseVQEAnsatz):
    """EchoRevert with Triple Layer-1 Diagonal Attenuations and Layer-Specific Bond Dimers (ER-3Attn-LD).

    Macro-layer (per layer): UB -> UJ -> Upair2 -> Ubridge -> Udimer -> UA -> UJ
    Preceded by a compact geminal seed and RHF reference preparation.

    - Layer-1 diagonal attenuations (in [0,1]): s1J for Jastrow, s1z for CAS onsite (pair-lock), s1L for bridge densities.
    - XY actions are spin-adapted and never attenuated. Number-, Sz-, and S^2-preserving.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of macro-layers. Defaults to 3.
        BJ (int, optional): number of Jastrow distance bins. Defaults to 3.
        kbridge (int, optional): number of environment neighbors per CAS orbital. Defaults to 3.
        Kref (int, optional): number of geminal occupied-virtual pairs. Defaults to 3.
        max_bonds (int, optional): maximum number of bond dimers. Defaults to 3.
        cas_size (Optional[int], optional): size of CAS window (spatial orbitals, even). If None, chosen automatically. Defaults to None.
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

        # System sizes via allowed API only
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

        # Reference occupation
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.nelec // 2))
        self.homo: int = max(0, self.n_occ_spatial - 1)
        self.lumo: int = min(self.n_spatial - 1, self.n_occ_spatial)

        # CAS selection (even-sized window around the HOMO-LUMO region)
        if cas_size is None:
            guess = max(4, 2 * max(1, self.n_spatial // 5))
            cas_n = min(max(2, guess), max(2, self.n_spatial // 2))
        else:
            cas_n = max(2, min(int(cas_size), self.n_spatial))
        if cas_n % 2 == 1:
            cas_n -= 1
        cas_n = max(2, min(cas_n, self.n_spatial))
        self.cas_size: int = cas_n

        start = max(0, self.homo - (self.cas_size // 2 - 1))
        end = min(self.n_spatial, start + self.cas_size)
        start = max(0, end - self.cas_size)
        self.cas_spatial: List[int] = list(range(start, end))
        self.env_spatial: List[int] = [i for i in range(self.n_spatial) if i not in self.cas_spatial]

        # Exchange matchings per layer (two complementary neighbor matchings)
        self.MB_layers: List[List[Tuple[int, int]]] = []
        self.MA_layers: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            off_b = ell % 2
            off_a = (ell + 1) % 2
            self.MB_layers.append(self._neighbor_matching(offset=off_b))
            self.MA_layers.append(self._neighbor_matching(offset=off_a))

        # Two CAS shells (disjoint neighbor pairings within CAS window)
        self.shell1_pairs: List[Tuple[int, int]] = self._pairs_in_list(self.cas_spatial, offset=0)
        self.shell2_pairs: List[Tuple[int, int]] = self._pairs_in_list(self.cas_spatial, offset=1)

        # Bridge neighbors per CAS orbital using index-distance weights
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_spatial:
            if not self.env_spatial or self.kbridge <= 0:
                self.bridge_neighbors[P] = []
                continue
            ranked = sorted(self.env_spatial, key=lambda Q: abs(P - Q))
            chosen = ranked[: min(self.kbridge, len(ranked))]
            neigh: List[Tuple[int, float]] = []
            for Q in chosen:
                d = abs(P - Q)
                w = 1.0 / (1.0 + float(d))
                neigh.append((Q, w))
            self.bridge_neighbors[P] = neigh

        # Dimer bonds near HOMO/LUMO boundary (disjoint)
        bonds: List[Tuple[int, int]] = []
        used: set = set()
        k = 0
        while len(bonds) < self.max_bonds and (self.homo - k >= 0 or self.lumo + k < self.n_spatial):
            b = self.homo - k
            a = self.lumo + k
            if 0 <= b < a < self.n_spatial and b not in used and a not in used:
                bonds.append((b, a))
                used.add(b)
                used.add(a)
            k += 1
        self.dimer_pairs: List[Tuple[int, int]] = bonds

        # Geminal occupied-virtual pairs near the gap
        gem_pairs: List[Tuple[int, int]] = []
        for o, v in zip(range(self.n_occ_spatial - 1, -1, -1), range(self.n_occ_spatial, self.n_spatial)):
            if 0 <= o < self.n_spatial and 0 <= v < self.n_spatial and o < v:
                gem_pairs.append((o, v))
        if not gem_pairs:
            gem_pairs = list(self.dimer_pairs)
        self.Kref: int = min(max(0, self.Kref_req), len(gem_pairs))
        self.geminal_pairs: List[Tuple[int, int]] = gem_pairs[: self.Kref]

        # Parameter counting
        self._UB_counts: List[int] = [len(x) for x in self.MB_layers]
        self._UA_counts: List[int] = [len(x) for x in self.MA_layers]

        n_params = 0
        n_params += 3  # s1J, s1z, s1L
        n_params += self.BJ  # Jastrow bins
        n_params += 2 * self.Kref  # geminal (gamma, delta) per pair
        n_params += 2 * len(self.cas_spatial)  # bridges (Theta_P, Lambda_P)
        for ell in range(self.L):
            n_params += self._UB_counts[ell]  # UB XY angles
            n_params += 4  # Upair2: eta1, zeta1, eta2, zeta2
            n_params += 2 * len(self.dimer_pairs)  # Udimer: chi, ups per bond
            n_params += self._UA_counts[ell]  # UA XY angles
        self.n_params = n_params

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ER-3Attn-LD ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape: (n_params,).
        """
        # RHF reference state
        self._prepare_rhf()

        # Parameter iterator
        idx = 0
        s1J = self._sigmoid(params[idx]); idx += 1
        s1z = self._sigmoid(params[idx]); idx += 1
        s1L = self._sigmoid(params[idx]); idx += 1

        # Shared Jastrow bin parameters
        lambda_bins: List = [params[idx + i] for i in range(self.BJ)]
        idx += self.BJ

        # Geminal seed
        for k in range(self.Kref):
            gamma_k = params[idx]
            delta_k = params[idx + 1]
            idx += 2
            o, v = self.geminal_pairs[k]
            self._orbital_rotation(i=o, j=v, phi=gamma_k)
            self._onsite_density(orb=o, lam=delta_k)
            self._onsite_density(orb=v, lam=delta_k)

        # Bridge base parameters per CAS orbital
        theta_P: List = []
        lambda_P: List = []
        for _ in self.cas_spatial:
            theta_P.append(params[idx]); idx += 1
        for _ in self.cas_spatial:
            lambda_P.append(params[idx]); idx += 1

        # Layers
        for ell in range(self.L):
            # UB (exchange)
            for p_i in range(self._UB_counts[ell]):
                phi = params[idx]; idx += 1
                p, q = self.MB_layers[ell][p_i]
                self._orbital_rotation(i=p, j=q, phi=phi)

            # UJ (Jastrow) with layer-1 attenuation s1J
            self._apply_jastrow(lambda_bins=lambda_bins, scale=(s1J if ell == 0 else 1.0))

            # Upair2 (two shells in CAS): XY + onsite densities with layer-1 attenuation s1z for zeta
            eta1 = params[idx]; z1 = params[idx + 1]; eta2 = params[idx + 2]; z2 = params[idx + 3]; idx += 4
            z1_eff = s1z * z1 if ell == 0 else z1
            z2_eff = s1z * z2 if ell == 0 else z2

            for (P, Q) in self.shell1_pairs:
                self._orbital_rotation(i=P, j=Q, phi=eta1)
                self._onsite_density(orb=P, lam=z1_eff)
                self._onsite_density(orb=Q, lam=z1_eff)
            for (P, Q) in self.shell2_pairs:
                self._orbital_rotation(i=P, j=Q, phi=eta2)
                self._onsite_density(orb=P, lam=z2_eff)
                self._onsite_density(orb=Q, lam=z2_eff)

            # Ubridge: XY and density bridges; layer-1 attenuation s1L for Lambda_P
            for idxP, P in enumerate(self.cas_spatial):
                thetaP = theta_P[idxP]
                lambdaP_eff = (s1L * lambda_P[idxP]) if ell == 0 else lambda_P[idxP]
                for (Q, w) in self.bridge_neighbors.get(P, []):
                    if w == 0.0:
                        continue
                    self._orbital_rotation(i=P, j=Q, phi=thetaP * w)
                    self._spin_summed_density(P=P, Q=Q, lam=lambdaP_eff * w)

            # Udimer: per bond, per layer
            for (b, a) in self.dimer_pairs:
                chi = params[idx]; ups = params[idx + 1]; idx += 2
                self._orbital_rotation(i=b, j=a, phi=chi)
                self._onsite_density(orb=b, lam=ups)
                self._onsite_density(orb=a, lam=ups)

            # UA (exchange)
            for p_i in range(self._UA_counts[ell]):
                theta = params[idx]; idx += 1
                p, q = self.MA_layers[ell][p_i]
                self._orbital_rotation(i=p, j=q, phi=theta)

            # Final UJ in echo
            self._apply_jastrow(lambda_bins=lambda_bins, scale=(s1J if ell == 0 else 1.0))

        return None

    # ----------------------------
    # Helpers
    # ----------------------------
    def _wire_a(self, orb: int) -> int:
        return 2 * orb

    def _wire_b(self, orb: int) -> int:
        return 2 * orb + 1

    def _prepare_rhf(self) -> None:
        # Prepare |HF> by occupying the lowest nelec spin orbitals
        for w in range(min(self.nelec, self.n_qubits)):
            qml.PauliX(wires=w)

    def _neighbor_matching(self, offset: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = int(offset) % 2
        for i in range(start, self.n_spatial - 1, 2):
            pairs.append((i, i + 1))
        return pairs

    def _pairs_in_list(self, items: List[int], offset: int = 0) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        start = int(offset) % 2
        for k in range(start, len(items) - 1, 2):
            pairs.append((items[k], items[k + 1]))
        return pairs

    def _orbital_rotation(self, i: int, j: int, phi: float) -> None:
        # Spin-adapted XY between spatial orbitals i and j
        if i == j:
            return
        wires = [self._wire_a(i), self._wire_b(i), self._wire_a(j), self._wire_b(j)]
        qml.OrbitalRotation(phi=phi, wires=wires)

    def _apply_jastrow(self, lambda_bins: List[float], scale: float) -> None:
        # Spin-summed density-density by spatial distance bins
        for p in range(self.n_spatial - 1):
            for q in range(p + 1, self.n_spatial):
                d = abs(p - q)
                b = self._which_bin(d)
                lam = scale * lambda_bins[b]
                if lam == 0:
                    continue
                for s in (0, 1):
                    for t in (0, 1):
                        wP = self._wire_a(p) if s == 0 else self._wire_b(p)
                        wQ = self._wire_a(q) if t == 0 else self._wire_b(q)
                        self._npnq(wa=wP, wb=wQ, lam=lam)

    def _onsite_density(self, orb: int, lam: float) -> None:
        # e^{i lam n_alpha n_beta} on a spatial orbital
        a = self._wire_a(orb)
        b = self._wire_b(orb)
        self._npnq(wa=a, wb=b, lam=lam)

    def _spin_summed_density(self, P: int, Q: int, lam: float) -> None:
        for s in (0, 1):
            for t in (0, 1):
                wP = self._wire_a(P) if s == 0 else self._wire_b(P)
                wQ = self._wire_a(Q) if t == 0 else self._wire_b(Q)
                self._npnq(wa=wP, wb=wQ, lam=lam)

    def _npnq(self, wa: int, wb: int, lam: float) -> None:
        # Implement e^{i lam n_a n_b} up to a global phase using Z rotations and a ZZ PauliRot.
        # Using identity: n_a n_b = (I - Z_a - Z_b + Z_a Z_b)/4
        # => e^{i lam n_a n_b} ~ RZ_a(lam/2) RZ_b(lam/2) e^{+i (lam/4) Z_a Z_b}
        # PauliRot(theta, 'ZZ') applies exp(-i theta/2 Z_a Z_b); set theta = -lam/2.
        qml.RZ(phi=lam / 2.0, wires=wa)
        qml.RZ(phi=lam / 2.0, wires=wb)
        qml.PauliRot(theta=-lam / 2.0, pauli_word="ZZ", wires=[wa, wb])

    def _which_bin(self, d: int) -> int:
        if self.BJ <= 1:
            return 0
        if d <= self.BJ - 1:
            return max(0, d - 1)
        return self.BJ - 1

    def _sigmoid(self, x):
        # Backend-agnostic sigmoid without relying on autoray's sigmoid
        return 0.5 * (qml.numpy.tanh(0.5 * x) + 1.0)
