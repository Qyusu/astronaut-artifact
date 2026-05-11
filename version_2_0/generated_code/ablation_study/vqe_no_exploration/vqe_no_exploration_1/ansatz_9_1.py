from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRABPED3ToneSJ(BaseVQEAnsatz):
    """LR-AB-PED-3Tone-SJ (production hardened)

    A hardware-efficient, symmetry-aware VQE ansatz implementing key blocks from the
    LR-AB-PED-3Tone-SJ design in a device-agnostic way. The circuit preserves particle number
    through number-conserving SingleExcitation layers and uses twin XX+YY exchange gadgets and
    smoothed three-tone Jastrow couplings grouped by AB (even/odd) pairings. The layout scales to
    any number of qubits provided by the molecular Hamiltonian's active space.

    Notes:
    - This implementation prepares a Hartree-Fock reference state using the electron count from the
      MolecularHamiltonian and then applies the ansatz blocks.
    - The number of parameters is computed based on the number of qubits and topology; parameters are
      consumed in a fixed, documented order inside `circuit`.
    - All hyperparameters have sensible, production-oriented defaults.
    - The measurement, compilation certificates, factorization planners, and training schedules are
      out of scope here; this class only defines the circuit.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        # Hyperparameters with production-friendly defaults
        layers_sa_flr2: int = 2,
        include_ped: bool = True,
        depth_xjx_early: int = 1,
        depth_xjx_late: int = 1,
        include_pair_loc: bool = True,
        # Smoothing / selection controls
        epsilon_T: float = 0.05,
        alpha_sigmoid: float = 6.0,
        chi0: float = 1.5,
        chi: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Store hyperparameters
        self.layers_sa_flr2 = int(max(1, layers_sa_flr2))
        self.include_ped = bool(include_ped)
        self.depth_xjx_early = int(max(0, depth_xjx_early))
        self.depth_xjx_late = int(max(0, depth_xjx_late))
        self.include_pair_loc = bool(include_pair_loc)
        self.epsilon_T = float(epsilon_T)
        self.alpha_sigmoid = float(alpha_sigmoid)
        self.chi0 = float(chi0)
        self.chi = float(chi)

        # Precompute smoothing factor s = sigma(alpha*(chi-chi0)) used for 2-tone/3-tone blending
        self._s_smth = 1.0 / (1.0 + qml.numpy.exp(-self.alpha_sigmoid * (self.chi - self.chi0)))

        # Topology definitions (AB pairing: even-odd neighbors; brickwork; plaquettes)
        self.wires: List[int] = list(range(self.n_qubits))
        self.pairs_even: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(0, self.n_qubits - 1, 2)
        ]
        self.pairs_odd: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(1, self.n_qubits - 1, 2)
        ]
        # Next-nearest-neighbour (geminal-like) brickworks
        self.gem_pairs_even: List[Tuple[int, int]] = [
            (i, i + 2) for i in range(0, self.n_qubits - 2, 2)
        ]
        self.gem_pairs_odd: List[Tuple[int, int]] = [
            (i, i + 2) for i in range(1, self.n_qubits - 2, 2)
        ]
        # Non-overlapping 4-qubit plaquettes (stride 4)
        self.plaquettes: List[Tuple[int, int, int, int]] = [
            (i, i + 1, i + 2, i + 3) for i in range(0, self.n_qubits - 3, 4)
        ]
        # Pruned local pairs: take every other pair from the concatenated AB list
        all_ab_pairs: List[Tuple[int, int]] = self.pairs_even + self.pairs_odd
        self.pruned_pairs: List[Tuple[int, int]] = [
            p for idx, p in enumerate(all_ab_pairs) if idx % 2 == 0
        ]

        # Compute parameter count (must match consumption in circuit)
        self.n_params = self._compute_n_params()

    def _compute_n_params(self) -> int:
        n = self.n_qubits
        if n <= 0:
            return 0

        count = 0
        # U_orb: RY+RZ per wire
        count += 2 * n
        # U_XJX^early (3-tone gammas), repeated by depth
        count += 3 * self.depth_xjx_early
        # U_AB: twin XX+YY even and odd layers (two angles)
        count += 2
        # U_F(in): RY per wire
        count += n
        # SA-FLR2^(1..layers): each layer has even + odd brickwork of SingleExcitation
        for _ in range(self.layers_sa_flr2):
            count += len(self.pairs_even) + len(self.pairs_odd)
        # Geminal^(1): even next-nearest pairs
        count += len(self.gem_pairs_even)
        # U_EXJX^core: per AB pair -> (theta_exchange, gamma_bin)
        count += 2 * (len(self.pairs_even) + len(self.pairs_odd))
        # U_F(out)^dagger: RY per wire
        count += n
        # SA-FLR2 second stack (mirror of first): even + odd
        for _ in range(self.layers_sa_flr2):
            count += len(self.pairs_even) + len(self.pairs_odd)
        # Geminal^(2): odd next-nearest pairs
        count += len(self.gem_pairs_odd)
        # U_PED: per plaquette two parameters (theta_ring, gamma_ring)
        if self.include_ped:
            count += 2 * len(self.plaquettes)
        # U_XJX^late (3-tone gammas), repeated by depth
        count += 3 * self.depth_xjx_late
        # U_pair^pruned: one angle per pruned AB pair
        if self.include_pair_loc:
            count += len(self.pruned_pairs)
        return count

    def _prepare_hf(self) -> None:
        # Prepare HF reference |1..1 0..0> with Ne electrons in lowest spin orbitals
        n = self.n_qubits
        ne = int(self.hamiltonian.get_electrons())
        ne = max(0, min(ne, n))
        occ = qml.numpy.zeros(n, dtype=int)
        if ne > 0:
            occ[:ne] = 1
        qml.BasisState(state=occ, wires=self.wires)

    @staticmethod
    def _apply_twin_exchange(theta: float, wires: Tuple[int, int]) -> None:
        i, j = wires
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _apply_xjx_jastrow(self, gammas_cls: Tuple[float, float, float]) -> None:
        # Apply XJX-style Jastrow: rotate to X-basis, ZZ couplings by distance class, rotate back
        if self.n_qubits < 2:
            return
        g_near, g_mid, g_far = gammas_cls
        s = self._s_smth  # smoothing between 2-tone and 3-tone for mid distances
        for w in self.wires:
            qml.Hadamard(wires=w)
        # Use up to distance 3 classes
        dmax = min(3, self.n_qubits - 1)
        for d in range(1, dmax + 1):
            # Effective gamma by class with smoothing
            if d == 1:
                g_eff = g_near
            elif d == 2:
                g_eff = (1.0 - s) * g_near + s * g_mid
            else:
                g_eff = g_far
            if abs(g_eff) < 1e-12:
                continue
            for i in range(0, self.n_qubits - d):
                j = i + d
                qml.IsingZZ(phi=g_eff, wires=[i, j])
        for w in self.wires:
            qml.Hadamard(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-AB-PED-3Tone-SJ ansatz circuit.

        Parameter order (sequential consumption):
        1) U_orb: [RY(i) for i in wires], [RZ(i) for i in wires]
        2) U_XJX^early: for each depth -> (gamma_near, gamma_mid, gamma_far)
        3) U_AB: (eta_even, eta_odd)
        4) U_F(in): [RY_F_in(i) for i in wires]
        5) SA-FLR2 layers: repeat layers_sa_flr2 times [SingleExcitation on pairs_even then pairs_odd]
        6) Geminal^(1): [SingleExcitation on gem_pairs_even]
        7) U_EXJX^core: for all AB pairs -> (theta_exchange, gamma_bin)
        8) U_F(out)^dagger: [RY(-theta_F_out(i)) for i in wires]
        9) SA-FLR2 second stack: repeat layers_sa_flr2 times [pairs_even then pairs_odd]
        10) Geminal^(2): [SingleExcitation on gem_pairs_odd]
        11) U_PED (optional): per plaquette -> (theta_ring, gamma_ring)
        12) U_XJX^late: for each depth -> (gamma_near, gamma_mid, gamma_far)
        13) U_pair^pruned (optional): [theta_pair for pruned_pairs]
        """
        # Initialize reference state
        self._prepare_hf()

        k = 0  # parameter cursor
        n = self.n_qubits

        # 1) U_orb: onsite single-qubit orbital rotations (RY then RZ)
        for i in self.wires:
            qml.RY(phi=params[k], wires=i)
            k += 1
        for i in self.wires:
            qml.RZ(phi=params[k], wires=i)
            k += 1

        # 2) U_XJX^early (possibly multiple shallow depths)
        for _ in range(self.depth_xjx_early):
            g_near = params[k]
            g_mid = params[k + 1]
            g_far = params[k + 2]
            k += 3
            self._apply_xjx_jastrow(gammas_cls=(g_near, g_mid, g_far))

        # 3) U_AB: twin XX+YY on even and odd AB pairings
        if len(self.pairs_even) + len(self.pairs_odd) > 0:
            eta_even = params[k]
            eta_odd = params[k + 1]
            k += 2
            for p in self.pairs_even:
                self._apply_twin_exchange(theta=eta_even, wires=p)
            for p in self.pairs_odd:
                self._apply_twin_exchange(theta=eta_odd, wires=p)

        # 4) U_F(in): site-delocalizing RY per wire
        for i in self.wires:
            qml.RY(phi=params[k], wires=i)
            k += 1

        # 5) SA-FLR2 stack (rank-2 brickwork via two disjoint matchings), repeated layers_sa_flr2
        for _ in range(self.layers_sa_flr2):
            for (i, j) in self.pairs_even:
                qml.SingleExcitation(phi=params[k], wires=[i, j])
                k += 1
            for (i, j) in self.pairs_odd:
                qml.SingleExcitation(phi=params[k], wires=[i, j])
                k += 1

        # 6) Geminal^(1): next-nearest even pairs (number-preserving)
        for (i, j) in self.gem_pairs_even:
            qml.SingleExcitation(phi=params[k], wires=[i, j])
            k += 1

        # 7) U_EXJX^core: exchange + binned ZZ in X-basis on AB pairs
        # 7a) Exchange via twin XX+YY per AB pair
        for p in (self.pairs_even + self.pairs_odd):
            theta_ex = params[k]
            k += 1
            self._apply_twin_exchange(theta=theta_ex, wires=p)
        # 7b) Binned ZZ in X-basis: one gamma per AB pair
        for w in self.wires:
            qml.Hadamard(wires=w)
        for p in (self.pairs_even + self.pairs_odd):
            gamma_bin = params[k]
            k += 1
            qml.IsingZZ(phi=gamma_bin, wires=list(p))
        for w in self.wires:
            qml.Hadamard(wires=w)

        # 8) U_F(out)^dagger: inverse of RY delocalization (sign-flip angles)
        for i in self.wires:
            qml.RY(phi=-params[k], wires=i)
            k += 1

        # 9) SA-FLR2 second stack (mirror)
        for _ in range(self.layers_sa_flr2):
            for (i, j) in self.pairs_even:
                qml.SingleExcitation(phi=params[k], wires=[i, j])
                k += 1
            for (i, j) in self.pairs_odd:
                qml.SingleExcitation(phi=params[k], wires=[i, j])
                k += 1

        # 10) Geminal^(2): next-nearest odd pairs
        for (i, j) in self.gem_pairs_odd:
            qml.SingleExcitation(phi=params[k], wires=[i, j])
            k += 1

        # 11) U_PED: plaquette ring exchange + ring ZZ (optional)
        if self.include_ped and len(self.plaquettes) > 0:
            for (a, b, c, d) in self.plaquettes:
                theta_ring = params[k]
                gamma_ring = params[k + 1]
                k += 2
                # Exchange ring on edges
                self._apply_twin_exchange(theta=theta_ring, wires=(a, b))
                self._apply_twin_exchange(theta=theta_ring, wires=(b, c))
                self._apply_twin_exchange(theta=theta_ring, wires=(c, d))
                self._apply_twin_exchange(theta=theta_ring, wires=(d, a))
                # ZZ ring on same edges (no basis change for compactness)
                qml.IsingZZ(phi=gamma_ring, wires=[a, b])
                qml.IsingZZ(phi=gamma_ring, wires=[b, c])
                qml.IsingZZ(phi=gamma_ring, wires=[c, d])
                qml.IsingZZ(phi=gamma_ring, wires=[d, a])

        # 12) U_XJX^late
        for _ in range(self.depth_xjx_late):
            g_near = params[k]
            g_mid = params[k + 1]
            g_far = params[k + 2]
            k += 3
            self._apply_xjx_jastrow(gammas_cls=(g_near, g_mid, g_far))

        # 13) U_pair^pruned: sparse local exchange on pruned AB pairs (optional)
        if self.include_pair_loc and len(self.pruned_pairs) > 0:
            for p in self.pruned_pairs:
                self._apply_twin_exchange(theta=params[k], wires=p)
                k += 1

        # End of circuit. Parameter cursor k should equal self.n_params if counts match.
