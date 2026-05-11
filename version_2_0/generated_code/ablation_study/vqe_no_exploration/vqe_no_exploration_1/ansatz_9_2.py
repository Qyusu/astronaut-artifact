from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRABPEDliteSharedSJ(BaseVQEAnsatz):
    """LR-AB-PEDlite-SharedSJ (refined)

    A symmetry-aware, measurement-efficient ansatz that implements the LR-AB-PEDlite-SharedSJ
    backbone with shared spin-adapted Jastrow couplings, alternating-bond exchange, staged
    number-conserving (SA-FLR2) brickworks, interleaved geminals, fermionic-Fourier-like layers,
    a lite shared plaquette double (PED-lite), and pruned local pairs. The construction works for
    any number of qubits provided by the active-space Hamiltonian.

    Hyperparameter defaults follow measurement-aware and accuracy-minded settings.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        # Depth / layer controls
        layers_sa_flr2: int = 2,           # two SA-FLR2 passes per stack
        depth_xjx_early: int = 1,          # early shared-Jastrow blocks
        depth_xjx_late: int = 1,           # late shared-Jastrow blocks
        include_ped: bool = True,          # include PED-lite shared plaquettes
        include_pair_loc: bool = True,     # include pruned local pair exchanges
        # Sharing/untie controls (defaults: shared for measurement efficiency)
        untie_sa: bool = False,            # False: one angle per matching per layer; True: per pair
        untie_gem: bool = False,           # False: one angle per geminal set; True: per gem pair
        untie_pair_loc: bool = False,      # False: one angle shared across pruned pairs; True: per pruned pair
        # Jastrow smoothing (three-tone blending)
        use_three_tone_sj: bool = True,
        alpha_sigmoid: float = 6.0,
        chi0: float = 1.5,
        chi: float = 1.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Store hyperparameters
        self.layers_sa_flr2 = int(max(1, layers_sa_flr2))
        self.depth_xjx_early = int(max(0, depth_xjx_early))
        self.depth_xjx_late = int(max(0, depth_xjx_late))
        self.include_ped = bool(include_ped)
        self.include_pair_loc = bool(include_pair_loc)
        self.untie_sa = bool(untie_sa)
        self.untie_gem = bool(untie_gem)
        self.untie_pair_loc = bool(untie_pair_loc)
        self.use_three_tone_sj = bool(use_three_tone_sj)
        self.alpha_sigmoid = float(alpha_sigmoid)
        self.chi0 = float(chi0)
        self.chi = float(chi)

        # Precompute smoothing factor for 2-tone/3-tone blending
        self._s_smth = 1.0 / (1.0 + qml.numpy.exp(-self.alpha_sigmoid * (self.chi - self.chi0)))

        # Wire topology and pairing patterns
        self.wires: List[int] = list(range(self.n_qubits))
        self.pairs_even: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(0, self.n_qubits - 1, 2)
        ]
        self.pairs_odd: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(1, self.n_qubits - 1, 2)
        ]
        # Next-nearest neighbor geminals
        self.gem_pairs_even: List[Tuple[int, int]] = [
            (i, i + 2) for i in range(0, self.n_qubits - 2, 2)
        ]
        self.gem_pairs_odd: List[Tuple[int, int]] = [
            (i, i + 2) for i in range(1, self.n_qubits - 2, 2)
        ]
        # Non-overlapping 4-qubit plaquettes
        self.plaquettes: List[Tuple[int, int, int, int]] = [
            (i, i + 1, i + 2, i + 3) for i in range(0, self.n_qubits - 3, 4)
        ]
        # Pruned local pairs: take every other AB pair from concatenated list
        ab_all = self.pairs_even + self.pairs_odd
        self.pruned_pairs: List[Tuple[int, int]] = [
            p for idx, p in enumerate(ab_all) if idx % 2 == 0
        ]

        # Compute total number of trainable parameters
        self.n_params = self._compute_n_params()

    def _compute_n_params(self) -> int:
        n = self.n_qubits
        if n <= 0:
            return 0
        count = 0

        # U_orb: per wire (RY, RZ)
        count += 2 * n

        # U_XJX^{S2(early)}: shared 2- or 3-tone per depth
        tones = 3 if self.use_three_tone_sj else 2
        count += tones * self.depth_xjx_early

        # U_AB: even/odd shared angles
        count += 2

        # U_F,in: per wire RY
        count += n

        # SA-FLR2^{(1)}: per layer either shared (even+odd) or per pair
        if self.untie_sa:
            count += self.layers_sa_flr2 * (len(self.pairs_even) + len(self.pairs_odd))
        else:
            count += self.layers_sa_flr2 * 2

        # Geminal (G1): even geminals; shared or per pair
        count += len(self.gem_pairs_even) if self.untie_gem else (1 if len(self.gem_pairs_even) > 0 else 0)

        # U_PED^{lite,shared}: shared ring exchange and shared ZZ if any plaquettes
        if self.include_ped and len(self.plaquettes) > 0:
            count += 2  # theta_ring_shared, gamma_PED_shared

        # U_gem/EXJX^{S2(lite)} core echo: shared exchange and shared ZZ echo
        count += 2  # theta_echo_shared, gamma_echo_shared

        # U_F,out^\dagger: per wire RY
        count += n

        # SA-FLR2^{(2)}: mirror stack
        if self.untie_sa:
            count += self.layers_sa_flr2 * (len(self.pairs_even) + len(self.pairs_odd))
        else:
            count += self.layers_sa_flr2 * 2

        # Geminal (G2): odd geminals; shared or per pair
        count += len(self.gem_pairs_odd) if self.untie_gem else (1 if len(self.gem_pairs_odd) > 0 else 0)

        # U_XJX^{S2(late)}: shared tones per depth
        count += tones * self.depth_xjx_late

        # U_pair_loc^{pruned}: shared or per pruned pair
        if self.include_pair_loc and len(self.pruned_pairs) > 0:
            count += len(self.pruned_pairs) if self.untie_pair_loc else 1

        return count

    def _prepare_hf(self) -> None:
        # Hartree-Fock reference |1..1 0..0> with Ne electrons
        n = self.n_qubits
        ne = int(self.hamiltonian.get_electrons())
        ne = max(0, min(ne, n))
        occ = qml.numpy.zeros(n, dtype=int)
        if ne > 0:
            occ[:ne] = 1
        qml.BasisState(state=occ, wires=self.wires)

    @staticmethod
    def _twin_exchange(theta: float, wires: Tuple[int, int]) -> None:
        i, j = wires
        qml.IsingXX(phi=theta, wires=[i, j])
        qml.IsingYY(phi=theta, wires=[i, j])

    def _xjx_shared(self, gammas: Tuple[float, float, float]) -> None:
        # Shared X-basis Jastrow by distance class (3-tone with smoothing)
        if self.n_qubits < 2:
            return
        g1, g2, g3 = gammas
        s = self._s_smth
        # rotate to X basis
        for w in self.wires:
            qml.Hadamard(wires=w)
        # apply ZZ couplings with shared distance-class weights
        dmax = min(3, self.n_qubits - 1)
        for d in range(1, dmax + 1):
            if d == 1:
                g_eff = g1
            elif d == 2:
                g_eff = (1.0 - s) * g1 + s * g2
            else:
                g_eff = g3
            if abs(g_eff) < 1e-12:
                continue
            for i in range(0, self.n_qubits - d):
                j = i + d
                qml.IsingZZ(phi=g_eff, wires=[i, j])
        # rotate back
        for w in self.wires:
            qml.Hadamard(wires=w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-AB-PEDlite-SharedSJ ansatz circuit.

        Parameter order:
        1) U_orb: [RY(i) for i], [RZ(i) for i]
        2) U_XJX^{early}: per depth -> (g1, g2, g3) if 3-tone, else (g1, g2)
           (internally expanded to 3 with g3=0 if 2-tone)
        3) U_AB: (eta_even, eta_odd)
        4) U_F,in: [RY_Fin(i) for i]
        5) SA-FLR2^{(1)}: per layer -> shared (theta_even, theta_odd) OR per pair angles
        6) Geminal G1 (even): shared angle OR per-pair angles
        7) U_PED^{lite,shared}: (theta_ring_shared, gamma_PED_shared) if any plaquettes and enabled
        8) U_EXJX^{S2(lite)} core echo: (theta_echo_shared, gamma_echo_shared)
        9) U_F,out^\dagger: [RY_Fout(i) with negative sign inside circuit]
        10) SA-FLR2^{(2)}: same convention as (5)
        11) Geminal G2 (odd): shared angle OR per-pair angles
        12) U_XJX^{late}: per depth -> (g1, g2, g3) or (g1, g2)
        13) U_pair_loc^{pruned}: shared OR per pruned pair angles
        """
        self._prepare_hf()

        k = 0
        n = self.n_qubits

        # 1) U_orb
        for i in self.wires:
            qml.RY(phi=params[k], wires=i)
            k += 1
        for i in self.wires:
            qml.RZ(phi=params[k], wires=i)
            k += 1

        # 2) U_XJX^{early}
        tones = 3 if self.use_three_tone_sj else 2
        for _ in range(self.depth_xjx_early):
            if tones == 3:
                g1 = params[k]
                g2 = params[k + 1]
                g3 = params[k + 2]
                k += 3
            else:
                g1 = params[k]
                g2 = params[k + 1]
                g3 = 0.0
                k += 2
            self._xjx_shared(gammas=(g1, g2, g3))

        # 3) U_AB alternating-bond mixer
        if len(self.pairs_even) + len(self.pairs_odd) > 0:
            eta_e = params[k]
            eta_o = params[k + 1]
            k += 2
            for p in self.pairs_even:
                self._twin_exchange(theta=eta_e, wires=p)
            for p in self.pairs_odd:
                self._twin_exchange(theta=eta_o, wires=p)

        # 4) U_F,in (site delocalization proxy)
        for i in self.wires:
            qml.RY(phi=params[k], wires=i)
            k += 1

        # 5) SA-FLR2^{(1)}
        for _ in range(self.layers_sa_flr2):
            if self.untie_sa:
                for (i, j) in self.pairs_even:
                    qml.SingleExcitation(phi=params[k], wires=[i, j])
                    k += 1
                for (i, j) in self.pairs_odd:
                    qml.SingleExcitation(phi=params[k], wires=[i, j])
                    k += 1
            else:
                if len(self.pairs_even) > 0:
                    theta_e = params[k]
                    k += 1
                    for (i, j) in self.pairs_even:
                        qml.SingleExcitation(phi=theta_e, wires=[i, j])
                if len(self.pairs_odd) > 0:
                    theta_o = params[k]
                    k += 1
                    for (i, j) in self.pairs_odd:
                        qml.SingleExcitation(phi=theta_o, wires=[i, j])

        # 6) Geminal G1 (even next-nearest)
        if self.untie_gem:
            for (i, j) in self.gem_pairs_even:
                qml.SingleExcitation(phi=params[k], wires=[i, j])
                k += 1
        else:
            if len(self.gem_pairs_even) > 0:
                theta_g1 = params[k]
                k += 1
                for (i, j) in self.gem_pairs_even:
                    qml.SingleExcitation(phi=theta_g1, wires=[i, j])

        # 7) U_PED^{lite,shared}
        if self.include_ped and len(self.plaquettes) > 0:
            theta_ring = params[k]
            gamma_ped = params[k + 1]
            k += 2
            for (a, b, c, d) in self.plaquettes:
                # ring exchange (edges)
                self._twin_exchange(theta=theta_ring, wires=(a, b))
                self._twin_exchange(theta=theta_ring, wires=(b, c))
                self._twin_exchange(theta=theta_ring, wires=(c, d))
                self._twin_exchange(theta=theta_ring, wires=(d, a))
                # shared ZZ ring
                qml.IsingZZ(phi=gamma_ped, wires=[a, b])
                qml.IsingZZ(phi=gamma_ped, wires=[b, c])
                qml.IsingZZ(phi=gamma_ped, wires=[c, d])
                qml.IsingZZ(phi=gamma_ped, wires=[d, a])

        # 8) U_EXJX^{S2(lite)} core echo (shared)
        theta_echo = params[k]
        gamma_echo = params[k + 1]
        k += 2
        for p in (self.pairs_even + self.pairs_odd):
            self._twin_exchange(theta=theta_echo, wires=p)
        for w in self.wires:
            qml.Hadamard(wires=w)
        for p in (self.pairs_even + self.pairs_odd):
            qml.IsingZZ(phi=gamma_echo, wires=list(p))
        for w in self.wires:
            qml.Hadamard(wires=w)

        # 9) U_F,out^\dagger (inverse sign)
        for i in self.wires:
            qml.RY(phi=-params[k], wires=i)
            k += 1

        # 10) SA-FLR2^{(2)}
        for _ in range(self.layers_sa_flr2):
            if self.untie_sa:
                for (i, j) in self.pairs_even:
                    qml.SingleExcitation(phi=params[k], wires=[i, j])
                    k += 1
                for (i, j) in self.pairs_odd:
                    qml.SingleExcitation(phi=params[k], wires=[i, j])
                    k += 1
            else:
                if len(self.pairs_even) > 0:
                    theta_e2 = params[k]
                    k += 1
                    for (i, j) in self.pairs_even:
                        qml.SingleExcitation(phi=theta_e2, wires=[i, j])
                if len(self.pairs_odd) > 0:
                    theta_o2 = params[k]
                    k += 1
                    for (i, j) in self.pairs_odd:
                        qml.SingleExcitation(phi=theta_o2, wires=[i, j])

        # 11) Geminal G2 (odd next-nearest)
        if self.untie_gem:
            for (i, j) in self.gem_pairs_odd:
                qml.SingleExcitation(phi=params[k], wires=[i, j])
                k += 1
        else:
            if len(self.gem_pairs_odd) > 0:
                theta_g2 = params[k]
                k += 1
                for (i, j) in self.gem_pairs_odd:
                    qml.SingleExcitation(phi=theta_g2, wires=[i, j])

        # 12) U_XJX^{late}
        for _ in range(self.depth_xjx_late):
            if tones == 3:
                g1 = params[k]
                g2 = params[k + 1]
                g3 = params[k + 2]
                k += 3
            else:
                g1 = params[k]
                g2 = params[k + 1]
                g3 = 0.0
                k += 2
            self._xjx_shared(gammas=(g1, g2, g3))

        # 13) U_pair_loc^{pruned}
        if self.include_pair_loc and len(self.pruned_pairs) > 0:
            if self.untie_pair_loc:
                for p in self.pruned_pairs:
                    self._twin_exchange(theta=params[k], wires=p)
                    k += 1
            else:
                theta_loc = params[k]
                k += 1
                for p in self.pruned_pairs:
                    self._twin_exchange(theta=theta_loc, wires=p)

        # End of circuit; params consumed up to k (should match self.n_params).
