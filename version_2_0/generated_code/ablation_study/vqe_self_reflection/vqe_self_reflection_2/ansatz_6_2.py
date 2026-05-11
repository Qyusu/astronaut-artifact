from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class I3CPDBsCPAnsatz(BaseVQEAnsatz):
    """Interleaved 3‑Cycle with Pair‑Dressed Backbone and Shared Cross‑Plaquette Angles (I3C‑PDB‑sCP) — refined v2

    Structure per layer (s = ell % 3, t = (ell+1) % 3):
      - Shared dressing D_Γ(ζ_s^{(ell)}) around backbone
      - Backbone XY on matching s with per-edge angles θ_{ia}^{(ell)}, wrapped by shared fiber rotations
      - Subset S_A^(s): XY with per-edge angles φ_{ia,A}^{(ell)}, wrapped by shared fiber
      - Pair-dressed block on matching t: JZZ with per-edge angles κ_{ia}^{(ell)}, wrapped by shared (sparse) fiber
      - Cross-plaquettes on matching s with shared η_Γ^{×,(ell)} and ζ_Γ^{×,(ell)} across all plaquettes in Γ
      - Subset S_B^(s): XY with per-edge angles φ_{ia,B}^{(ell)}, wrapped by shared fiber
      - Content local phases on all qubits
      - Linear-depth ZZ tree and pFSWAP brickwork (even/odd edges)

    Notes:
      - HF reference prepared as a computational basis state with first n_act_elec qubits set to |1>.
      - All angles are real, and shared angles are per-matching (irrep) per-layer, keeping O(N·L) scaling.
      - Only allowed MolecularHamiltonian methods are used.
      - This class defines the circuit; parameter vector initialization is external to this class.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        enable_kick: bool = True,
        enable_dimer: bool = True,
        mixer_density: float = 0.5,
        cross_fraction_small: float = 1.0 / 3.0,
        cross_fraction_large: float = 0.5,
        zeta_max: float = 0.5,
        fiber_backbone: bool = True,
        fiber_SA: bool = True,
        fiber_SB: bool = True,
        fiber_pair: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_act_elec = self.hamiltonian.get_active_electrons()
        if not isinstance(n_act_elec, int) or n_act_elec <= 0:
            n_act_elec = self.hamiltonian.get_electrons()
            if not isinstance(n_act_elec, int) or n_act_elec <= 0:
                n_act_elec = min(self.n_qubits // 2, self.n_qubits)

        # Default L: clamp(ceil(eta/2), 3, 6)
        if L is None:
            L_candidate = int(math.ceil(n_act_elec / 2.0))
            self.L: int = max(3, min(6, L_candidate))
        else:
            self.L = max(1, int(L))

        # Hyperparameters
        self.enable_kick: bool = bool(enable_kick)
        self.enable_dimer: bool = bool(enable_dimer)
        self.mixer_density: float = float(mixer_density)
        self.cross_fraction_small: float = float(cross_fraction_small)
        self.cross_fraction_large: float = float(cross_fraction_large)
        self.zeta_max: float = float(zeta_max)
        self.fiber_backbone: bool = bool(fiber_backbone)
        self.fiber_SA: bool = bool(fiber_SA)
        self.fiber_SB: bool = bool(fiber_SB)
        self.fiber_pair: bool = bool(fiber_pair)

        # Deterministic occupied/virtual partition
        self.n_occ: int = max(0, min(n_act_elec, self.n_qubits))
        self.occ: List[int] = list(range(self.n_occ))
        self.vir: List[int] = list(range(self.n_occ, self.n_qubits))
        self.K: int = min(len(self.occ), len(self.vir))

        # Build 3 disjoint cyclic matchings occ[i] -> vir[(i+shift) % len(vir)]
        self.matchings: List[List[Tuple[int, int]]] = [self._build_cyclic_matching(shift=s) for s in range(3)]

        # Split each matching into S_A and S_B using mixer_density
        self.SA_by_matching: List[List[Tuple[int, int]]] = []
        self.SB_by_matching: List[List[Tuple[int, int]]] = []
        for m in range(3):
            SA, SB = self._split_subsets(self.matchings[m], self.mixer_density)
            self.SA_by_matching.append(SA)
            self.SB_by_matching.append(SB)

        # Cross-plaquettes per matching (choose disjoint pairs-of-pairs)
        frac = self.cross_fraction_small if self.n_qubits < 8 else self.cross_fraction_large
        self.plaquettes_by_matching: List[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = [
            self._build_cross_plaquettes(self.matchings[m], frac) for m in range(3)
        ]

        # Linear-depth scheduling edges (brickwork)
        self.even_edges: List[Tuple[int, int]] = [(w, w + 1) for w in range(0, self.n_qubits - 1, 2)]
        self.odd_edges: List[Tuple[int, int]] = [(w, w + 1) for w in range(1, self.n_qubits - 1, 2)]

        # Cached sizes for parameter accounting
        self.K_by_matching: List[int] = [len(self.matchings[m]) for m in range(3)]
        self.SA_sizes: List[int] = [len(self.SA_by_matching[m]) for m in range(3)]
        self.SB_sizes: List[int] = [len(self.SB_by_matching[m]) for m in range(3)]
        self.Q_by_matching: List[int] = [len(self.plaquettes_by_matching[m]) for m in range(3)]
        E1 = len(self.even_edges)
        E2 = len(self.odd_edges)

        # Parameter count
        pre_params = 0
        if self.enable_kick:
            pre_params += 3  # one delta per matching (shared)
        if self.enable_dimer and self.K > 0:
            pre_params += 2  # alpha (XY-like) and beta (ZZ) shared across initial matching

        per_layer_params = 0
        for ell in range(self.L):
            s = ell % 3
            t = (ell + 1) % 3
            K_s = self.K_by_matching[s]
            K_t = self.K_by_matching[t]
            SA_s = self.SA_sizes[s]
            SB_s = self.SB_sizes[s]
            Q_s = self.Q_by_matching[s]

            # Shared dressing
            if K_s > 0:
                per_layer_params += 1
            # Backbone per-edge + shared fiber
            per_layer_params += K_s
            if self.fiber_backbone and K_s > 0:
                per_layer_params += 4  # alpha_pre, beta_pre, gamma_post, delta_post
            # S_A block per-edge + shared fiber
            per_layer_params += SA_s
            if self.fiber_SA and SA_s > 0:
                per_layer_params += 4
            # Pair-dressed JZZ per-edge + shared sparse fiber
            per_layer_params += K_t
            if self.fiber_pair and K_t > 0:
                per_layer_params += 2  # pre/post RX
            # Cross-plaquettes shared angles (eta_cross, zeta_cross)
            if Q_s > 0:
                per_layer_params += 2
            # S_B block per-edge + shared fiber
            per_layer_params += SB_s
            if self.fiber_SB and SB_s > 0:
                per_layer_params += 4
            # Local phases
            per_layer_params += self.n_qubits
            # ZZ tree and pFSWAP brickwork
            per_layer_params += (E1 + E2)  # ZZ
            per_layer_params += (E1 + E2)  # pFSWAP

        self.n_params: int = pre_params + per_layer_params

    def _build_cyclic_matching(self, shift: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.K == 0:
            return pairs
        Lv = len(self.vir)
        for i in range(self.K):
            j = (i + shift) % Lv if Lv > 0 else 0
            pairs.append((self.occ[i], self.vir[j]))
        return pairs

    def _split_subsets(
        self, pairs: List[Tuple[int, int]], density: float
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        if not pairs:
            return [], []
        rho = max(0.0, min(1.0, float(density)))
        kA = int(math.ceil(rho * len(pairs)))
        kA = max(0, min(kA, len(pairs)))
        SA = pairs[:kA]
        SB = pairs[kA:]
        return SA, SB

    def _build_cross_plaquettes(
        self, pairs: List[Tuple[int, int]], frac: float
    ) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        if len(pairs) < 2:
            return []
        f = max(0.0, min(1.0, float(frac)))
        q_target = int(math.floor((len(pairs) // 2) * f))
        q_target = max(0, min(q_target, len(pairs) // 2))
        chosen: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        for k in range(q_target):
            chosen.append((pairs[2 * k], pairs[2 * k + 1]))
        return chosen

    def _apply_hf_reference(self) -> None:
        if self.n_qubits <= 0:
            return
        occ_bits = [1 if w < self.n_occ else 0 for w in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """I3C‑PDB‑sCP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # Prepare HF reference
        self._apply_hf_reference()

        idx = 0

        # Global HF kick: shared delta per matching
        if self.enable_kick:
            for s in range(3):
                delta = params[idx]
                idx += 1
                for (i, a) in self.matchings[s]:
                    qml.RZ(phi=delta, wires=i)
                    qml.RZ(phi=-delta, wires=a)

        # Optional dimer seeding on initial matching (shared angles)
        if self.enable_dimer and self.K > 0:
            alpha_d = params[idx]
            idx += 1
            beta_d = params[idx]
            idx += 1
            for (i, a) in self.matchings[0]:
                qml.FermionicSWAP(phi=alpha_d, wires=[i, a])
                qml.IsingZZ(phi=beta_d, wires=[i, a])

        E1 = len(self.even_edges)
        E2 = len(self.odd_edges)

        # Main interleaved layers
        for ell in range(self.L):
            s = ell % 3
            t = (ell + 1) % 3

            matching_pairs = self.matchings[s]
            K_s = len(matching_pairs)
            SA_pairs = self.SA_by_matching[s]
            SB_pairs = self.SB_by_matching[s]
            pair_set_pairs = self.matchings[t]
            cross_plaquettes = self.plaquettes_by_matching[s]

            # Shared dressing around backbone
            if K_s > 0:
                zeta = params[idx]
                idx += 1
                for (i, a) in matching_pairs:
                    qml.RZ(phi=zeta, wires=i)
                    qml.RZ(phi=-zeta, wires=a)

            # Backbone XY on matching s with shared fiber
            if self.fiber_backbone and K_s > 0:
                alpha_pre = params[idx]
                idx += 1
                beta_pre = params[idx]
                idx += 1
            for (i, a) in matching_pairs:
                if self.fiber_backbone and K_s > 0:
                    qml.RX(phi=alpha_pre, wires=i)
                    qml.RZ(phi=beta_pre, wires=i)
                    qml.RX(phi=alpha_pre, wires=a)
                    qml.RZ(phi=beta_pre, wires=a)
                theta_ia = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=theta_ia, wires=[i, a])
            if self.fiber_backbone and K_s > 0:
                gamma_post = params[idx]
                idx += 1
                delta_post = params[idx]
                idx += 1
                for (i, a) in matching_pairs:
                    qml.RZ(phi=gamma_post, wires=i)
                    qml.RX(phi=delta_post, wires=i)
                    qml.RZ(phi=gamma_post, wires=a)
                    qml.RX(phi=delta_post, wires=a)

            # S_A XY subset with shared fiber
            if SA_pairs:
                if self.fiber_SA:
                    aA = params[idx]
                    idx += 1
                    bA = params[idx]
                    idx += 1
                for (i, a) in SA_pairs:
                    if self.fiber_SA:
                        qml.RX(phi=aA, wires=i)
                        qml.RZ(phi=bA, wires=i)
                        qml.RX(phi=aA, wires=a)
                        qml.RZ(phi=bA, wires=a)
                    phiA = params[idx]
                    idx += 1
                    qml.FermionicSWAP(phi=phiA, wires=[i, a])
                if self.fiber_SA:
                    gA = params[idx]
                    idx += 1
                    dA = params[idx]
                    idx += 1
                    for (i, a) in SA_pairs:
                        qml.RZ(phi=gA, wires=i)
                        qml.RX(phi=dA, wires=i)
                        qml.RZ(phi=gA, wires=a)
                        qml.RX(phi=dA, wires=a)

            # Pair-dressed JZZ on matching t with sparse shared fiber
            if pair_set_pairs:
                if self.fiber_pair:
                    aP = params[idx]
                    idx += 1
                for (i, a) in pair_set_pairs:
                    if self.fiber_pair:
                        qml.RX(phi=aP, wires=i)
                        qml.RX(phi=aP, wires=a)
                    kappa = params[idx]
                    idx += 1
                    qml.IsingZZ(phi=kappa, wires=[i, a])
                if self.fiber_pair:
                    dP = params[idx]
                    idx += 1
                    for (i, a) in pair_set_pairs:
                        qml.RX(phi=dP, wires=i)
                        qml.RX(phi=dP, wires=a)

            # Cross-plaquettes with shared angles
            if cross_plaquettes:
                eta_cross = params[idx]
                idx += 1
                zeta_raw = params[idx]
                idx += 1
                zeta_cross = qml.numpy.clip(zeta_raw, -self.zeta_max, self.zeta_max)
                for ((i, a), (j, b)) in cross_plaquettes:
                    qml.FermionicSWAP(phi=eta_cross, wires=[i, a])
                    qml.FermionicSWAP(phi=eta_cross, wires=[j, b])
                    qml.IsingZZ(phi=zeta_cross, wires=[i, j])
                    qml.IsingZZ(phi=-zeta_cross, wires=[a, b])

            # S_B XY subset with shared fiber
            if SB_pairs:
                if self.fiber_SB:
                    aB = params[idx]
                    idx += 1
                    bB = params[idx]
                    idx += 1
                for (i, a) in SB_pairs:
                    if self.fiber_SB:
                        qml.RX(phi=aB, wires=i)
                        qml.RZ(phi=bB, wires=i)
                        qml.RX(phi=aB, wires=a)
                        qml.RZ(phi=bB, wires=a)
                    phiB = params[idx]
                    idx += 1
                    qml.FermionicSWAP(phi=phiB, wires=[i, a])
                if self.fiber_SB:
                    gB = params[idx]
                    idx += 1
                    dB = params[idx]
                    idx += 1
                    for (i, a) in SB_pairs:
                        qml.RZ(phi=gB, wires=i)
                        qml.RX(phi=dB, wires=i)
                        qml.RZ(phi=gB, wires=a)
                        qml.RX(phi=dB, wires=a)

            # Content local phases C_Γ on all qubits
            for w in range(self.n_qubits):
                varphi = params[idx]
                idx += 1
                qml.RZ(phi=varphi, wires=w)

            # ZZ tree (even/odd)
            for (u, v) in self.even_edges:
                beta_e = params[idx]
                idx += 1
                qml.IsingZZ(phi=beta_e, wires=[u, v])
            for (u, v) in self.odd_edges:
                nu_e = params[idx]
                idx += 1
                qml.IsingZZ(phi=nu_e, wires=[u, v])

            # pFSWAP brickwork (even/odd)
            for (u, v) in self.even_edges:
                eta_p = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=eta_p, wires=[u, v])
            for (u, v) in self.odd_edges:
                eta_t = params[idx]
                idx += 1
                qml.FermionicSWAP(phi=eta_t, wires=[u, v])
