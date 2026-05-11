from typing import cast, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HK3C_ABC_iSEP_APSJ_PF_FDB_pF_Ansatz(BaseVQEAnsatz):
    """HF‑Kick → 3‑Cycle Backbone → Pair‑Doubles → A/B/C Independent Square‑Plaquettes →
    Augmented per‑Occupied Star‑J → Sparse Mixer → Pair‑Forest → Forest‑Diameter Bridge → pFSWAP
    (HK‑3C‑ABC‑iSEP‑APSJ‑PF+FDB‑pF) [refined]

    Device‑independent, O(N) per‑layer gates. All parameters are real angles from the flat
    params vector provided to circuit(). This implementation uses automatic structure
    construction from counts only (no integrals required) and respects particle number.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int, optional): number of layers L; if None, set automatically as
            L_default = max(3, ceil(N_e/2)) clipped to [3, 8]. Default None
        mixer_density (float, optional): ρ_m in [0,1], fraction of occ–vir pairs in sparse mixer.
            Default 0.5
        apsj_k (int, optional): k virtuals per occupied in APSJ star. Default 2
        apsj_gamma (float, optional): link strength proportion for virtual–virtual coupling in APSJ.
            Default 0.5
        include_pfswap (bool, optional): include two complementary pFSWAP pairings per layer. Default True
        include_hf_kick (bool, optional): include a small HF‑kick coupling before layers. Default True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int | None = None,
        mixer_density: float = 0.5,
        apsj_k: int = 2,
        apsj_gamma: float = 0.5,
        include_pfswap: bool = True,
        include_hf_kick: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        n_qubits = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active is None or n_so_active <= 0 or n_so_active > n_qubits:
            n_so_active = n_qubits
        self.n_qubits = n_so_active

        # Electrons
        ne_active = self.hamiltonian.get_active_electrons()
        if ne_active is None or ne_active <= 0 or ne_active > self.n_qubits:
            ne_active = min(self.hamiltonian.get_electrons(), self.n_qubits)
        self.n_electrons = ne_active

        # Hyperparameters with safe defaults
        L_auto = max(3, math.ceil(self.n_electrons / 2))
        L_auto = max(3, min(8, L_auto))
        self.layers = int(L_auto if layers is None else max(1, layers))
        self.mixer_density = float(max(0.0, min(1.0, mixer_density)))
        self.apsj_k = int(max(0, apsj_k))
        self.apsj_gamma = float(max(0.0, min(1.0, apsj_gamma)))
        self.include_pfswap = bool(include_pfswap)
        self.include_hf_kick = bool(include_hf_kick)

        # Index partitions: |HF> is first Ne ones followed by zeros
        self.occ: List[int] = list(range(self.n_electrons))
        self.vir: List[int] = list(range(self.n_electrons, self.n_qubits))
        self.n_occ = len(self.occ)
        self.n_vir = len(self.vir)

        # Precompute interaction patterns
        self.backbone_cycles: List[List[Tuple[int, int]]] = self._build_backbone_3cycles()
        self.pair_double_quads: List[Tuple[int, int, int, int]] = self._build_pair_double_quads()
        self.pair_double_cycles: List[List[Tuple[int, int, int, int]]] = self._split_quads_into_3cycles(
            self.pair_double_quads
        )
        self.plaquette_quads: List[Tuple[int, int, int, int]] = self._build_plaquette_quads()
        self.plaquette_cycles: List[List[Tuple[int, int, int, int]]] = self._split_quads_into_3cycles(
            self.plaquette_quads
        )
        self.apsj_targets: List[List[int]] = self._build_apsj_targets()
        self.k_mixer = int(math.ceil(self.mixer_density * min(self.n_occ, self.n_vir)))
        self.mixer_pairs: List[Tuple[int, int]] = self._build_mixer_pairs(self.k_mixer)
        self.forest_edges: List[Tuple[int, int]] = (
            [(self.vir[t], self.vir[t + 1]) for t in range(max(0, self.n_vir - 1))]
            if self.n_vir >= 2
            else []
        )
        self.has_fdb = self.n_vir >= 2
        self.fdb_edge: Tuple[int, int] | None = (
            (self.vir[0], self.vir[-1]) if self.has_fdb else None
        )
        self.pfswap_pairs_even: List[Tuple[int, int]] = [
            (q, q + 1) for q in range(0, max(0, self.n_qubits - 1), 2)
        ]
        self.pfswap_pairs_odd: List[Tuple[int, int]] = [
            (q, q + 1) for q in range(1, max(0, self.n_qubits - 1), 2)
        ]

        # Parameter count (kick + per-layer)
        self.n_params = self._compute_total_params()

    # ---------- builders ----------
    def _build_backbone_3cycles(self) -> List[List[Tuple[int, int]]]:
        # Greedy cyclic pairing: for each cycle c, pair i in occ to vir[(i+c) % n_vir]
        cycles: List[List[Tuple[int, int]]] = [[], [], []]
        if self.n_occ == 0 or self.n_vir == 0:
            return cycles
        for c in range(3):
            for idx, i in enumerate(self.occ):
                a = self.vir[(idx + c) % self.n_vir]
                cycles[c].append((i, a))
        return cycles

    def _build_pair_double_quads(self) -> List[Tuple[int, int, int, int]]:
        # Form quads (i,j -> a,b) by chunking pairs in occ and vir
        quads: List[Tuple[int, int, int, int]] = []
        n_pairs = min(self.n_occ // 2, self.n_vir // 2)
        for p in range(n_pairs):
            i = self.occ[2 * p]
            j = self.occ[2 * p + 1]
            a = self.vir[2 * p]
            b = self.vir[2 * p + 1]
            quads.append((i, j, a, b))
        return quads

    def _build_plaquette_quads(self) -> List[Tuple[int, int, int, int]]:
        # Use same construction as pair doubles for disjoint square plaquettes
        return list(self._build_pair_double_quads())

    def _split_quads_into_3cycles(
        self, quads: List[Tuple[int, int, int, int]]
    ) -> List[List[Tuple[int, int, int, int]]]:
        cycles: List[List[Tuple[int, int, int, int]]] = [[], [], []]
        for k, q in enumerate(quads):
            cycles[k % 3].append(q)
        return cycles

    def _build_apsj_targets(self) -> List[List[int]]:
        # For each occupied, choose top-k virtuals by cyclic index
        targets: List[List[int]] = []
        if self.n_vir == 0 or self.apsj_k <= 0:
            return [[] for _ in self.occ]
        for idx, _i in enumerate(self.occ):
            chosen: List[int] = []
            for t in range(min(self.apsj_k, self.n_vir)):
                chosen.append(self.vir[(idx + t) % self.n_vir])
            targets.append(chosen)
        return targets

    def _build_mixer_pairs(self, k: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ == 0 or self.n_vir == 0 or k <= 0:
            return pairs
        for t in range(k):
            i = self.occ[t % self.n_occ]
            a = self.vir[t % self.n_vir]
            pairs.append((i, a))
        return pairs

    def _compute_total_params(self) -> int:
        total = 0
        # HF-kick
        if self.include_hf_kick and self.n_occ > 0 and self.n_vir > 0:
            total += 1
        # per-layer
        for layer in range(self.layers):
            cyc = layer % 3
            # Backbone
            total += len(self.backbone_cycles[cyc])
            # Pair-doubles (one subgroup per layer)
            total += len(self.pair_double_cycles[cyc])
            # Plaquettes (3 params each)
            total += 3 * len(self.plaquette_cycles[cyc])
            # APSJ: one param per occupied
            total += self.n_occ
            # Mixer
            total += len(self.mixer_pairs)
            # Pair-forest
            total += len(self.forest_edges)
            # FDB
            total += 1 if self.has_fdb else 0
            # pFSWAP
            if self.include_pfswap:
                total += len(self.pfswap_pairs_even) + len(self.pfswap_pairs_odd)
        return total

    # ---------- gate primitives ----------
    @staticmethod
    def _XY(theta: float, wires: Tuple[int, int]) -> None:
        # XY(theta) = exp[-i theta/2 (XX+YY)] = IsingXY(phi=-2 theta)
        qml.IsingXY(phi=-2.0 * theta, wires=wires)

    @staticmethod
    def _JZZ(phi: float, wires: Tuple[int, int]) -> None:
        # JZZ(phi) = exp[-i phi/2 ZZ]
        qml.IsingZZ(phi=phi, wires=wires)

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK‑3C‑ABC‑iSEP‑APSJ‑PF+FDB‑pF [refined] ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        # 1) Prepare HF determinant |111..1000..0>
        if self.n_qubits > 0:
            hf_bits = qml.numpy.zeros(self.n_qubits, dtype=int)
            hf_bits[: self.n_electrons] = 1
            qml.BasisState(state=hf_bits, wires=list(range(self.n_qubits)))

        p = 0  # running index into params

        # 2) HF‑kick (small number‑conserving mix near Fermi boundary)
        if self.include_hf_kick and self.n_occ > 0 and self.n_vir > 0:
            i_k = self.occ[-1]
            a_k = self.vir[0]
            theta_k = params[p]
            p += 1
            self._XY(theta=theta_k, wires=(i_k, a_k))

        # 3) L layers of the Trial‑8 backbone with refinements
        for layer in range(self.layers):
            cyc = layer % 3
            # 3a) Backbone singles (IsingXY on 3‑cycle matching)
            for (i, a) in self.backbone_cycles[cyc]:
                theta = params[p]
                p += 1
                self._XY(theta=theta, wires=(i, a))

            # 3b) Pair‑doubles (DoubleExcitation on 3‑cycle subset)
            for (i, j, a, b) in self.pair_double_cycles[cyc]:
                phi = params[p]
                p += 1
                # |1100> <-> |0011| on [i,j,a,b]
                qml.DoubleExcitation(phi=phi, wires=[i, j, a, b])

            # 3c) A/B/C Independent Square‑Plaquettes
            for (i, j, a, b) in self.plaquette_cycles[cyc]:
                eta = params[p]
                zeta = params[p + 1]
                chi = params[p + 2]
                p += 3
                # two independent XY edges and a density ZZ on virtuals
                self._XY(theta=eta, wires=(i, a))
                self._XY(theta=zeta, wires=(j, b))
                self._JZZ(phi=chi, wires=(a, b))

            # 3d) APSJ: per‑occupied star‑Jastrow with tied link via gamma
            for occ_idx, i in enumerate(self.occ):
                if self.apsj_k > 0 and self.n_vir > 0:
                    zeta_i = params[p]
                    p += 1
                    targets = self.apsj_targets[occ_idx] if occ_idx < len(self.apsj_targets) else []
                    # occupied–virtual couplings
                    for a in targets:
                        self._JZZ(phi=zeta_i, wires=(i, a))
                    # virtual–virtual link (first two only) tied by gamma
                    if len(targets) >= 2 and self.apsj_gamma > 0.0:
                        a1, a2 = targets[0], targets[1]
                        self._JZZ(phi=self.apsj_gamma * zeta_i, wires=(a1, a2))
                else:
                    # still consume the per‑occupied parameter slot if k==0? No params when k==0
                    pass

            # 3e) Sparse mixer (top‑k occ–vir edges)
            for (i, a) in self.mixer_pairs:
                theta = params[p]
                p += 1
                self._XY(theta=theta, wires=(i, a))

            # 3f) Pair‑forest on virtual space (chain edges)
            for (u, v) in self.forest_edges:
                theta = params[p]
                p += 1
                self._XY(theta=theta, wires=(u, v))

            # 3g) Forest‑Diameter Bridge (end‑to‑end virtuals)
            if self.has_fdb and self.fdb_edge is not None:
                psi = params[p]
                p += 1
                self._XY(theta=psi, wires=self.fdb_edge)

            # 3h) pFSWAP: two complementary pairings over all qubits
            if self.include_pfswap:
                for (u, v) in self.pfswap_pairs_even:
                    phi = params[p]
                    p += 1
                    qml.FermionicSWAP(phi=phi, wires=(u, v))
                for (u, v) in self.pfswap_pairs_odd:
                    phi = params[p]
                    p += 1
                    qml.FermionicSWAP(phi=phi, wires=(u, v))

        # End of ansatz
        return None
