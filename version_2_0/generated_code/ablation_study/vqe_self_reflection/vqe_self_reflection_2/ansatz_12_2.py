from typing import cast, List, Tuple

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HKPSJ0_3C_ABC_iSEP_APSJ_PF_FDB_pF_Ansatz(BaseVQEAnsatz):
    """HF‑Kick + per‑Occupied Star‑J Preamble; 3‑Cycle Backbone → Pair‑Doubles →
    A/B/C Independent Plaquettes → Augmented per‑Occupied Star‑J → Sparse Mixer →
    Pair‑Forest → Forest‑Diameter Bridge → pFSWAP (final HK+PSJ0‑3C‑ABC‑iSEP‑APSJ‑PF+FDB‑pF)

    Device‑independent logical design with O(N) parameters per layer.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int | None): number of layers; if None, auto = max(4, ceil(N_e/2)) clipped to [4, 8]
        mixer_density (float): ρ_m in [0,1], fraction of occ–vir pairs used by sparse mixer (default 0.5)
        apsj_k (int): Top‑k virtuals per occupied used in APSJ (default 2)
        apsj_gamma (float): [0,1] virtual–virtual link proportion in APSJ per layer (default 0.5)
        include_pfswap (bool): include two complementary pFSWAP layers per layer (default True)
        include_hf_kick (bool): include HF‑kick preamble parameter δ shared across occupied (default True)
        psj0_angle (float): fixed small preamble Jastrow angle per occupied–virtual coupling (default 0.02)
        psj0_gamma (float): [0,1] proportion for preamble virtual–virtual tie (default 0.5)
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
        psj0_angle: float = 0.02,
        psj0_gamma: float = 0.5,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Logical system sizes from Hamiltonian API (strictly via allowed getters)
        n_qubits = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active is None or n_so_active <= 0 or n_so_active > n_qubits:
            n_so_active = n_qubits
        self.n_qubits = n_so_active

        ne_active = self.hamiltonian.get_active_electrons()
        if ne_active is None or ne_active <= 0 or ne_active > self.n_qubits:
            ne_total = self.hamiltonian.get_electrons()
            ne_active = min(ne_total if ne_total is not None else self.n_qubits, self.n_qubits)
        self.n_electrons = int(ne_active)

        # Hyperparameters
        L_auto = max(4, math.ceil(self.n_electrons / 2))
        L_auto = min(8, L_auto)
        self.layers = int(L_auto if layers is None else max(1, layers))
        self.mixer_density = float(max(0.0, min(1.0, mixer_density)))
        self.apsj_k = int(max(0, apsj_k))
        self.apsj_gamma = float(max(0.0, min(1.0, apsj_gamma)))
        self.include_pfswap = bool(include_pfswap)
        self.include_hf_kick = bool(include_hf_kick)
        self.psj0_angle = float(max(0.0, psj0_angle))
        self.psj0_gamma = float(max(0.0, min(1.0, psj0_gamma)))

        # Reference partitions: occ first, then vir
        self.occ: List[int] = list(range(self.n_electrons))
        self.vir: List[int] = list(range(self.n_electrons, self.n_qubits))
        self.n_occ = len(self.occ)
        self.n_vir = len(self.vir)

        # Precompute structures
        self.backbone_cycles: List[List[Tuple[int, int]]] = self._build_backbone_3cycles()
        self.pair_quads: List[Tuple[int, int, int, int]] = self._build_pair_quads()
        self.pair_double_cycles: List[List[Tuple[int, int, int, int]]] = self._split_quads_into_3cycles(
            self.pair_quads
        )
        self.plaquette_quads: List[Tuple[int, int, int, int]] = list(self.pair_quads)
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

        # Total trainable parameters
        self.n_params = self._compute_total_params()

    # ---------- structure builders ----------
    def _build_backbone_3cycles(self) -> List[List[Tuple[int, int]]]:
        cycles: List[List[Tuple[int, int]]] = [[], [], []]
        if self.n_occ == 0 or self.n_vir == 0:
            return cycles
        for c in range(3):
            for idx, i in enumerate(self.occ):
                a = self.vir[(idx + c) % self.n_vir]
                cycles[c].append((i, a))
        return cycles

    def _build_pair_quads(self) -> List[Tuple[int, int, int, int]]:
        quads: List[Tuple[int, int, int, int]] = []
        n_pairs = min(self.n_occ // 2, self.n_vir // 2)
        for p in range(n_pairs):
            i = self.occ[2 * p]
            j = self.occ[2 * p + 1]
            a = self.vir[2 * p]
            b = self.vir[2 * p + 1]
            quads.append((i, j, a, b))
        return quads

    def _split_quads_into_3cycles(
        self, quads: List[Tuple[int, int, int, int]]
    ) -> List[List[Tuple[int, int, int, int]]]:
        cycles: List[List[Tuple[int, int, int, int]]] = [[], [], []]
        for k, q in enumerate(quads):
            cycles[k % 3].append(q)
        return cycles

    def _build_apsj_targets(self) -> List[List[int]]:
        targets: List[List[int]] = []
        if self.apsj_k <= 0 or self.n_vir == 0:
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
        # Preamble: HF-kick δ shared across occupied
        if self.include_hf_kick and self.n_occ > 0:
            total += 1
        # Per-layer parameters
        for layer in range(self.layers):
            cyc = layer % 3
            # Backbone singles: one angle per pair
            total += len(self.backbone_cycles[cyc])
            # Pair-doubles: one angle per quad subgroup this layer
            total += len(self.pair_double_cycles[cyc])
            # Plaquettes: 3 angles per plaquette (two singles + ZZ)
            total += 3 * len(self.plaquette_cycles[cyc])
            # APSJ per occupied: one angle per occupied
            total += self.n_occ
            # Sparse mixer: one angle per selected pair
            total += len(self.mixer_pairs)
            # Pair-forest on virtual chain: one angle per edge
            total += len(self.forest_edges)
            # FDB: 1 per layer if available
            total += 1 if self.has_fdb else 0
            # pFSWAP: per pair angle
            if self.include_pfswap:
                total += len(self.pfswap_pairs_even) + len(self.pfswap_pairs_odd)
        return total

    # ---------- helpers ----------
    @staticmethod
    def _fsingle(theta: float, i: int, a: int) -> None:
        # Fermionic single excitation along the chain between i and a (inclusive)
        left = min(i, a)
        right = max(i, a)
        wires = list(range(left, right + 1))
        qml.FermionicSingleExcitation(weight=theta, wires=wires)

    @staticmethod
    def _xy(theta: float, u: int, v: int) -> None:
        # XY entangler conserving excitations on two qubits
        qml.IsingXY(phi=-2.0 * theta, wires=(u, v))

    @staticmethod
    def _zz(phi: float, u: int, v: int) -> None:
        qml.IsingZZ(phi=phi, wires=(u, v))

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Implements the final HK+PSJ0‑3C‑ABC‑iSEP‑APSJ‑PF+FDB‑pF ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, flat shape (n_params,)
        """
        # Prepare Hartree–Fock reference |111..1000..0>
        if self.n_qubits > 0:
            hf_bits = qml.numpy.zeros(self.n_qubits, dtype=int)
            hf_bits[: self.n_electrons] = 1
            qml.BasisState(state=hf_bits, wires=list(range(self.n_qubits)))

        p = 0  # parameter cursor

        # Preamble: HF‑kick (shared δ on all occupied as RZ) + per‑occupied Star‑J (fixed small phases)
        if self.include_hf_kick and self.n_occ > 0:
            delta = params[p]
            p += 1
            for i in self.occ:
                qml.RZ(phi=2.0 * delta, wires=i)
        # Fixed small PSJ0 couplings (non-trainable)
        if self.psj0_angle > 0.0 and self.n_vir > 0:
            for occ_idx, i in enumerate(self.occ):
                targets = self.apsj_targets[occ_idx] if occ_idx < len(self.apsj_targets) else []
                for a in targets:
                    self._zz(phi=2.0 * self.psj0_angle, u=i, v=a)
                if len(targets) >= 2 and self.psj0_gamma > 0.0:
                    a1, a2 = targets[0], targets[1]
                    self._zz(phi=2.0 * self.psj0_gamma * self.psj0_angle, u=a1, v=a2)

        # L layered body
        for layer in range(self.layers):
            cyc = layer % 3

            # 1) Backbone singles (3-cycle matching)
            for (i, a) in self.backbone_cycles[cyc]:
                theta = params[p]
                p += 1
                self._fsingle(theta=theta, i=i, a=a)

            # 2) Pair‑doubles (seniority-zero) on disjoint quads
            for (i, j, a, b) in self.pair_double_cycles[cyc]:
                phi = params[p]
                p += 1
                qml.FermionicDoubleExcitation(weight=phi, wires1=[i, j], wires2=[a, b])

            # 3) A/B/C independent plaquettes (two singles + ZZ on virtuals)
            for (i, j, a, b) in self.plaquette_cycles[cyc]:
                eta = params[p]
                zeta = params[p + 1]
                chi = params[p + 2]
                p += 3
                self._fsingle(theta=eta, i=i, a=a)
                self._fsingle(theta=zeta, i=j, a=b)
                self._zz(phi=chi, u=a, v=b)

            # 4) APSJ (per occupied star‑J) with tied virtual–virtual via apsj_gamma
            for occ_idx, i in enumerate(self.occ):
                if self.apsj_k > 0 and self.n_vir > 0:
                    zeta_i = params[p]
                    p += 1
                    targets = self.apsj_targets[occ_idx] if occ_idx < len(self.apsj_targets) else []
                    for a in targets:
                        self._zz(phi=2.0 * zeta_i, u=i, v=a)
                    if len(targets) >= 2 and self.apsj_gamma > 0.0:
                        a1, a2 = targets[0], targets[1]
                        self._zz(phi=2.0 * self.apsj_gamma * zeta_i, u=a1, v=a2)
                else:
                    # if no APSJ targets, skip without consuming params
                    pass

            # 5) Sparse mixer (top-ρ_m occ–vir edges)
            for (i, a) in self.mixer_pairs:
                theta = params[p]
                p += 1
                self._fsingle(theta=theta, i=i, a=a)

            # 6) Pair‑forest on virtual chain (XY)
            for (u, v) in self.forest_edges:
                theta = params[p]
                p += 1
                self._xy(theta=theta, u=u, v=v)

            # 7) Forest‑Diameter Bridge (endpoints of virtual chain)
            if self.has_fdb and self.fdb_edge is not None:
                psi = params[p]
                p += 1
                self._xy(theta=psi, u=self.fdb_edge[0], v=self.fdb_edge[1])

            # 8) pFSWAP routing layers (two complementary pairings)
            if self.include_pfswap:
                for (u, v) in self.pfswap_pairs_even:
                    phi = params[p]
                    p += 1
                    qml.FermionicSWAP(phi=phi, wires=(u, v))
                for (u, v) in self.pfswap_pairs_odd:
                    phi = params[p]
                    p += 1
                    qml.FermionicSWAP(phi=phi, wires=(u, v))

        return None
