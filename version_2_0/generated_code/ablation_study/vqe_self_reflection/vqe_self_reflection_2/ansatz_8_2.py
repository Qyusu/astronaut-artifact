from typing import List, Tuple, Optional, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HKPSJ3CiSEPTV2Ansatz(BaseVQEAnsatz):
    """HK-PSJ-3C-iSEP-PT (Refined v2) ansatz.

    Preamble: HF-kick singles then global star-J (RZZ).
    Layered body: 3-cycle backbone singles, pair doubles, independent square plaquettes
    (with ZZ diagonal phase), per-wire Z phases, per-layer star-J, post-mix singles,
    pair-tree mixing across pair nodes, and two pFSWAP sweeps.

    All trainable parameters are single real angles. The construction is O(N) per layer
    and independent of device qubit count beyond the active-space size.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = 4,
        rho_m: float = 0.5,
        top_k_star: int = 2,
        delta0: float = 0.02,
        zeta0: float = 0.02,
        compilation_mode: str = "ancilla_parity",
        localization: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
            if nelec <= 0:
                raise ValueError
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))

        # Simple occ/vir split (aggregate single irrep)
        self.occ: List[int] = list(range(nelec))
        self.vir: List[int] = list(range(nelec, self.n_qubits))
        self.n_occ = len(self.occ)
        self.n_vir = len(self.vir)

        # Depth and mixer density
        self.L = int(L) if L is not None else 4
        self.L = max(0, self.L)
        rho_eff = 0.25 if (self.n_occ + self.n_vir) > 40 else float(rho_m)
        k = int(np.ceil(rho_eff * min(self.n_occ, self.n_vir))) if min(self.n_occ, self.n_vir) > 0 else 0
        self.k_mixer = max(0, k)

        # Mixer edges (one-time selection, cyclic pairing)
        self.mixer_edges: List[Tuple[int, int]] = []
        if self.k_mixer > 0 and self.n_occ > 0 and self.n_vir > 0:
            for t in range(self.k_mixer):
                i = self.occ[t % self.n_occ]
                a = self.vir[(t + (t // max(1, self.n_occ))) % self.n_vir]
                self.mixer_edges.append((i, a))

        # Star-J edges per occupied with top-k virtual neighbors (cyclic)
        self.star_edges: List[Tuple[int, int]] = []
        if self.n_occ > 0 and self.n_vir > 0:
            tk = max(1, int(top_k_star))
            for i in self.occ:
                for s in range(min(tk, self.n_vir)):
                    a = self.vir[(i + s) % self.n_vir]
                    e = (i, a)
                    if e not in self.star_edges:
                        self.star_edges.append(e)
        # Normalized star weights (index-locality heuristic)
        raw_w = [1.0 / (1.0 + abs(a - i)) for (i, a) in self.star_edges] if len(self.star_edges) > 0 else []
        if len(raw_w) > 0:
            mean_w = float(np.mean(raw_w)) if np.mean(raw_w) != 0 else 1.0
            self.star_weights: List[float] = [float(w / mean_w) for w in raw_w]
        else:
            self.star_weights = []

        # Pair list (disjoint pairs of occ and vir)
        Q = min(self.n_occ // 2, self.n_vir // 2)
        self.pairs: List[Tuple[int, int, int, int]] = []
        for t in range(Q):
            i = self.occ[2 * t]
            j = self.occ[2 * t + 1]
            a = self.vir[2 * t]
            b = self.vir[2 * t + 1]
            self.pairs.append((i, j, a, b))

        # Pair-tree edges: link adjacent pair nodes
        self.pair_tree_edges: List[Tuple[int, int]] = [(u, u + 1) for u in range(max(0, len(self.pairs) - 1))]

        # pFSWAP edge lists
        self.even_pairs: List[Tuple[int, int]] = [(w, w + 1) for w in range(0, max(0, self.n_qubits - 1), 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(w, w + 1) for w in range(1, max(0, self.n_qubits - 1), 2)]

        # Preamble strengths
        self.delta0: float = float(delta0)
        self.zeta0: float = float(zeta0)
        self.compilation_mode: str = str(compilation_mode)
        self.localization: bool = bool(localization)

        # Parameter accounting per layer
        singles_backbone = len(self.mixer_edges)
        doubles_count = len(self.pairs)
        plaquette_count = 3 * len(self.pairs)  # eta, zeta, chi per plaquette
        localz_count = self.n_qubits
        jstar_scale = 1
        singles_postmix = len(self.mixer_edges)
        pairtree_count = len(self.pair_tree_edges)  # one angle per pair edge
        pfswap_global = 2  # two sweeps

        self._per_layer_params = (
            singles_backbone
            + doubles_count
            + plaquette_count
            + localz_count
            + jstar_scale
            + singles_postmix
            + pairtree_count
            + pfswap_global
        )
        self.n_params = int(self.L * self._per_layer_params)

    def _prepare_hf(self) -> None:
        """Prepare Hartree-Fock reference (fill first n_occ qubits)."""
        if self.n_qubits <= 0:
            return
        bits = np.zeros(self.n_qubits, dtype=int)
        for i in range(self.n_occ):
            bits[i] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    def _preamble(self) -> None:
        """HF-kick first, then global star-J."""
        # HF-kick singles
        if self.n_occ > 0 and self.n_vir > 0 and self.delta0 != 0.0:
            for t, i in enumerate(self.occ):
                a = self.vir[t % self.n_vir]
                qml.SingleExcitation(phi=self.delta0, wires=[i, a])
        # Optional minimal dimer when |occ|=|vir|=1
        if self.n_occ == 1 and self.n_vir == 1:
            i = self.occ[0]
            a = self.vir[0]
            qml.SingleExcitation(phi=0.02, wires=[i, a])
        # Global star-J with small base scale
        for (edge, w) in zip(self.star_edges, self.star_weights):
            qml.IsingZZ(phi=self.zeta0 * float(w), wires=edge)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK-PSJ-3C-iSEP-PT-v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Reference state
        self._prepare_hf()
        # Preamble
        self._preamble()

        if self.L <= 0 or self.n_params == 0:
            return

        p = params
        ptr = 0

        for _layer in range(self.L):
            # 3-cycle backbone singles
            if len(self.mixer_edges) > 0:
                for color in (0, 1, 2):
                    for idx, (i, a) in enumerate(self.mixer_edges):
                        if idx % 3 == color:
                            phi = p[ptr]
                            ptr += 1
                            qml.SingleExcitation(phi=phi, wires=[i, a])
            # Pair doubles
            for (i, j, a, b) in self.pairs:
                phi = p[ptr]
                ptr += 1
                qml.DoubleExcitation(phi=phi, wires=[i, j, a, b])
            # Independent square plaquettes per pair: (XY(i,a), XY(j,b)), ZZ diag, then cross XY(i,b), XY(j,a)
            for (i, j, a, b) in self.pairs:
                eta = p[ptr]
                ptr += 1
                zeta_p = p[ptr]
                ptr += 1
                chi = p[ptr]
                ptr += 1
                qml.SingleExcitation(phi=eta, wires=[i, a])
                qml.SingleExcitation(phi=eta, wires=[j, b])
                qml.IsingZZ(phi=zeta_p, wires=[i, j])
                qml.IsingZZ(phi=-zeta_p, wires=[a, b])
                qml.SingleExcitation(phi=chi, wires=[i, b])
                qml.SingleExcitation(phi=chi, wires=[j, a])
            # Local Z phases
            for w in range(self.n_qubits):
                phi = p[ptr]
                ptr += 1
                qml.RZ(phi=phi, wires=w)
            # Per-layer star-J (global scale across preselected edges)
            z_star = p[ptr]
            ptr += 1
            for (edge, w) in zip(self.star_edges, self.star_weights):
                qml.IsingZZ(phi=z_star * float(w), wires=edge)
            # Post-mix singles (U_mix)
            for (i, a) in self.mixer_edges:
                phi = p[ptr]
                ptr += 1
                qml.SingleExcitation(phi=phi, wires=[i, a])
            # Pair-tree mixing over adjacent pair nodes using cross bridges
            for e_idx, (u, v) in enumerate(self.pair_tree_edges):
                omega = p[ptr]
                ptr += 1
                i1, j1, a1, b1 = self.pairs[u]
                i2, j2, a2, b2 = self.pairs[v]
                qml.SingleExcitation(phi=omega, wires=[i1, b2])
                qml.SingleExcitation(phi=omega, wires=[j1, a2])
            # pFSWAP sweeps
            phi_s1 = p[ptr]
            ptr += 1
            for (u, v) in self.even_pairs:
                qml.FermionicSWAP(phi=phi_s1, wires=[u, v])
            phi_s2 = p[ptr]
            ptr += 1
            for (u, v) in self.odd_pairs:
                qml.FermionicSWAP(phi=phi_s2, wires=[u, v])

        return
