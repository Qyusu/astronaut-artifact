from typing import List, Tuple, Optional, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PSJHK3CSEPTV2Ansatz(BaseVQEAnsatz):
    """PSJ-HK-3C-SEP-PT (refined v2) ansatz.

    - Preamble: star-J (RZZ) with small fixed weight, HF-kick singles.
    - L layered blocks with 3-color backbone singles, pair doubles, plaquette exchanges,
      local Z phases, star-Jastrow, a simple pair-tree (RZZ on occ chain), and two pFSWAP sweeps.

    Defaults target good accuracy while remaining device-agnostic and qubit-count independent.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        rho_m: float = 0.5,  # mixer density
        top_k_star: int = 2,  # J* neighbors per occupied
        delta_kick: float = 0.02,  # HF-kick angle (fixed preamble)
        zeta0: float = 0.02,  # preamble star-J fixed scale
        compilation_mode: str = "ancilla_parity",  # placeholder knob
        localization: bool = True,  # placeholder knob
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use active space if available)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
            if n_so <= 0:
                raise ValueError
        except Exception:
            try:
                n_so = int(self.hamiltonian.get_spin_orbitals())
            except Exception:
                n_so = self.n_qubits
        n_so = max(self.n_qubits, n_so)  # ensure consistency with qubits

        try:
            nelec = int(self.hamiltonian.get_active_electrons())
            if nelec <= 0:
                raise ValueError
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(0, min(nelec, self.n_qubits))

        # Occ/vir partition (single irrep aggregate by default)
        self.occ: List[int] = list(range(nelec))
        self.vir: List[int] = list(range(nelec, self.n_qubits))
        self.n_occ = len(self.occ)
        self.n_vir = len(self.vir)

        # Auto depth L
        n_active_pairs = self.n_occ * self.n_vir
        if L is None:
            L_auto = int(np.clip(int(np.ceil(0.35 * n_active_pairs)), 3, 6)) if n_active_pairs > 0 else 3
            self.L = L_auto
        else:
            self.L = int(L)
        self.L = max(0, self.L)

        # Mixer size k (per layer singles)
        rho_eff = 0.25 if self.n_occ + self.n_vir > 40 else rho_m
        k = int(np.ceil(rho_eff * min(self.n_occ, self.n_vir))) if min(self.n_occ, self.n_vir) > 0 else 0
        self.k_mixer = max(0, k)

        # Precompute edge selections
        self.mixer_edges: List[Tuple[int, int]] = []
        if self.k_mixer > 0:
            for i in range(self.k_mixer):
                oi = self.occ[i % self.n_occ]
                ai = self.vir[i % self.n_vir]
                self.mixer_edges.append((oi, ai))

        # Star-J edges (per occupied, top_k_star virtual neighbors, cyclic)
        self.star_edges: List[Tuple[int, int]] = []
        if self.n_occ > 0 and self.n_vir > 0:
            tk = max(1, int(top_k_star))
            for oi in self.occ:
                for t in range(min(tk, self.n_vir)):
                    ai = self.vir[(oi + t) % self.n_vir]
                    e = (oi, ai)
                    if e not in self.star_edges:
                        self.star_edges.append(e)
        # Star weights ~ 1/(1+distance) normalized to mean 1
        star_w = []
        for (i, a) in self.star_edges:
            w = 1.0 / (1.0 + float(abs(a - i)))
            star_w.append(w)
        if len(star_w) == 0:
            self.star_weights = []
        else:
            mean_w = float(np.mean(star_w)) if np.mean(star_w) != 0 else 1.0
            self.star_weights = [float(w / mean_w) for w in star_w]

        # Pairs for doubles/plaquettes (greedy, index-wise)
        Q = min(self.n_occ // 2, self.n_vir // 2)
        self.pairs: List[Tuple[int, int, int, int]] = []
        for t in range(Q):
            i = self.occ[2 * t]
            j = self.occ[2 * t + 1]
            a = self.vir[2 * t]
            b = self.vir[2 * t + 1]
            self.pairs.append((i, j, a, b))

        # Pair-tree edges (simple chain over occupied)
        self.occ_tree_edges: List[Tuple[int, int]] = [(self.occ[u], self.occ[u + 1]) for u in range(max(0, self.n_occ - 1))]

        # pFSWAP sweep pairs
        self.even_pairs: List[Tuple[int, int]] = [(w, w + 1) for w in range(0, max(0, self.n_qubits - 1), 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(w, w + 1) for w in range(1, max(0, self.n_qubits - 1), 2)]

        # Preamble constants
        self.delta_kick: float = float(delta_kick)
        self.zeta0: float = float(zeta0)
        self.compilation_mode: str = str(compilation_mode)
        self.localization: bool = bool(localization)

        # Parameter count per layer
        singles_per_layer = len(self.mixer_edges)  # 3-color scheduling but still k angles per layer
        doubles_per_layer = len(self.pairs)        # DoubleExcitation
        plaquette_per_layer = len(self.pairs)      # cross SingleExcitations with one shared angle
        localz_per_layer = self.n_qubits           # RZ on all wires
        jstar_per_layer = 1                        # one global scale per layer
        pairtree_per_layer = max(0, self.n_occ - 1)  # RZZ along occ chain
        pfswap_per_layer = 2                       # two global phases for two sweeps

        self._per_layer_params = (
            singles_per_layer
            + doubles_per_layer
            + plaquette_per_layer
            + localz_per_layer
            + jstar_per_layer
            + pairtree_per_layer
            + pfswap_per_layer
        )

        self.n_params = int(self.L * self._per_layer_params)

    def _prepare_hf(self) -> None:
        """Prepare Hartree-Fock reference: fill first n_occ spin-orbitals."""
        if self.n_qubits <= 0:
            return
        bits = np.zeros(self.n_qubits, dtype=int)
        for i in range(self.n_occ):
            bits[i] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

    def _preamble(self) -> None:
        """Apply fixed preamble: small star-J RZZ and HF kick singles."""
        # star-J0
        for (e, w) in zip(self.star_edges, self.star_weights):
            qml.IsingZZ(phi=self.zeta0 * float(w), wires=e)
        # HF-kick singles: for each occupied, nearest virtual (cyclic)
        if self.n_vir > 0 and self.n_occ > 0 and abs(self.delta_kick) > 0:
            for idx, oi in enumerate(self.occ):
                ai = self.vir[idx % self.n_vir]
                qml.SingleExcitation(phi=self.delta_kick, wires=[oi, ai])
        # Optional tiny dimer block when minimal (|occ|=|vir|=1)
        if self.n_occ == 1 and self.n_vir == 1:
            oi = self.occ[0]
            ai = self.vir[0]
            qml.SingleExcitation(phi=0.02, wires=[oi, ai])
            qml.IsingZZ(phi=0.02, wires=[oi, ai])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PSJ-HK-3C-SEP-PT-v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # HF reference
        self._prepare_hf()

        # Fixed preamble
        self._preamble()

        # Early exit if no layers/params
        if self.L <= 0 or self.n_params == 0:
            return

        p = params  # do not reassign; alias for readability
        ptr = 0

        # Layered block
        for _layer in range(self.L):
            # 3-color backbone singles (parameter per selected edge)
            if len(self.mixer_edges) > 0:
                # color classes by index mod 3
                for color in (0, 1, 2):
                    for idx, (i, a) in enumerate(self.mixer_edges):
                        if idx % 3 == color:
                            phi = p[ptr]
                            ptr += 1
                            qml.SingleExcitation(phi=phi, wires=[i, a])
            # Pair doubles (DoubleExcitation)
            for (i, j, a, b) in self.pairs:
                phi = p[ptr]
                ptr += 1
                qml.DoubleExcitation(phi=phi, wires=[i, j, a, b])
            # Per-plaquette square-exchange (cross XY with single angle)
            for (i, j, a, b) in self.pairs:
                eta = p[ptr]
                ptr += 1
                qml.SingleExcitation(phi=eta, wires=[i, b])
                qml.SingleExcitation(phi=-eta, wires=[j, a])
            # Local Z phases on all wires
            for w in range(self.n_qubits):
                phi = p[ptr]
                ptr += 1
                qml.RZ(phi=phi, wires=w)
            # J_star per layer: one global scale times normalized weights
            if len(self.star_edges) > 0:
                zeta_star = p[ptr]
                ptr += 1
                for (e, w) in zip(self.star_edges, self.star_weights):
                    qml.IsingZZ(phi=zeta_star * float(w), wires=e)
            else:
                # still consume parameter to keep layout consistent
                zeta_star = p[ptr]
                ptr += 1
                _ = zeta_star  # no-op
            # Pair-tree (RZZ along occupied chain)
            for (u, v) in self.occ_tree_edges:
                theta = p[ptr]
                ptr += 1
                qml.IsingZZ(phi=theta, wires=[u, v])
            # pFSWAP sweeps (two global phases)
            if len(self.even_pairs) > 0:
                phi_s1 = p[ptr]
                ptr += 1
                for (u, v) in self.even_pairs:
                    qml.FermionicSWAP(phi=phi_s1, wires=[u, v])
            else:
                phi_s1 = p[ptr]
                ptr += 1
                _ = phi_s1
            if len(self.odd_pairs) > 0:
                phi_s2 = p[ptr]
                ptr += 1
                for (u, v) in self.odd_pairs:
                    qml.FermionicSWAP(phi=phi_s2, wires=[u, v])
            else:
                phi_s2 = p[ptr]
                ptr += 1
                _ = phi_s2

        # End of circuit
        return
