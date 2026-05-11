from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class SAGE2MAnsatz(BaseVQEAnsatz):
    """SAGE-2M: Spin-Adapted Givens with Dual Matchings and Echoed Micro-Jastrow

    Hyperparameters
    - layers (int, default 3)
    - sparsity_s (int, default 3): top-s virtuals per occupied in sparse mixer
    - topology (str, default 'matchings'): 'matchings' (two disjoint) or 'ring'
    - use_echo (bool, default True): enable echoed micro-Jastrow around the mixer

    Notes
    - Interleaved spin wires: (p, alpha) -> 2p, (p, beta) -> 2p+1.
    - Uses qml.OrbitalRotation for spin-adapted Givens.
    - Echo micro-Jastrow implemented with qml.IsingZZ.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        sparsity_s: int = 3,
        topology: str = "matchings",
        use_echo: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Determine qubit/spatial/electron counts using allowed getters only
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_so_active = int(self.hamiltonian.get_active_spin_orbitals())
        if n_so_active <= 0 or n_so_active > n_qubits:
            n_so_active = n_qubits
        self.n_qubits = n_so_active
        self.N_sp = self.n_qubits // 2

        n_elec_active = int(self.hamiltonian.get_active_electrons())
        if n_elec_active <= 0:
            n_elec_active = int(self.hamiltonian.get_electrons())
        self.n_elec = n_elec_active

        # Occupied/virtual partition (closed-shell by index)
        self.n_occ_sp = max(0, min(self.N_sp, self.n_elec // 2))
        self.n_vir_sp = max(0, self.N_sp - self.n_occ_sp)
        self.occ_sp = list(range(self.n_occ_sp))
        self.vir_sp = list(range(self.n_occ_sp, self.N_sp))

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.sparsity_s = max(1, int(sparsity_s))
        self.topology = topology if topology in ("matchings", "ring") else "matchings"
        self.use_echo = bool(use_echo)

        # Helper for spin wires
        def spin_wires(sp_index: int) -> Tuple[int, int]:
            return 2 * sp_index, 2 * sp_index + 1

        self._spin_wires = spin_wires

        # Build dual backbone partnerings M^(1), M^(2) via nearest-by-index virtuals
        self.has_backbone = self.n_occ_sp > 0 and self.n_vir_sp > 0
        self.M1: List[Tuple[int, int]] = []  # (p in occ -> q in vir)
        self.M2: List[Tuple[int, int]] = []
        if self.has_backbone:
            vir_indices = self.vir_sp.copy()
            for p in self.occ_sp:
                # Nearest-in-index virtual for M1
                q1 = min(vir_indices, key=lambda q: abs(q - p)) if len(vir_indices) > 0 else self.n_occ_sp
                self.M1.append((p, q1))
            for p in self.occ_sp:
                # Second-nearest for M2 (exclude q1, wrap-around if needed)
                candidates = self.vir_sp.copy()
                q1 = [q for (pp, q) in self.M1 if pp == p][0]
                if len(candidates) > 1 and q1 in candidates:
                    candidates.remove(q1)
                # If only one virtual, fallback to round-robin shift by 1 modulo n_vir_sp
                if len(candidates) == 0 and self.n_vir_sp > 0:
                    q2 = self.n_occ_sp + ((p + 1) % self.n_vir_sp)
                else:
                    q2 = min(candidates, key=lambda q: abs(q - p)) if len(candidates) > 0 else self.n_occ_sp
                self.M2.append((p, q2))

        # Sparse mixer E_ov: top-s per occupied by proximity to p (index distance) with weights 1/(1+|q-p|)
        self.E_pairs: List[Tuple[int, int]] = []
        weights_tmp: List[float] = []
        if self.has_backbone:
            for p in self.occ_sp:
                ranked = sorted(self.vir_sp, key=lambda q: abs(q - p))
                keep = ranked[: min(self.sparsity_s, len(ranked))]
                for q in keep:
                    self.E_pairs.append((p, q))
                    weights_tmp.append(1.0 / (1 + abs(q - p)))
        if len(weights_tmp) > 0:
            s = float(np.sum(weights_tmp))
            self.E_weights = [w / s if s > 0 else 1.0 / len(weights_tmp) for w in weights_tmp]
        else:
            self.E_weights = []
        self.has_mixer = len(self.E_pairs) > 0

        # Intra-space connectivity
        def two_matchings(indices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            if len(indices) < 2:
                return ([], [])
            m1 = [(indices[i], indices[i + 1]) for i in range(0, len(indices) - 1, 2)]
            m2 = [(indices[i], indices[i + 1]) for i in range(1, len(indices) - 1, 2)]
            return m1, m2

        def ring_pairs(indices: List[int]) -> List[Tuple[int, int]]:
            if len(indices) < 2:
                return []
            return [(indices[i], indices[(i + 1) % len(indices)]) for i in range(len(indices))]

        if self.topology == "matchings":
            self.occ_m1, self.occ_m2 = two_matchings(self.occ_sp)
            self.vir_m1, self.vir_m2 = two_matchings(self.vir_sp)
            self.occ_ring = []
            self.vir_ring = []
        else:
            self.occ_ring = ring_pairs(self.occ_sp)
            self.vir_ring = ring_pairs(self.vir_sp)
            self.occ_m1, self.occ_m2 = ([], [])
            self.vir_m1, self.vir_m2 = ([], [])

        # Micro-Jastrow pairs T and weights (pseudo Coulomb weights 1/(1+|p-q|))
        all_pairs: List[Tuple[int, int]] = []
        all_w: List[float] = []
        for p in range(self.N_sp):
            for q in range(p + 1, self.N_sp):
                all_pairs.append((p, q))
                all_w.append(1.0 / (1 + abs(p - q)))
        t_default = self.N_sp  # top-t = N_sp
        enable_auto = False
        if len(all_w) > 0:
            wmax = float(np.max(all_w))
            wmean = float(np.mean(all_w)) if float(np.mean(all_w)) > 0 else 1.0
            enable_auto = (wmax / wmean) > 2.0
        self.T_pairs: List[Tuple[int, int]] = []
        self.T_weights: List[float] = []
        if self.use_echo and len(all_pairs) > 0 and self.N_sp >= 2 and enable_auto:
            k = max(1, min(t_default, len(all_pairs)))
            order = list(np.argsort(all_w))[::-1][:k]
            t_w = [all_w[i] for i in order]
            s = float(np.sum(t_w))
            self.T_pairs = [all_pairs[i] for i in order]
            self.T_weights = [w / s if s > 0 else 1.0 / k for w in t_w]
        self.has_echo = self.use_echo and len(self.T_pairs) > 0

        # Parameter counting per layer
        # phases (N_sp) + gamma_occ (1) + backbone thetas (n_occ_sp if backbone) + zeta (1 if echo)
        # + gamma_mix (1 if mixer) + gamma_vir (1)
        per_layer = self.N_sp + 1 + (self.n_occ_sp if self.has_backbone else 0) + (1 if self.has_echo else 0) + (1 if self.has_mixer else 0) + 1
        self.params_per_layer = per_layer
        self.n_params = self.layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGE-2M ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # Prepare closed-shell HF reference
        for r in self.occ_sp:
            wa, wb = self._spin_wires(r)
            qml.PauliX(wires=wa)
            qml.PauliX(wires=wb)

        ptr = 0
        for layer_idx in range(self.layers):
            # 1) Spin-tied spatial phases
            for r in range(self.N_sp):
                phi_r = params[ptr + r]
                wa, wb = self._spin_wires(r)
                qml.RZ(phi=phi_r, wires=wa)
                qml.RZ(phi=phi_r, wires=wb)
            ptr += self.N_sp

            # 2) Intra-space occ relaxations (matchings or ring) with shared gamma_occ
            gamma_occ = params[ptr]
            ptr += 1
            if self.topology == "matchings":
                for p, q in self.occ_m1:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_occ, wires=[pa, pb, qa, qb])
                for p, q in self.occ_m2:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_occ, wires=[pa, pb, qa, qb])
            else:
                for p, q in self.occ_ring:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_occ, wires=[pa, pb, qa, qb])

            # Backbone: M^(1) on odd layers (1-based), M^(2) on even layers
            if self.has_backbone:
                use_M2 = (layer_idx % 2 == 1)
                backbone = self.M2 if use_M2 else self.M1
                for idx_p, (p, q) in enumerate(backbone):
                    theta_p = params[ptr + idx_p]
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=theta_p, wires=[pa, pb, qa, qb])
                ptr += self.n_occ_sp

            # 3) Echoed micro-Jastrow pre (if enabled)
            if self.has_echo:
                zeta = params[ptr]
                ptr += 1
                phi_unit = zeta  # placeholder to compute per-pair phi next
                for (p, q), cw in zip(self.T_pairs, self.T_weights):
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    phi = (phi_unit * cw) / 4.0  # each ZZ term phi = zeta*cw/4 for echo half
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

            # 4) Sparse mixer with shared gamma_mix scaled by normalized weights
            if self.has_mixer:
                gamma_mix = params[ptr]
                ptr += 1
                for (p, q), w in zip(self.E_pairs, self.E_weights):
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_mix * w, wires=[pa, pb, qa, qb])

            # 5) Echoed micro-Jastrow post (repeat step 3)
            if self.has_echo:
                zeta_repeat = zeta  # same layer parameter
                for (p, q), cw in zip(self.T_pairs, self.T_weights):
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    phi = (zeta_repeat * cw) / 4.0
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

            # 6) Intra-space vir relaxations with shared gamma_vir
            gamma_vir = params[ptr]
            ptr += 1
            if self.topology == "matchings":
                for p, q in self.vir_m1:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_vir, wires=[pa, pb, qa, qb])
                for p, q in self.vir_m2:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_vir, wires=[pa, pb, qa, qb])
            else:
                for p, q in self.vir_ring:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_vir, wires=[pa, pb, qa, qb])

        # End of circuit
