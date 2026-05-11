from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class SABREXAnsatz(BaseVQEAnsatz):
    """SABRE-X: Spin-Adapted Backbone with Relaxation and Energy-weighted Mixer

    Hyperparameters
    - layers (int, default 3): number of layers
    - sparsity_s (int, default 3): top-s virtual partners per occupied for mixer
    - use_jastrow (str|bool, default 'auto'): 'auto', True, or False
    - intra_topology (str, default 'ring'): 'ring' or 'matchings'

    Notes
    - Uses spin-adapted operations preserving electron number and Sz.
    - Wire convention: interleaved spin-orbitals per spatial orbital: [pα, pβ] -> wires [2p, 2p+1].
    - Uses qml.OrbitalRotation for spin-adapted Givens and qml.IsingZZ for Jastrow channel.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        sparsity_s: int = 3,
        use_jastrow: Optional[bool | str] = "auto",
        intra_topology: str = "ring",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Determine spin-orbital and electron counts using allowed getters only
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_so_active = int(self.hamiltonian.get_active_spin_orbitals())
        if n_so_active <= 0 or n_so_active > n_qubits:
            n_so_active = n_qubits
        self.n_qubits = n_so_active
        self.N_sp = self.n_qubits // 2  # number of spatial orbitals

        n_elec_active = int(self.hamiltonian.get_active_electrons())
        if n_elec_active <= 0:
            n_elec_active = int(self.hamiltonian.get_electrons())
        self.n_elec = n_elec_active

        # Occ/vir partition assuming closed-shell ordering in energy by index
        self.n_occ_sp = max(0, min(self.N_sp, self.n_elec // 2))
        self.n_vir_sp = max(0, self.N_sp - self.n_occ_sp)
        self.occ_sp = list(range(self.n_occ_sp))
        self.vir_sp = list(range(self.n_occ_sp, self.N_sp))

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.sparsity_s = max(1, int(sparsity_s))
        self.intra_topology = intra_topology if intra_topology in ("ring", "matchings") else "ring"
        self.use_jastrow_mode = use_jastrow if use_jastrow in (True, False, "auto") else "auto"

        # Precompute wire helper
        def spin_wires(sp_index: int) -> Tuple[int, int]:
            return 2 * sp_index, 2 * sp_index + 1

        self._spin_wires = spin_wires

        # Backbone mapping q*(p): nearest-in-index virtual (round-robin if needed)
        self.has_backbone = self.n_occ_sp > 0 and self.n_vir_sp > 0
        self.qstar: List[int] = []
        if self.has_backbone:
            for p in self.occ_sp:
                if self.n_vir_sp > 0:
                    q = self.n_occ_sp + (p % self.n_vir_sp)
                else:
                    q = self.n_occ_sp  # dummy, unused
                self.qstar.append(q)

        # Mixer E selection: top-s virtuals nearest to q*(p) by index distance; weights ~ 1/(1+|dq|)
        self.E_pairs: List[Tuple[int, int]] = []  # (p in occ, q in vir)
        E_weights: List[float] = []
        if self.has_backbone:
            for p in self.occ_sp:
                qbase = self.qstar[p]
                # rank virtuals by |q - qbase|
                vir_candidates = list(self.vir_sp)
                vir_candidates.sort(key=lambda q: abs(q - qbase))
                keep = vir_candidates[: min(self.sparsity_s, len(vir_candidates))]
                for q in keep:
                    self.E_pairs.append((p, q))
                    E_weights.append(1.0 / (1 + abs(q - qbase)))
        # Normalize weights
        if len(E_weights) > 0:
            wsum = float(np.sum(E_weights))
            self.E_weights = [w / wsum if wsum > 0 else 1.0 / len(E_weights) for w in E_weights]
        else:
            self.E_weights = []
        self.has_mixer = len(self.E_pairs) > 0

        # Intra-space topology pairs for occ and vir
        def ring_pairs(indices: List[int]) -> List[Tuple[int, int]]:
            if len(indices) < 2:
                return []
            return [(indices[i], indices[(i + 1) % len(indices)]) for i in range(len(indices))]

        def matching_pairs(indices: List[int]) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
            if len(indices) < 2:
                return ([], [])
            m1 = [(indices[i], indices[i + 1]) for i in range(0, len(indices) - 1, 2)]
            m2 = [(indices[i], indices[i + 1]) for i in range(1, len(indices) - 1, 2)]
            return m1, m2

        if self.intra_topology == "ring":
            self.occ_pairs_ring = ring_pairs(self.occ_sp)
            self.vir_pairs_ring = ring_pairs(self.vir_sp)
            self.occ_matchings = None
            self.vir_matchings = None
        else:
            self.occ_pairs_ring = []
            self.vir_pairs_ring = []
            self.occ_matchings = matching_pairs(self.occ_sp)
            self.vir_matchings = matching_pairs(self.vir_sp)

        # Jastrow pair selection T with pseudo Coulomb weights c_pq ~ 1/(1+|p-q|)
        # Auto enable if max/mean > 2 (based on pseudo weights)
        all_pairs: List[Tuple[int, int]] = []
        all_weights: List[float] = []
        for p in range(self.N_sp):
            for q in range(p + 1, self.N_sp):
                all_pairs.append((p, q))
                all_weights.append(1.0 / (1 + abs(p - q)))
        enable_jastrow_auto = False
        if len(all_weights) > 0:
            wmax = float(np.max(all_weights))
            wmean = float(np.mean(all_weights)) if np.mean(all_weights) > 0 else 1.0
            enable_jastrow_auto = (wmax / wmean) > 2.0
        if self.use_jastrow_mode == True:
            self.has_jastrow = True
        elif self.use_jastrow_mode == False:
            self.has_jastrow = False
        else:
            self.has_jastrow = enable_jastrow_auto and (self.N_sp >= 2)

        t_default = self.N_sp  # default t = N_sp
        self.T_pairs: List[Tuple[int, int]] = []
        self.T_weights: List[float] = []
        if self.has_jastrow and len(all_pairs) > 0:
            t_keep = max(1, min(t_default, len(all_pairs)))
            # pick top-t by weight
            top_idx = np.argsort(all_weights)[::-1][:t_keep]
            t_weights = [all_weights[i] for i in top_idx]
            wsum = float(np.sum(t_weights))
            self.T_pairs = [all_pairs[i] for i in top_idx]
            self.T_weights = [w / wsum if wsum > 0 else 1.0 / t_keep for w in t_weights]
        # If disabled or empty, ensure lists are empty
        if not self.has_jastrow:
            self.T_pairs = []
            self.T_weights = []

        # Parameter counting: per layer
        # per-layer: N_sp phases + 2 (gamma_occ, gamma_vir) + n_occ_sp backbone thetas (if has_backbone)
        #          + 1 gamma_mix (if has_mixer) + 1 zeta (if has_jastrow)
        self.params_per_layer = (
            self.N_sp
            + 2
            + (self.n_occ_sp if self.has_backbone else 0)
            + (1 if self.has_mixer else 0)
            + (1 if self.has_jastrow else 0)
        )
        self.n_params = self.layers * self.params_per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SABRE-X ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign this variable.
        """
        # Prepare closed-shell HF reference |Φ_HF>: fill first n_occ_sp spatial orbitals with α and β
        for r in self.occ_sp:
            wa, wb = self._spin_wires(r)
            qml.PauliX(wires=wa)
            qml.PauliX(wires=wb)

        # Apply L layers
        ptr = 0
        for _ in range(self.layers):
            # 1) Spatial phases RZ on both spins (tied)
            for r in range(self.N_sp):
                phi_r = params[ptr + r]
                wa, wb = self._spin_wires(r)
                qml.RZ(phi=phi_r, wires=wa)
                qml.RZ(phi=phi_r, wires=wb)
            ptr += self.N_sp

            # 2) Intra-space occ relaxation: spin-adapted Givens with shared angle gamma_occ
            gamma_occ = params[ptr]
            ptr += 1
            if self.intra_topology == "ring":
                for p, q in self.occ_pairs_ring:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_occ, wires=[pa, pb, qa, qb])
            else:
                m1, m2 = self.occ_matchings if self.occ_matchings is not None else ([], [])
                for p, q in m1:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_occ, wires=[pa, pb, qa, qb])
                for p, q in m2:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_occ, wires=[pa, pb, qa, qb])

            # 3) Backbone occ-vir U_S with per-occupied theta_p
            gamma_vir = params[ptr]
            ptr += 1
            if self.has_backbone:
                for idx_p, p in enumerate(self.occ_sp):
                    theta_p = params[ptr + idx_p]
                    q = self.qstar[p]
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=theta_p, wires=[pa, pb, qa, qb])
                ptr += self.n_occ_sp

            # 4) Sparse mixer with global gamma_mix scaled by weights
            if self.has_mixer:
                gamma_mix = params[ptr]
                ptr += 1
                for (p, q), w in zip(self.E_pairs, self.E_weights):
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_mix * w, wires=[pa, pb, qa, qb])

            # 5) Intra-space vir relaxation with shared angle gamma_vir
            if self.intra_topology == "ring":
                for p, q in self.vir_pairs_ring:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_vir, wires=[pa, pb, qa, qb])
            else:
                m1, m2 = self.vir_matchings if self.vir_matchings is not None else ([], [])
                for p, q in m1:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_vir, wires=[pa, pb, qa, qb])
                for p, q in m2:
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    qml.OrbitalRotation(phi=gamma_vir, wires=[pa, pb, qa, qb])

            # 6) Optional Jastrow density-density channel
            if self.has_jastrow and len(self.T_pairs) > 0:
                zeta = params[ptr]
                ptr += 1
                for (p, q), cw in zip(self.T_pairs, self.T_weights):
                    pa, pb = self._spin_wires(p)
                    qa, qb = self._spin_wires(q)
                    phi = (zeta * cw) / 2.0  # IsingZZ(phi) = exp(-i phi/2 ZiZj), target coeff = zeta*cw/4
                    qml.IsingZZ(phi=phi, wires=[pa, qa])
                    qml.IsingZZ(phi=phi, wires=[pa, qb])
                    qml.IsingZZ(phi=phi, wires=[pb, qa])
                    qml.IsingZZ(phi=phi, wires=[pb, qb])

        # End of circuit
