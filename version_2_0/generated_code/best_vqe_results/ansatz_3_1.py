from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as pnp


class SAGAPBGPalFinal(BaseVQEAnsatz):
    """SAGA-PBG-Pal (final): Spin-Adapted Givens with Deterministic Compilation Rules,
    Automated Hypermode Selection, and Shot‑Aware Optimizers.

    This implementation provides a scalable, spin-adapted, palindromic Givens-based ansatz.
    The structure is independent of the number of qubits and adapts to active electrons/orbitals.

    Notes
    - Closed-shell default (pairs of alpha/beta electrons) for HF preparation.
    - Spin-adapted excitations implemented via duplicated SingleExcitation on alpha/beta wires.
    - Palindromic mixer block for cancellation-friendly compilation.

    Args:
        device (BaseDevice): Backend device wrapper (not used directly here).
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian provider.
        n_layers (int, optional): Number of SAGA layers. Defaults to 2.
        mixer_degree (Optional[int], optional): Number of virtual targets per occupied orbital in the
            sparse mixer (O(N) edges). If None, chosen based on system size. Defaults to None.
        use_per_occ_gain (bool, optional): Enable per-occupied gains g_p in the mixer. Defaults to True.
        use_per_virt_gain (bool, optional): Enable per-virtual gains h_q in the mixer. Defaults to True.
        enable_pair_block (bool, optional): Enable pairing block G across adjacent spatial orbitals.
            Defaults to True.
        enable_pi_block (bool, optional): Enable optional \"pi-subspace\" block inside virtuals.
            Defaults to True.
        init_hf_state (bool, optional): Prepare closed-shell HF state as the reference. Defaults to True.
        weight_scale (float, optional): Global scale for chemistry-inspired mixer weights. Defaults to 1.0.
        decay_tau (float, optional): Exponential decay length for mixer weights vs index distance. Defaults to 2.0.

    Example:
        ansatz = SAGAPBGPalFinal(device, hamiltonian)
        # params should be initialized externally with shape (ansatz.n_params,)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        mixer_degree: Optional[int] = None,
        use_per_occ_gain: bool = True,
        use_per_virt_gain: bool = True,
        enable_pair_block: bool = True,
        enable_pi_block: bool = True,
        init_hf_state: bool = True,
        weight_scale: float = 1.0,
        decay_tau: float = 2.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # Electrons (active preferred; fallback to total)
        try:
            n_active_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_active_elec = 0
        if n_active_elec is None or n_active_elec <= 0:
            try:
                n_active_elec = int(self.hamiltonian.get_electrons())
            except Exception:
                n_active_elec = 0

        # Closed-shell occupancy count (spatial)
        self.n_occ_spatial: int = max(0, min(self.n_spatial_orbitals, n_active_elec // 2))
        self.n_vir_spatial: int = max(0, self.n_spatial_orbitals - self.n_occ_spatial)

        # Indices of spatial orbitals
        self.occ_orbs: List[int] = list(range(self.n_occ_spatial))
        self.vir_orbs: List[int] = list(range(self.n_occ_spatial, self.n_spatial_orbitals))

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        # default mixer_degree: small O(1) independent constant with gentle growth
        if mixer_degree is None:
            if self.n_spatial_orbitals <= 4:
                mixer_degree = 1
            elif self.n_spatial_orbitals <= 8:
                mixer_degree = 2
            else:
                mixer_degree = 3
        self.mixer_degree: int = max(0, min(int(mixer_degree), self.n_vir_spatial))
        self.use_per_occ_gain: bool = bool(use_per_occ_gain)
        self.use_per_virt_gain: bool = bool(use_per_virt_gain)
        self.enable_pair_block: bool = bool(enable_pair_block)
        self.enable_pi_block: bool = bool(enable_pi_block)
        self.init_hf_state: bool = bool(init_hf_state)
        self.weight_scale: float = float(weight_scale)
        self.decay_tau: float = float(decay_tau)

        # Precompute topology
        self._occ_pairs: List[Tuple[int, int]] = [
            (self.occ_orbs[i], self.occ_orbs[i + 1])
            for i in range(max(0, len(self.occ_orbs) - 1))
        ]
        self._vir_pairs: List[Tuple[int, int]] = [
            (self.vir_orbs[i], self.vir_orbs[i + 1])
            for i in range(max(0, len(self.vir_orbs) - 1))
        ]
        # global adjacent spatial pairs for pairing block G
        self._G_pairs: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(max(0, self.n_spatial_orbitals - 1))
        ]
        # non-overlapping adjacent pairs in virtual space for P_pi
        self._P_pi_pairs: List[Tuple[int, int]] = []
        for i in range(0, len(self.vir_orbs) - 1, 2):
            self._P_pi_pairs.append((self.vir_orbs[i], self.vir_orbs[i + 1]))

        # Sparse mixer edge set E_p for each occupied p
        # Deterministic selection: for each p, pick mixer_degree virtuals starting from q* and moving forward
        self._E_p: List[List[int]] = []
        for p_idx, p in enumerate(self.occ_orbs):
            edges: List[int] = []
            if self.n_vir_spatial > 0 and self.mixer_degree > 0:
                for j in range(self.mixer_degree):
                    q_sel = self.n_occ_spatial + ((p_idx + j) % self.n_vir_spatial)
                    edges.append(q_sel)
            self._E_p.append(edges)

        # Count parameters per layer
        phases_per_layer = self.n_spin_orbitals  # per-wire RZ
        scalars_backbones = 2  # gamma_occ and gamma_vir
        theta_backbone = self.n_occ_spatial  # per occupied orbital backbone theta_p
        gamma_mix = 1
        g_count = self.n_occ_spatial if self.use_per_occ_gain else 0
        h_count = self.n_vir_spatial if self.use_per_virt_gain else 0
        gamma_pair = 1 if self.enable_pair_block else 0
        gamma_pi = 1 if self.enable_pi_block else 0

        self._params_per_layer: int = (
            phases_per_layer
            + scalars_backbones
            + theta_backbone
            + gamma_mix
            + g_count
            + h_count
            + gamma_pair
            + gamma_pi
        )

        self.n_params = self.n_layers * self._params_per_layer

    # --- helper mappers ---
    def _a(self, spatial: int) -> int:
        return 2 * spatial

    def _b(self, spatial: int) -> int:
        return 2 * spatial + 1

    def _spin_adapted_single_excitation(self, phi: float, p: int, q: int) -> None:
        # alpha
        qml.SingleExcitation(phi, wires=[self._a(p), self._a(q)])
        # beta
        qml.SingleExcitation(phi, wires=[self._b(p), self._b(q)])

    def _orbital_rotation_pair(self, phi: float, p: int, q: int) -> None:
        qml.OrbitalRotation(phi=phi, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def _q_star(self, p_occ_spatial: int) -> int:
        # nearest virtual matched by index if available
        if self.n_vir_spatial <= 0:
            return p_occ_spatial  # fallback (no-op if used)
        base = self.n_occ_spatial + min(p_occ_spatial, self.n_vir_spatial - 1)
        return base

    def _mixer_weight(self, p: int, q: int) -> float:
        # chemistry-inspired proximity weight in spatial index
        if self.n_vir_spatial <= 0:
            return 0.0
        q_star = self._q_star(p)
        dist = abs(q - q_star)
        w = self.weight_scale * pnp.exp(-dist / max(1e-9, self.decay_tau))
        return float(w)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA-PBG-Pal (final) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare HF reference state (closed-shell) if requested
        if self.init_hf_state:
            hf = pnp.zeros(self.n_spin_orbitals, dtype=int)
            for i in range(self.n_occ_spatial):
                if 2 * i < self.n_spin_orbitals:
                    hf[2 * i] = 1
                if 2 * i + 1 < self.n_spin_orbitals:
                    hf[2 * i + 1] = 1
            qml.BasisState(state=hf, wires=range(self.n_spin_orbitals))

        idx = 0
        for layer in range(self.n_layers):
            # 1) Per-spin-orbital phase rotations
            for r in range(self.n_spin_orbitals):
                phi_r = params[idx]
                idx += 1
                qml.RZ(phi=phi_r, wires=r)

            # 2) U_occ(gamma_occ/2) and U_vir(gamma_vir/2) pre blocks
            gamma_occ = params[idx]
            idx += 1
            gamma_vir = params[idx]
            idx += 1

            # distribute evenly across adjacent pairs; use half step here
            if len(self._occ_pairs) > 0:
                per_pair = gamma_occ / (2.0 * len(self._occ_pairs))
                for (p, q) in self._occ_pairs:
                    self._orbital_rotation_pair(phi=per_pair, p=p, q=q)
            if len(self._vir_pairs) > 0:
                per_pair = gamma_vir / (2.0 * len(self._vir_pairs))
                for (p, q) in self._vir_pairs:
                    self._orbital_rotation_pair(phi=per_pair, p=p, q=q)

            # 3) Backbone: per-occupied matched single excitation p -> q*(p)
            theta_vec: List[float] = []
            for p_idx, p in enumerate(self.occ_orbs):
                theta_p = params[idx]
                idx += 1
                theta_vec.append(theta_p)
                q_star = self._q_star(p)
                if self.n_vir_spatial > 0:
                    self._spin_adapted_single_excitation(phi=theta_p, p=p, q=q_star)

            # 4) Sparse mixer block
            gamma_mix = params[idx]
            idx += 1

            # per-occupied gains (optional)
            g_vec = [1.0] * len(self.occ_orbs)
            if self.use_per_occ_gain:
                for p_idx in range(len(self.occ_orbs)):
                    g_vec[p_idx] = params[idx]
                    idx += 1
            # per-virtual gains (optional)
            h_vec = [1.0] * len(self.vir_orbs)
            if self.use_per_virt_gain and len(self.vir_orbs) > 0:
                for q_local in range(len(self.vir_orbs)):
                    h_vec[q_local] = params[idx]
                    idx += 1

            # Apply mixer edges once (forward)
            for p_local, p in enumerate(self.occ_orbs):
                for q in self._E_p[p_local]:
                    # local index for q in virtual list
                    q_local = q - self.n_occ_spatial if q >= self.n_occ_spatial else 0
                    weight = self._mixer_weight(p, q)
                    amp = gamma_mix * g_vec[p_local] * (h_vec[q_local] if q_local < len(h_vec) else 1.0) * weight
                    self._spin_adapted_single_excitation(phi=amp, p=p, q=q)

            # 5) Pairing block G (optional)
            if self.enable_pair_block and len(self._G_pairs) > 0:
                gamma_pair = params[idx]
                idx += 1
                per_pair = gamma_pair / len(self._G_pairs)
                for (p, q) in self._G_pairs:
                    self._orbital_rotation_pair(phi=per_pair, p=p, q=q)
            elif self.enable_pair_block:
                # still consume parameter for consistency if enabled but no pairs
                _ = params[idx]
                idx += 1

            # 6) Pi-subspace block P_pi (optional)
            if self.enable_pi_block and len(self._P_pi_pairs) > 0:
                gamma_pi = params[idx]
                idx += 1
                per_pair = gamma_pi / len(self._P_pi_pairs)
                for (p, q) in self._P_pi_pairs:
                    self._orbital_rotation_pair(phi=per_pair, p=p, q=q)
            elif self.enable_pi_block:
                # still consume parameter for consistency if enabled but no pairs
                _ = params[idx]
                idx += 1

            # 7) Palindromic repeat of mixer
            for p_local, p in enumerate(self.occ_orbs):
                for q in self._E_p[p_local]:
                    q_local = q - self.n_occ_spatial if q >= self.n_occ_spatial else 0
                    weight = self._mixer_weight(p, q)
                    amp = gamma_mix * g_vec[p_local] * (h_vec[q_local] if q_local < len(h_vec) else 1.0) * weight
                    self._spin_adapted_single_excitation(phi=amp, p=p, q=q)

            # 8) Palindromic repeat of backbone
            for p_idx, p in enumerate(self.occ_orbs):
                q_star = self._q_star(p)
                if self.n_vir_spatial > 0:
                    amp = theta_vec[p_idx]
                    self._spin_adapted_single_excitation(phi=amp, p=p, q=q_star)

            # 9) U_vir(gamma_vir/2) and U_occ(gamma_occ/2) post blocks
            if len(self._vir_pairs) > 0:
                per_pair = gamma_vir / (2.0 * len(self._vir_pairs))
                for (p, q) in self._vir_pairs:
                    self._orbital_rotation_pair(phi=per_pair, p=p, q=q)
            if len(self._occ_pairs) > 0:
                per_pair = gamma_occ / (2.0 * len(self._occ_pairs))
                for (p, q) in self._occ_pairs:
                    self._orbital_rotation_pair(phi=per_pair, p=p, q=q)
