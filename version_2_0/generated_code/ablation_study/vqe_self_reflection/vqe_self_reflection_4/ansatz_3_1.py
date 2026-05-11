from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import warnings

# Suppress specific NumPy deprecation warnings related to __array_wrap__
warnings.filterwarnings(
    "ignore",
    message=".*__array_wrap__ must accept context and return_scalar.*",
    category=DeprecationWarning,
)


class TreeSeededGradientBackboneJastrowEchoPairHoppingAnsatz(BaseVQEAnsatz):
    """Tree-Seeded Gradient Backbone + L1 CAS (non-echo) + Binned Pair-Density Jastrow +
    Off-Centered Echo Layers + Compact Pair-Hopping with optional Orbital-Rotation dressing.

    The circuit structure (high level):
      |psi> = U_bridges · (∏_{l=2..L} U_echo^{(l)}) · U_PD · U_aug^{(1)} · U_backbone · U_orb |HF>

    Notes:
    - Spin-adapted generators are realized via tied SingleExcitation on alpha/beta wires.
    - Pair-density Jastrow uses a compact MultiRZ on 4 wires to capture the ZZZZ entangling part
      of P_p P_q; diagonal 1- and 2-body phases are omitted (commuting), which is sufficient for a
      compact expressive layer on simulators.
    - Pair-hopping is implemented via DoubleExcitation between occupied and virtual spatial orbitals.
    - Orbital-rotation dressing (optional) uses qml.OrbitalRotation on neighbor spatial orbitals.
    - All hyperparameters have defaults; parameters to optimize are provided via `params`.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_max: int = 3,
        echo_depth_L: Optional[int] = None,
        s_theta: float = 0.8,
        s_lambda: float = 0.8,
        jastrow_bins: Optional[int] = None,
        enable_orbital_rotation: bool = True,
        orb_edges_mode: str = "neighbor",
        k_pair: Optional[int] = None,
        include_bridges: bool = True,
        bridge_distance: int = 3,
        sigma_seed: float = 0.005,
        rng_seed: int = 1337,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.d_max: int = int(max(2, min(3, d_max)))
        self.s_theta: float = float(s_theta)
        self.s_lambda: float = float(s_lambda)
        self.enable_orbital_rotation: bool = bool(enable_orbital_rotation)
        self.orb_edges_mode: str = str(orb_edges_mode)
        self.include_bridges: bool = bool(include_bridges)
        self.bridge_distance: int = int(max(3, bridge_distance))
        self.sigma_seed: float = float(max(0.0, sigma_seed))
        self.rng_seed: int = int(rng_seed)

        # Derived defaults
        if echo_depth_L is None:
            self.echo_depth_L: int = max(1, min(3, 1 + self.n_spatial_orbitals // 8))
        else:
            self.echo_depth_L: int = int(max(1, min(3, echo_depth_L)))

        if jastrow_bins is None:
            self.jastrow_bins: int = 2 if self.n_spatial_orbitals <= 8 else 3
        else:
            self.jastrow_bins: int = int(max(1, min(3, jastrow_bins)))

        if k_pair is None:
            import math

            self.k_pair: int = int(min(4, max(0, math.ceil(self.n_spatial_orbitals / 3))))
        else:
            self.k_pair: int = int(max(0, k_pair))

        # Helpers for spin wires (assume interleaved ordering [p_alpha, p_beta])
        def w_alpha(p: int) -> int:
            return 2 * p

        def w_beta(p: int) -> int:
            return 2 * p + 1

        self.w_alpha = w_alpha
        self.w_beta = w_beta

        # Build HF reference state bitstring (fill first n_electrons spin-orbitals)
        occ = min(self.n_electrons, self.n_spin_orbitals)
        self.hf_bitstring = qml.numpy.zeros(self.n_spin_orbitals, dtype=int)
        if occ > 0:
            self.hf_bitstring[:occ] = 1

        # Topology construction
        self.tree_edges: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(max(0, self.n_spatial_orbitals - 1))
        ]

        # E_CAS with degree cap d_max (start from tree, then add distance-2, then optional distance-3)
        def unique_edge(a: int, b: int) -> Tuple[int, int]:
            return (a, b) if a < b else (b, a)

        deg: Dict[int, int] = {p: 0 for p in range(self.n_spatial_orbitals)}
        E: List[Tuple[int, int]] = []
        # add tree
        for e in self.tree_edges:
            E.append(unique_edge(*e))
            deg[e[0]] += 1
            deg[e[1]] += 1
        # candidate edges by increasing distance
        cand2: List[Tuple[int, int]] = [
            (p, p + 2) for p in range(max(0, self.n_spatial_orbitals - 2))
        ]
        cand3: List[Tuple[int, int]] = [
            (p, p + 3) for p in range(max(0, self.n_spatial_orbitals - 3))
        ]
        for (u, v) in cand2:
            if deg[u] < self.d_max and deg[v] < self.d_max:
                E.append(unique_edge(u, v))
                deg[u] += 1
                deg[v] += 1
        # allow some dist-3 if room (still part of CAS if not reserved as bridges)
        for (u, v) in cand3:
            if deg[u] < self.d_max and deg[v] < self.d_max:
                E.append(unique_edge(u, v))
                deg[u] += 1
                deg[v] += 1
        # ensure uniqueness
        self.E_CAS: List[Tuple[int, int]] = sorted(list({unique_edge(a, b) for (a, b) in E}))

        # Brickwork pairs
        self.nn_pairs_even: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(0, self.n_spatial_orbitals - 1, 2)
        ]
        self.nn_pairs_odd: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(1, self.n_spatial_orbitals - 1, 2)
        ]
        self.d2_pairs: List[Tuple[int, int]] = [
            (i, i + 2) for i in range(0, self.n_spatial_orbitals - 2)
        ]

        # Jastrow bins by distance classes
        self.jastrow_bins_pairs: List[List[Tuple[int, int]]] = [
            [] for _ in range(self.jastrow_bins)
        ]
        for p in range(self.n_spatial_orbitals):
            for q in range(p + 1, self.n_spatial_orbitals):
                d = q - p
                if self.jastrow_bins == 1:
                    bin_id = 0
                elif self.jastrow_bins == 2:
                    bin_id = 0 if d == 1 else 1
                else:  # 3 bins
                    bin_id = 0 if d == 1 else (1 if d == 2 else 2)
                self.jastrow_bins_pairs[bin_id].append((p, q))

        # Echo layers index list [2..L]
        self.echo_layers: List[int] = list(range(2, self.echo_depth_L + 1))

        # Bridges (distance = bridge_distance, sparsified by step=2 to reduce conflicts)
        self.bridge_edges: List[Tuple[int, int]] = []
        if self.include_bridges and self.n_spatial_orbitals > self.bridge_distance:
            self.bridge_edges = [
                (i, i + self.bridge_distance)
                for i in range(0, self.n_spatial_orbitals - self.bridge_distance, 2)
            ]

        # Pair-hopping candidate list (occupied -> virtual)
        n_occ_spatial = max(0, min(self.n_spatial_orbitals, self.n_electrons // 2))
        self.pair_hop_list: List[Tuple[int, int]] = []
        i_idx = list(range(n_occ_spatial - 1, -1, -1))
        a_idx = list(range(n_occ_spatial, self.n_spatial_orbitals))
        # form pairs from the ends inwards
        t = 0
        while t < self.k_pair and t < len(i_idx) and t < len(a_idx):
            self.pair_hop_list.append((i_idx[t], a_idx[t]))
            t += 1

        # Orbital rotation edges
        if self.enable_orbital_rotation:
            if self.orb_edges_mode.lower() == "neighbor":
                self.orb_edges: List[Tuple[int, int]] = [
                    (p, p + 1) for p in range(self.n_spatial_orbitals - 1)
                ]
            else:
                # fallback to neighbor mode
                self.orb_edges = [(p, p + 1) for p in range(self.n_spatial_orbitals - 1)]
        else:
            self.orb_edges = []

        # Fixed tiny random seeds per tree edge for backbone to lift degeneracies
        rng = np.random.default_rng(self.rng_seed)
        self.tree_seed_dtheta = (
            qml.numpy.array(
                rng.normal(loc=0.0, scale=self.sigma_seed, size=len(self.tree_edges))
            )
            if self.sigma_seed > 0.0
            else qml.numpy.zeros(len(self.tree_edges))
        )

        # Parameter indexing layout
        self.param_index: Dict[str, object] = {}
        idx = 0
        # Backbone shared angles
        self.param_index["Theta0"] = idx
        idx += 1
        self.param_index["Lambda0"] = idx
        idx += 1
        # L1 CAS layer (per-edge)
        self.param_index["theta1_indices"] = list(range(idx, idx + len(self.E_CAS)))
        idx += len(self.E_CAS)
        self.param_index["lambda1_indices"] = list(range(idx, idx + len(self.E_CAS)))
        idx += len(self.E_CAS)
        # Brickwork tied params
        self.param_index["vartheta1"] = idx
        idx += 1
        self.param_index["vartheta2"] = idx
        idx += 1
        # Jastrow bin parameters
        self.param_index["eta_bins_indices"] = list(range(idx, idx + self.jastrow_bins))
        idx += self.jastrow_bins
        # Echo layers (per-edge per-layer)
        self.param_index["echo_theta_indices"] = []  # List[List[int]] aligned with echo_layers
        self.param_index["echo_lambda_indices"] = []
        for _ in self.echo_layers:
            t_inds = list(range(idx, idx + len(self.E_CAS)))
            idx += len(self.E_CAS)
            l_inds = list(range(idx, idx + len(self.E_CAS)))
            idx += len(self.E_CAS)
            self.param_index["echo_theta_indices"].append(t_inds)
            self.param_index["echo_lambda_indices"].append(l_inds)
        # Bridges tied param
        if len(self.bridge_edges) > 0:
            self.param_index["phi_bridge"] = idx
            idx += 1
        else:
            self.param_index["phi_bridge"] = None
        # Pair hopping
        self.param_index["kappa_pair_indices"] = list(range(idx, idx + len(self.pair_hop_list)))
        idx += len(self.pair_hop_list)
        # Orbital rotations
        if self.enable_orbital_rotation and len(self.orb_edges) > 0:
            self.param_index["kappa_orb_indices"] = list(range(idx, idx + len(self.orb_edges)))
            idx += len(self.orb_edges)
        else:
            self.param_index["kappa_orb_indices"] = []

        # total number of trainable parameters
        self.n_params = max(1, idx)

    # --- internal helpers ---
    def _apply_spin_adapted_G(self, p: int, q: int, angle: float) -> None:
        # Spin-adapted single-particle mixing: tied excitations for alpha and beta
        qml.SingleExcitation(phi=angle, wires=[self.w_alpha(p), self.w_alpha(q)])
        qml.SingleExcitation(phi=angle, wires=[self.w_beta(p), self.w_beta(q)])

    def _apply_pair_density_J(self, p: int, q: int, lam: float) -> None:
        # Compact 4-body diagonal via MultiRZ on Z_pα Z_pβ Z_qα Z_qβ with angle = lam/8
        wires4 = [self.w_alpha(p), self.w_beta(p), self.w_alpha(q), self.w_beta(q)]
        qml.MultiRZ(theta=lam / 8.0, wires=wires4)

    def _apply_orbital_rotation(self, p: int, q: int, phi: float) -> None:
        wires4 = [self.w_alpha(p), self.w_beta(p), self.w_alpha(q), self.w_beta(q)]
        qml.OrbitalRotation(phi=phi, wires=wires4)

    def _apply_double_excitation_pair_hop(self, i: int, a: int, kappa: float) -> None:
        wires4 = [self.w_alpha(i), self.w_beta(i), self.w_alpha(a), self.w_beta(a)]
        qml.DoubleExcitation(phi=kappa, wires=wires4)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define your ansatz here.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        # Prepare HF reference state
        qml.BasisState(state=self.hf_bitstring, wires=list(range(self.n_spin_orbitals)))

        # Optional orbital-rotation dressing U_orb(κ)
        if self.enable_orbital_rotation and len(self.orb_edges) > 0:
            for k, (p, q) in enumerate(self.orb_edges):
                idx = self.param_index["kappa_orb_indices"][k]
                self._apply_orbital_rotation(p=p, q=q, phi=params[idx])

        # Backbone U_backbone: shared small-angle G and J over tree edges
        theta0 = params[self.param_index["Theta0"]]
        lambda0 = params[self.param_index["Lambda0"]]
        for e_idx, (p, q) in enumerate(self.tree_edges):
            self._apply_spin_adapted_G(p=p, q=q, angle=theta0 + self.tree_seed_dtheta[e_idx])
        for (p, q) in self.tree_edges:
            self._apply_pair_density_J(p=p, q=q, lam=lambda0)

        # L1 CAS augmentation: per-edge theta1 and lambda1
        theta1_inds: List[int] = self.param_index["theta1_indices"]
        lambda1_inds: List[int] = self.param_index["lambda1_indices"]
        for e_idx, (p, q) in enumerate(self.E_CAS):
            self._apply_spin_adapted_G(p=p, q=q, angle=params[theta1_inds[e_idx]])
        for e_idx, (p, q) in enumerate(self.E_CAS):
            self._apply_pair_density_J(p=p, q=q, lam=params[lambda1_inds[e_idx]])

        # Brickwork: d=1 (two passes) and d=2 with tied parameters
        vartheta1 = params[self.param_index["vartheta1"]]
        vartheta2 = params[self.param_index["vartheta2"]]
        for (p, q) in self.nn_pairs_even:
            self._apply_spin_adapted_G(p=p, q=q, angle=vartheta1)
        for (p, q) in self.nn_pairs_odd:
            self._apply_spin_adapted_G(p=p, q=q, angle=vartheta1)
        for (p, q) in self.d2_pairs:
            self._apply_spin_adapted_G(p=p, q=q, angle=vartheta2)

        # Pair-density Jastrow U_PD with binned parameters
        eta_inds: List[int] = self.param_index["eta_bins_indices"]
        for b in range(len(self.jastrow_bins_pairs)):
            eta_b = params[eta_inds[b]]
            for (p, q) in self.jastrow_bins_pairs[b]:
                self._apply_pair_density_J(p=p, q=q, lam=eta_b)

        # Off-centered echo layers l=2..L: per-edge angles with partial uncomputation scaling
        for l_idx, _l in enumerate(self.echo_layers):
            # forward part
            theta_l_inds: List[int] = self.param_index["echo_theta_indices"][l_idx]
            lambda_l_inds: List[int] = self.param_index["echo_lambda_indices"][l_idx]
            for e_idx, (p, q) in enumerate(self.E_CAS):
                th = params[theta_l_inds[e_idx]]
                self._apply_spin_adapted_G(p=p, q=q, angle=th)
            for e_idx, (p, q) in enumerate(self.E_CAS):
                la = params[lambda_l_inds[e_idx]]
                self._apply_pair_density_J(p=p, q=q, lam=la)
            # partial inverse with scaling factors s_theta, s_lambda
            for e_idx, (p, q) in enumerate(self.E_CAS):
                th = params[theta_l_inds[e_idx]]
                self._apply_spin_adapted_G(p=p, q=q, angle=-(self.s_theta * th))
            for e_idx, (p, q) in enumerate(self.E_CAS):
                la = params[lambda_l_inds[e_idx]]
                self._apply_pair_density_J(p=p, q=q, lam=-(self.s_lambda * la))

        # Bridges: long-range minimal mixing with tied angle
        if self.param_index["phi_bridge"] is not None and len(self.bridge_edges) > 0:
            phi_bridge = params[self.param_index["phi_bridge"]]
            for (p, q) in self.bridge_edges:
                self._apply_spin_adapted_G(p=p, q=q, angle=phi_bridge)

        # Compact pair-hopping block
        if len(self.pair_hop_list) > 0:
            kappa_inds: List[int] = self.param_index["kappa_pair_indices"]
            for k, (i, a) in enumerate(self.pair_hop_list):
                self._apply_double_excitation_pair_hop(i=i, a=a, kappa=params[kappa_inds[k]])
