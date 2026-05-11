from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2UG1J_LRResGEM_UltraSparseSS_ABrho(BaseVQEAnsatz):
    """S2-UG1-J + LR-ResGEM + Ultra-Sparse S·S with layer-scaled ABρ.

    Structure (independent of qubit count):
    - HF reference preparation on first N_active_e occupied spin-orbitals
    - Optional seed exchange + seed-Jastrow pairs across the HF occ/virt boundary
    - Distance-banded XY (XX+YY) rotations with parameters tied by distance
    - Residual GEM layering: [XY] -> [sparse upgrades: XY + ZZ] -> [distance-banded ZZ] -> [echo XY with layer scaling ρ_l]
    - Optional bridge couplers across the register midpoint (two bins), each with XY and ZZ terms

    All trainable parameters are passed via `params` in circuit(). Hyperparameters are
    set in __init__ with robust defaults.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        max_range: Optional[int] = None,
        include_seed: bool = True,
        k_seed: Optional[int] = None,
        k_upgrades: int = 1,
        bridge_bins: int = 2,
        bridge_span: Optional[int] = None,
        theta_decay: float = 0.85,
        lambda_decay: float = 0.85,
        rho: Optional[List[float]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        # band width (distance) for XY/ZZ distance-binned couplings
        if max_range is None:
            self.max_range = max(1, min(3, self.n_qubits - 1)) if self.n_qubits > 1 else 0
        else:
            self.max_range = max(0, min(int(max_range), max(0, self.n_qubits - 1)))

        self.include_seed = bool(include_seed)
        # active electrons (prefer active if available)
        active_e = getattr(self.hamiltonian, "get_active_electrons", None)
        if callable(active_e):
            n_act_e = self.hamiltonian.get_active_electrons()
            if n_act_e is None or n_act_e <= 0:
                n_electrons = self.hamiltonian.get_electrons()
            else:
                n_electrons = n_act_e
        else:
            n_electrons = self.hamiltonian.get_electrons()
        self.n_occ = max(0, min(int(n_electrons), self.n_qubits))

        # number of seed pairs across occ/virt boundary
        if k_seed is None:
            # default: up to 2 seed pairs if space allows
            self.k_seed = 0
            if self.include_seed:
                self.k_seed = min(2, max(0, min(self.n_occ, self.n_qubits - self.n_occ)))
        else:
            self.k_seed = max(0, min(int(k_seed), max(0, min(self.n_occ, self.n_qubits - self.n_occ))))
            if not self.include_seed:
                self.k_seed = 0

        # upgrades (families) at longer distances
        self.k_upgrades = max(0, int(k_upgrades))

        # bridge settings across register midpoint
        self.bridge_bins = max(0, int(bridge_bins))
        if bridge_span is None:
            self.bridge_span = max(1, self.n_qubits // 8) if self.n_qubits >= 8 else max(1, self.n_qubits // 4)
            self.bridge_span = min(self.bridge_span, max(0, self.n_qubits // 2))
        else:
            self.bridge_span = max(0, min(int(bridge_span), max(0, self.n_qubits // 2)))

        # layer scaling hyperparameters
        self.theta_decay = float(theta_decay)
        self.lambda_decay = float(lambda_decay)
        if rho is None:
            # default echo: negative to form partial cancellation (ResGEM)
            self.rho = [-1.0 for _ in range(self.L)]
        else:
            if len(rho) < self.L:
                # pad if needed
                pad = [-1.0 for _ in range(self.L - len(rho))]
                self.rho = list(rho) + pad
            else:
                self.rho = list(rho[: self.L])

        # Precompute connectivity sets (distance-binned, seed pairs, upgrades, bridges)
        self.distances: List[int] = list(range(1, max(1, self.max_range) + 1)) if self.max_range > 0 else []
        self.distance_pairs: List[List[Tuple[int, int]]] = [
            [(p, p + d) for p in range(0, self.n_qubits - d)] for d in self.distances
        ]

        # seed pairs across HF occ/virt boundary (simple deterministic rule)
        self.seed_pairs: List[Tuple[int, int]] = []
        if self.k_seed > 0 and self.n_qubits >= 2 and self.n_occ > 0 and self.n_occ < self.n_qubits:
            for k in range(self.k_seed):
                i = k  # from bottom of occupied
                a = self.n_occ + k  # into virtual
                if i < self.n_occ and a < self.n_qubits:
                    self.seed_pairs.append((i, a))

        # choose upgrade distances: prefer longer-range, evenly spaced
        upgrade_distances: List[int] = []
        if self.k_upgrades > 0 and self.n_qubits > 2:
            candidates = list(range(max(2, self.max_range + 1), self.n_qubits))
            if not candidates:
                candidates = list(range(2, self.n_qubits))
            # pick up to k distinct distances from the tail
            step = max(1, len(candidates) // max(1, self.k_upgrades))
            for idx in range(0, len(candidates), step):
                if len(upgrade_distances) >= self.k_upgrades:
                    break
                upgrade_distances.append(candidates[idx])
        self.upgrade_families: List[List[Tuple[int, int]]] = [
            [(p, p + d) for p in range(0, self.n_qubits - d)] for d in upgrade_distances
        ]

        # bridge sets across midpoint with offset per bin
        self.bridge_sets: List[List[Tuple[int, int]]] = []
        if self.bridge_bins > 0 and self.n_qubits > 1 and self.bridge_span > 0:
            mid = self.n_qubits // 2
            for b in range(self.bridge_bins):
                pairs_b: List[Tuple[int, int]] = []
                offset = b  # 0,1,...
                for s in range(self.bridge_span):
                    p = mid - 1 - s
                    q = mid + offset + s
                    if 0 <= p < mid and mid <= q < self.n_qubits:
                        pairs_b.append((p, q))
                if pairs_b:
                    self.bridge_sets.append(pairs_b)

        # Count parameters
        n_theta = len(self.distances)  # XY tied by distance
        n_lambda = len(self.distances)  # ZZ tied by distance
        n_alpha = len(self.upgrade_families)  # upgrades
        n_bridge_theta = len(self.bridge_sets)  # bridge XY
        n_bridge_lambda = len(self.bridge_sets)  # bridge ZZ
        n_seed = len(self.seed_pairs)  # each seed has 2 params (XY and ZZ)

        self.n_params = 2 * n_seed + n_theta + n_lambda + n_alpha + n_bridge_theta + n_bridge_lambda
        # Ensure at least 1 parameter for compliance; add dummy if empty
        if self.n_params == 0:
            self.n_params = 1

    def _apply_xy(self, theta: qml.numpy.ndarray, pair: Tuple[int, int]) -> None:
        p, q = pair
        # exp(-i theta/2 (XX+YY)) via commuting PauliRot factors
        qml.PauliRot(theta=theta, pauli_word="XX", wires=[p, q])
        qml.PauliRot(theta=theta, pauli_word="YY", wires=[p, q])

    def _apply_zz(self, lam: qml.numpy.ndarray, pair: Tuple[int, int]) -> None:
        p, q = pair
        # Jastrow-like pair: use ZZ rotation as main entangling diagonal term
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-UG1-J + LR-ResGEM + Ultra-Sparse S·S ABρ ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        n = self.n_qubits
        if n == 0:
            return

        # 1) Prepare HF reference |111..1000..0> with n_occ ones
        hf_bits = qml.numpy.zeros((n,), dtype=int)
        if self.n_occ > 0:
            hf_bits[: self.n_occ] = 1
        qml.BasisState(state=hf_bits, wires=list(range(n)))

        # Parameter unpacking
        idx = 0
        # seeds
        seed_xy: List[qml.numpy.ndarray] = []
        seed_zz: List[qml.numpy.ndarray] = []
        for _ in self.seed_pairs:
            seed_xy.append(params[idx])
            idx += 1
            seed_zz.append(params[idx])
            idx += 1
        # distance-tied XY
        theta_by_d: List[qml.numpy.ndarray] = []
        for _ in self.distances:
            theta_by_d.append(params[idx])
            idx += 1
        # distance-tied ZZ
        lambda_by_d: List[qml.numpy.ndarray] = []
        for _ in self.distances:
            lambda_by_d.append(params[idx])
            idx += 1
        # upgrades
        alpha_f: List[qml.numpy.ndarray] = []
        for _ in self.upgrade_families:
            alpha_f.append(params[idx])
            idx += 1
        # bridges
        theta_bridge: List[qml.numpy.ndarray] = []
        for _ in self.bridge_sets:
            theta_bridge.append(params[idx])
            idx += 1
        lambda_bridge: List[qml.numpy.ndarray] = []
        for _ in self.bridge_sets:
            lambda_bridge.append(params[idx])
            idx += 1
        # If no params were defined (edge case), nothing else to do
        if self.n_params == 1 and idx == 0:
            return

        # 2) Seed block (exchange + local Jastrow on seed pairs)
        if self.seed_pairs:
            for (pair, txy, tz) in zip(self.seed_pairs, seed_xy, seed_zz):
                self._apply_xy(theta=txy, pair=pair)
                self._apply_zz(lam=tz, pair=pair)

        # 3) Residual GEM layers
        for l in range(self.L):
            s_t = self.theta_decay ** l
            s_l = self.lambda_decay ** l
            rho_l = self.rho[l] if l < len(self.rho) else -1.0

            # 3a) XY: distance-banded, tied by distance
            for d_idx, pairs in enumerate(self.distance_pairs):
                if not pairs:
                    continue
                theta_d = s_t * theta_by_d[d_idx]
                for pair in pairs:
                    self._apply_xy(theta=theta_d, pair=pair)

            # 3b) Ultra-sparse upgrades: for each family, apply XY and ZZ with shared alpha_f
            if self.upgrade_families:
                for f_idx, fam in enumerate(self.upgrade_families):
                    if not fam:
                        continue
                    a = alpha_f[f_idx]
                    half_xy = 0.5 * a
                    for pair in fam:
                        self._apply_xy(theta=half_xy, pair=pair)
                        self._apply_zz(lam=a, pair=pair)

            # 3c) ZZ: distance-banded, tied by distance
            for d_idx, pairs in enumerate(self.distance_pairs):
                if not pairs:
                    continue
                lam_d = s_l * lambda_by_d[d_idx]
                for pair in pairs:
                    self._apply_zz(lam=lam_d, pair=pair)

            # 3d) Echo XY with layer scaling ρ_l
            if rho_l != 0.0:
                for d_idx, pairs in enumerate(self.distance_pairs):
                    if not pairs:
                        continue
                    theta_echo = rho_l * s_t * theta_by_d[d_idx]
                    for pair in pairs:
                        self._apply_xy(theta=theta_echo, pair=pair)

        # 4) Bridge couplers across the register midpoint (per layer, scaled)
        if self.bridge_sets:
            for l in range(self.L):
                s_t = self.theta_decay ** l
                s_l = self.lambda_decay ** l
                for b_idx, pairs in enumerate(self.bridge_sets):
                    t_b = s_t * theta_bridge[b_idx]
                    lam_b = s_l * lambda_bridge[b_idx]
                    for pair in pairs:
                        self._apply_xy(theta=t_b, pair=pair)
                        self._apply_zz(lam=lam_b, pair=pair)

        # End of ansatz without measurements
