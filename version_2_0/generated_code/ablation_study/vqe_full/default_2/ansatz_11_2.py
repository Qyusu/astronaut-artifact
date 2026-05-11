from typing import Optional, Sequence, Tuple, List, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_Target_FM_Slim(BaseVQEAnsatz):
    """ASMS-Target-FM-Slim (SU(2)-aware, parity-aware pruning & compilation pipeline).

    A compact, mapping/ordering-aware ansatz with:
      - Optional local SU(2) exchange module
      - Distance-sliced layers: pre SingleExcitation (uniform per distance), Jastrow (Fourier-mod.),
        post SingleExcitation (Fourier-mod.)
      - Nearest-neighbor pair hopping, and targeted distance-2/3 pair hopping with conservative
        kappa scaling and small trainable offset
      - Targeted occupied-virtual exchange mixer

    The circuit adapts automatically to the number of qubits from the MolecularHamiltonian via
    get_* methods. No measurements are performed here.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods used)

    Hyperparameters (defaults chosen for robust accuracy):
        n_blocks (int): number of repeating blocks B. Default: 2
        distances (Sequence[int] | None): distances for sliced layers (pre/Jastrow/post). Default: (1, 2)
        enable_su2 (bool): enable SU(2) exchange module. Default: True
        su2_mode (str | None): 'local' (exact two-site) or 'trotter'. If None, choose 'local'. Default: None
        n_t (int): Trotter steps for su2_mode='trotter'. Default: 2
        epsilon_s2_tol (float): used to set conservative kappa. Default: 1e-3
        s_kappa (float): safety multiplier for kappa. Default: 2.0
        proxy_level (int | None): proxy level {0,1,2} for kappa estimate. Default: None (auto)
        beta_retention (float): cumulative retention target for parity-aware pruning. Default: 0.90
        lambda_parity (float): parity penalty strength in adjusted score. Default: 0.1
        mapping_choice (str | None): 'jw' or 'bk' or None for auto (estimate cost and choose). Default: None
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        distances: Optional[Sequence[int]] = (1, 2),
        enable_su2: bool = True,
        su2_mode: Optional[str] = None,
        n_t: int = 2,
        epsilon_s2_tol: float = 1e-3,
        s_kappa: float = 2.0,
        proxy_level: Optional[int] = None,
        beta_retention: float = 0.90,
        lambda_parity: float = 0.1,
        mapping_choice: Optional[str] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        active_e = int(self.hamiltonian.get_active_electrons())
        total_e = int(self.hamiltonian.get_electrons())
        # Choose a safe electron count estimate for HF preparation
        self.n_electrons: int = max(0, min(self.n_qubits, active_e if active_e > 0 else total_e))

        # Hyperparameters
        self.n_blocks: int = max(1, int(n_blocks))
        self.distances: Tuple[int, ...] = tuple(d for d in (distances or (1,)) if int(d) > 0)
        if not self.distances:
            self.distances = (1,)
        self.enable_su2: bool = bool(enable_su2)
        if su2_mode is None:
            self.su2_mode: str = "local"
        else:
            mode = su2_mode.lower()
            self.su2_mode = mode if mode in ("local", "trotter") else "local"
        self.n_t: int = max(1, int(n_t))
        self.epsilon_s2_tol: float = float(epsilon_s2_tol)
        self.s_kappa: float = float(s_kappa)
        if proxy_level is None:
            self.proxy_level: int = 0 if self.n_qubits > 20 else 1
        else:
            self.proxy_level = int(proxy_level)
        self.beta_retention: float = float(beta_retention)
        self.lambda_parity: float = float(lambda_parity)

        # Choose mapping (for parity-length proxy only, circuit itself uses native gates)
        if mapping_choice is None:
            self.mapping: str = self._auto_choose_mapping()
        else:
            m = mapping_choice.lower()
            self.mapping = m if m in ("jw", "bk") else "jw"

        # Conservative kappa via small library using a system-size proxy
        C_proxy = self._estimate_commutator_proxy(n_sp=self.n_qubits, level=self.proxy_level)
        kappa_lib = self._lookup_kappa(C_proxy)
        self.kappa: float = float(self.s_kappa * kappa_lib)

        # Targeted pairs for d=2 and d=3 using parity-aware pruning
        self.S_tgt_d2: List[Tuple[int, int]] = self._select_target_pairs(distance=2)
        self.S_tgt_d3: List[Tuple[int, int]] = self._select_target_pairs(distance=3)

        # Parameter count: per-block = 7*len(distances) + 6
        per_block = 7 * len(self.distances) + 6
        self.n_params: int = self.n_blocks * per_block

    # ----------------------------
    # Classical helpers for proxies and targeting
    # ----------------------------
    def _estimate_commutator_proxy(self, n_sp: int, level: int) -> float:
        # Cheap size-dependent proxy C for SU(2) splitting error
        if level <= 0:
            return 1.0 + 0.02 * max(0, n_sp - 2)
        if level == 1:
            return 1.5 + 0.04 * max(0, n_sp - 2)
        return 2.0 + 0.06 * max(0, n_sp - 2)

    def _lookup_kappa(self, C: float) -> float:
        if C < 0.75:
            return 0.7
        if C < 1.5:
            return 0.9
        if C < 2.5:
            return 1.2
        return 1.5

    def _pairs_at_distance(self, d: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n < 2 or d <= 0:
            return []
        return [(i, i + d) for i in range(0, n - d)]

    def _parity_length(self, i: int, j: int) -> int:
        # Approximate parity string length under chosen mapping
        if self.mapping == "jw":
            return max(0, j - i - 1)
        # Bravyi–Kitaev rough proxy: O(log2(range))
        rng = max(1, j - i + 1)
        return max(0, int(math.ceil(math.log2(rng))) - 1)

    def _auto_choose_mapping(self) -> str:
        # Compare simple cost estimates for JW vs BK on d=2 and d=3 candidate sets
        costs = {}
        for mapping in ("jw", "bk"):
            total = 0
            for d in (2, 3):
                pairs = [(i, i + d) for i in range(0, max(0, self.n_qubits - d))]
                for (i, j) in pairs:
                    if mapping == "jw":
                        plen = max(0, j - i - 1)
                    else:
                        rng = max(1, j - i + 1)
                        plen = max(0, int(math.ceil(math.log2(rng))) - 1)
                    total += 2 + 2 * plen
            costs[mapping] = total
        return min(costs, key=costs.get) if costs else "jw"

    def _select_target_pairs(self, distance: int) -> List[Tuple[int, int]]:
        pairs = self._pairs_at_distance(distance)
        if not pairs:
            return []
        # Base proxy s_k: uniform (tier-1 cheap); parity penalty favors short strings
        scores = []
        for (i, j) in pairs:
            s_k = 1.0
            plen = float(self._parity_length(i, j))
            s_adj = s_k / (1.0 + self.lambda_parity * plen)
            scores.append((s_adj, (i, j)))
        scores.sort(key=lambda x: x[0], reverse=True)
        total = sum(s for (s, _) in scores)
        keep = []
        acc = 0.0
        target = self.beta_retention * total if total > 0 else 0.0
        for (s, pair) in scores:
            keep.append(pair)
            acc += s
            if acc >= target:
                break
        return keep

    # ----------------------------
    # Quantum building blocks
    # ----------------------------
    def _prepare_hf_state(self) -> None:
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

    def _apply_single_excitation_uniform(self, d: int, angle) -> None:
        for (i, j) in self._pairs_at_distance(d):
            qml.SingleExcitation(phi=angle, wires=[i, j])

    def _apply_single_excitation_fourier(self, d: int, base, a, b) -> None:
        N = max(1, self.n_qubits)
        for (i, j) in self._pairs_at_distance(d):
            phase = 2 * math.pi * float(i) / float(N)
            theta_ij = base + a * math.cos(phase) + b * math.sin(phase)
            qml.SingleExcitation(phi=theta_ij, wires=[i, j])

    def _apply_jastrow_fourier(self, d: int, base, a, b) -> None:
        N = max(1, self.n_qubits)
        for (i, j) in self._pairs_at_distance(d):
            phase = 2 * math.pi * float(i) / float(N)
            gamma_ij = base + a * math.cos(phase) + b * math.sin(phase)
            qml.RZ(phi=-gamma_ij / 2.0, wires=i)
            qml.RZ(phi=-gamma_ij / 2.0, wires=j)
            qml.IsingZZ(phi=gamma_ij / 2.0, wires=[i, j])

    def _apply_su2_exchange_pair(self, i: int, j: int, time) -> None:
        phi = time / 2.0
        qml.IsingXX(phi=phi, wires=[i, j])
        qml.IsingYY(phi=phi, wires=[i, j])
        qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_su2_layer(self, angle) -> None:
        if self.n_qubits < 2:
            return
        if self.su2_mode == "local":
            for (i, j) in self._pairs_at_distance(1):
                self._apply_su2_exchange_pair(i, j, time=angle)
        else:
            steps = max(1, int(self.n_t))
            dt = angle / float(steps)
            even = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
            odd = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
            for _ in range(steps):
                for (i, j) in even:
                    self._apply_su2_exchange_pair(i, j, time=0.5 * dt)
                for (i, j) in odd:
                    self._apply_su2_exchange_pair(i, j, time=dt)
                for (i, j) in even:
                    self._apply_su2_exchange_pair(i, j, time=0.5 * dt)

    def _apply_xy_hopping(self, pairs: List[Tuple[int, int]], angle) -> None:
        for (i, j) in pairs:
            qml.SingleExcitation(phi=angle, wires=[i, j])

    def _apply_ov_exchanges(self, theta_ov, phi_ov) -> None:
        n_occ = min(self.n_electrons, self.n_qubits)
        n_virt = self.n_qubits - n_occ
        m = min(n_occ, n_virt)
        for k in range(m):
            o = k
            v = n_occ + k
            qml.RZ(phi=phi_ov / 2.0, wires=o)
            qml.RZ(phi=-phi_ov / 2.0, wires=v)
            qml.SingleExcitation(phi=theta_ov, wires=[o, v])

    # ----------------------------
    # Variational circuit
    # ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the ASMS-Target-FM-Slim ansatz.

        Params layout per block b (in order):
          - For d in distances:        theta_pre_d                        [len(D)]
          - For d in distances:        gamma_base_d, gamma_cos_d, gamma_sin_d   [3*len(D)]
          - For d in distances:        theta_post_base_d, post_cos_d, post_sin_d [3*len(D)]
          - Scalars: beta_su2, alpha1, alpha2, delta, theta_ov, phi_ov          [6]
        Total per block = 7*len(D) + 6; total parameters = n_blocks * per_block.
        """
        # Prepare HF reference
        self._prepare_hf_state()

        p = 0
        for _b in range(self.n_blocks):
            # Parse pre angles (uniform per distance)
            pre_by_d = {}
            for d in self.distances:
                pre_by_d[int(d)] = params[p]
                p += 1
            # Parse Jastrow coefficients per distance (Fourier)
            jas_by_d = {}
            for d in self.distances:
                base = params[p]
                a = params[p + 1]
                bcoef = params[p + 2]
                p += 3
                jas_by_d[int(d)] = (base, a, bcoef)
            # Parse post angles per distance (Fourier)
            post_by_d = {}
            for d in self.distances:
                base = params[p]
                a = params[p + 1]
                bcoef = params[p + 2]
                p += 3
                post_by_d[int(d)] = (base, a, bcoef)

            beta_su2 = params[p]; p += 1
            alpha1 = params[p]; p += 1
            alpha2 = params[p]; p += 1
            delta = params[p]; p += 1
            theta_ov = params[p]; phi_ov = params[p + 1]; p += 2

            # Optional SU(2) layer
            if self.enable_su2 and self.n_qubits >= 2:
                self._apply_su2_layer(angle=beta_su2)

            # Distance-sliced layers
            for d in self.distances:
                dd = int(d)
                # Pre uniform exchanges
                self._apply_single_excitation_uniform(d=dd, angle=pre_by_d[dd])
                # Jastrow
                gbase, ga, gb = jas_by_d[dd]
                self._apply_jastrow_fourier(d=dd, base=gbase, a=ga, b=gb)
                # Post Fourier exchanges
                pbase, pa, pb = post_by_d[dd]
                self._apply_single_excitation_fourier(d=dd, base=pbase, a=pa, b=pb)

            # Nearest-neighbor pair hopping
            self._apply_xy_hopping(pairs=self._pairs_at_distance(1), angle=alpha1)

            # Targeted d=2 and d=3 hopping
            if self.S_tgt_d2:
                self._apply_xy_hopping(pairs=self.S_tgt_d2, angle=alpha2)
            if self.S_tgt_d3:
                ang_d3 = self.kappa * alpha2 + delta
                self._apply_xy_hopping(pairs=self.S_tgt_d3, angle=ang_d3)

            # Occupied-virtual targeted exchanges
            self._apply_ov_exchanges(theta_ov=theta_ov, phi_ov=phi_ov)

        # End of circuit (no measurements)
