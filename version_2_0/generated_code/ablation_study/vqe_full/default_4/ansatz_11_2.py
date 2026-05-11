from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2SigmaPiUG1J(BaseVQEAnsatz):
    """S2-σπ-UG1-J (refined) ansatz with JW-safe parity ladders and distance-tying.

    Design highlights:
    - HF reference preparation (spin-orbital occupation from electron count)
    - σ/π sectorization by even/odd wire indexing to reduce average JW distance
    - UG1-style XY (XX+YY) exchange per sector, tied by intra-sector distance
      with per-layer exponential decay (theta_decay)
    - Jastrow ZZ pairs per sector, tied by distance with per-layer decay (lambda_decay)
    - Optional seed (occ→virt) exchange + Jastrow pairs to accelerate convergence
    - Mapping modes:
        * mapping='jw' uses explicit Pauli strings with parity Z-chains between endpoints
        * mapping='bk' (or 'local') uses local two-qubit XX/YY approximations

    Parameters provided to circuit(params):
    - For each seed pair: 2 params (XY, ZZ)
    - For each sector s and distance d in that sector: θ_{s,d} (XY) and λ_{s,d} (ZZ)
    The same tied parameters are reused across L layers with fixed decays.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        max_range: Optional[int] = None,
        include_seed: bool = True,
        k_seed: Optional[int] = None,
        mapping: str = "jw",
        theta_decay: float = 0.90,
        lambda_decay: float = 0.85,
        distance_gamma: float = 1.0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        self.mapping = mapping.lower()
        self.theta_decay = float(theta_decay)
        self.lambda_decay = float(lambda_decay)
        self.distance_gamma = max(0.0, float(distance_gamma))

        # Determine electron count (prefer active if available)
        n_active_e = self.hamiltonian.get_active_electrons()
        if n_active_e is None or int(n_active_e) <= 0:
            n_electrons = int(self.hamiltonian.get_electrons())
        else:
            n_electrons = int(n_active_e)
        self.n_occ = max(0, min(n_electrons, self.n_qubits))

        # Determine max interaction distance within sectors
        if max_range is None:
            default_range = max(1, min(3, self.n_qubits - 1)) if self.n_qubits > 1 else 0
            self.max_range = int(default_range)
        else:
            self.max_range = max(0, min(int(max_range), max(0, self.n_qubits - 1)))

        # σ/π sectors: even/odd wire indices
        all_wires = list(range(self.n_qubits))
        sigma_wires = [w for w in all_wires if w % 2 == 0]
        pi_wires = [w for w in all_wires if w % 2 == 1]
        self.sectors: List[List[int]] = [s for s in [sigma_wires, pi_wires] if len(s) >= 2]

        # Distance lists and pair lists per sector
        self.distances_per_sector: List[List[int]] = []
        self.pairs_sd: List[List[List[Tuple[int, int]]]] = []  # [sector][d_idx] -> list of (p,q)
        for sector in self.sectors:
            max_d_sector = min(self.max_range, max(0, len(sector) - 1))
            d_list = list(range(1, max_d_sector + 1)) if max_d_sector > 0 else []
            self.distances_per_sector.append(d_list)
            pairs_by_d: List[List[Tuple[int, int]]] = []
            for d in d_list:
                pairs_d: List[Tuple[int, int]] = []
                for i in range(0, len(sector) - d):
                    p = sector[i]
                    q = sector[i + d]
                    if p != q:
                        pairs_d.append((p, q))
                pairs_by_d.append(pairs_d)
            self.pairs_sd.append(pairs_by_d)

        # Seed pairs across the HF occ/virt boundary
        self.include_seed = bool(include_seed)
        if k_seed is None:
            self.k_seed = 0
            if self.include_seed:
                self.k_seed = min(2, max(0, min(self.n_occ, self.n_qubits - self.n_occ)))
        else:
            self.k_seed = max(0, min(int(k_seed), max(0, min(self.n_occ, self.n_qubits - self.n_occ))))
            if not self.include_seed:
                self.k_seed = 0
        self.seed_pairs: List[Tuple[int, int]] = []
        if self.k_seed > 0 and self.n_qubits >= 2 and 0 < self.n_occ < self.n_qubits:
            for k in range(self.k_seed):
                i = k
                a = self.n_occ + k
                if i < self.n_occ and a < self.n_qubits:
                    self.seed_pairs.append((i, a))

        # Count tied parameters
        n_theta = sum(len(dlist) for dlist in self.distances_per_sector)
        n_lambda = sum(len(dlist) for dlist in self.distances_per_sector)
        n_seed = len(self.seed_pairs)  # each contributes XY and ZZ hence factor 2 below
        self.n_params = 2 * n_seed + n_theta + n_lambda
        if self.n_params == 0:
            # keep a dummy parameter slot to satisfy external optimizers
            self.n_params = 1

    # ==================== helpers ====================
    def _jw_pauli_rot_for_pair(self, theta, axis: str, p: int, q: int) -> None:
        """Apply exp(-i theta/2 [axis_p Z...Z axis_q]) using a single PauliRot over the full chain.
        axis in {"X","Y","Z"}.
        """
        lo = min(p, q)
        hi = max(p, q)
        chain = list(range(lo, hi + 1))
        if len(chain) < 2:
            return
        # build word with axis at endpoints, Z on intermediates
        word_chars: List[str] = []
        for w in chain:
            if w == p or w == q:
                word_chars.append(axis)
            else:
                word_chars.append("Z")
        pauli_word = "".join(word_chars)
        qml.PauliRot(theta=theta, pauli_word=pauli_word, wires=chain)

    def _apply_xy_pair(self, theta, p: int, q: int) -> None:
        """Apply XY exchange between p and q according to the mapping policy."""
        if self.mapping in ("jw",):
            self._jw_pauli_rot_for_pair(theta=theta, axis="X", p=p, q=q)
            self._jw_pauli_rot_for_pair(theta=theta, axis="Y", p=p, q=q)
        else:
            # local/two-qubit approximation (also used as BK placeholder)
            qml.PauliRot(theta=theta, pauli_word="XX", wires=[p, q])
            qml.PauliRot(theta=theta, pauli_word="YY", wires=[p, q])

    def _apply_zz_pair(self, lam, p: int, q: int) -> None:
        """Apply ZZ Jastrow between p and q (local under JW)."""
        qml.PauliRot(theta=lam, pauli_word="ZZ", wires=[p, q])

    # ==================== circuit ====================
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-σπ-UG1-J ansatz.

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

        # HF reference |1..1 0..0|
        hf_bits = qml.numpy.zeros((n,), dtype=int)
        if self.n_occ > 0:
            hf_bits[: self.n_occ] = 1
        qml.BasisState(state=hf_bits, wires=list(range(n)))

        # Unpack parameters
        idx = 0
        # Seed params
        seed_xy: List[qml.numpy.ndarray] = []
        seed_zz: List[qml.numpy.ndarray] = []
        for _ in self.seed_pairs:
            seed_xy.append(params[idx])
            idx += 1
            seed_zz.append(params[idx])
            idx += 1
        # θ per sector-distance
        theta_s_d: List[List[qml.numpy.ndarray]] = []
        for d_list in self.distances_per_sector:
            row: List[qml.numpy.ndarray] = []
            for _ in d_list:
                row.append(params[idx])
                idx += 1
            theta_s_d.append(row)
        # λ per sector-distance
        lambda_s_d: List[List[qml.numpy.ndarray]] = []
        for d_list in self.distances_per_sector:
            row2: List[qml.numpy.ndarray] = []
            for _ in d_list:
                row2.append(params[idx])
                idx += 1
            lambda_s_d.append(row2)

        # If only dummy param exists
        if self.n_params == 1 and idx == 0:
            return

        # Seed block: occ→virt targeted mixing
        if self.seed_pairs:
            for (pair, txy, tz) in zip(self.seed_pairs, seed_xy, seed_zz):
                p, q = pair
                self._apply_xy_pair(theta=txy, p=p, q=q)
                self._apply_zz_pair(lam=tz, p=p, q=q)

        # Repeated UG1-J layers with decays
        for l in range(self.L):
            s_t = self.theta_decay ** l
            s_l = self.lambda_decay ** l
            # sectors loop
            for s_idx, d_list in enumerate(self.distances_per_sector):
                # XY exchange (distance tied)
                for d_idx, d in enumerate(d_list):
                    base_theta = theta_s_d[s_idx][d_idx]
                    angle = s_t * base_theta / (float(d) ** self.distance_gamma if d > 0 else 1.0)
                    for (p, q) in self.pairs_sd[s_idx][d_idx]:
                        self._apply_xy_pair(theta=angle, p=p, q=q)
                # ZZ Jastrow (distance tied)
                for d_idx, d in enumerate(d_list):
                    base_lam = lambda_s_d[s_idx][d_idx]
                    lam = s_l * base_lam / (float(d) ** self.distance_gamma if d > 0 else 1.0)
                    for (p, q) in self.pairs_sd[s_idx][d_idx]:
                        self._apply_zz_pair(lam=lam, p=p, q=q)

        # End of ansatz (no measurements here)
