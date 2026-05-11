from typing import cast, Dict, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ASMS_SU2x2_Dimer_OOVV_kTgt(BaseVQEAnsatz):
    """ASMS-SU2x2-Dimer-OO/VV-κTgt (refined v2)

    Topology-aware SU(2) two-qubit interactions with hybrid fallback and
    OO/VV mixing + targeted OV exchanges. The ansatz is distance-based (d=1,2)
    and independent of the number of qubits.

    Defaults target high accuracy with manageable depth following the design guidelines.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        n_blocks (int, optional): number of repeated blocks B. Defaults to 2.
        enable_d2 (bool, optional): include distance-2 couplings. Defaults to True.
        chi_thresh (int, optional): topology threshold controlling exact SU(2) for d=2. Defaults to 6.
        trotter_steps (int, optional): Trotter steps for hybrid SU(2) fallback. Defaults to 2.
        c_pair_cap (int, optional): count of targeted d=2/d=3 pairs. Defaults to 2.
        ov_pairs_count (int, optional): number of OV Givens pairs near HOMO-LUMO. Defaults to None (auto).
        use_d3 (bool, optional): enable distance-3 targeted layer (scaled by kappa). Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        enable_d2: bool = True,
        chi_thresh: int = 6,
        trotter_steps: int = 2,
        c_pair_cap: int = 2,
        ov_pairs_count: int | None = None,
        use_d3: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (only via allowed getters)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()

        # Hyperparameters
        self.n_blocks: int = max(1, int(n_blocks))
        self.enable_d2: bool = bool(enable_d2)
        self.chi_thresh: int = int(chi_thresh)
        self.trotter_steps: int = max(1, int(trotter_steps))
        self.c_pair_cap: int = max(0, int(c_pair_cap))
        self.use_d3: bool = bool(use_d3)

        # HF reference state bitstring: fill lowest spin-orbitals
        occ = min(self.n_elec, self.n_qubits)
        self.hf_state = qml.numpy.zeros(self.n_qubits, dtype=int)
        if occ > 0:
            self.hf_state[:occ] = 1

        # Distance-based edge sets on a 1D embedding
        self.edges_d: Dict[int, List[Tuple[int, int]]] = {
            1: [(i, i + 1) for i in range(self.n_qubits - 1)]
        }
        if self.enable_d2 and self.n_qubits >= 3:
            self.edges_d[2] = [(i, i + 2) for i in range(self.n_qubits - 2)]
        else:
            self.edges_d[2] = []

        # Simple topology-aware exact SU(2) policy
        # For a 1D chain, max degree Δ=2 for d in {1,2}; χ' ≤ Δ+1 ≤ 3.
        # Use d=1 exact always; d=2 exact only if χ'<=chi_thresh and edges exist.
        self.su2_exact: Dict[int, bool] = {
            1: True,
            2: bool(len(self.edges_d[2]) > 0 and (3 <= self.chi_thresh)),
        }

        # Targeted sets S_tgt for d=2 and optionally d=3: choose central pairs
        self.S_tgt_d2: List[Tuple[int, int]] = []
        d2_edges = self.edges_d[2]
        if len(d2_edges) > 0 and self.c_pair_cap > 0:
            mid = len(d2_edges) // 2
            take = min(self.c_pair_cap, len(d2_edges))
            # Interleave around center
            order = []
            for k in range(take):
                idx = mid + ((-1) ** k) * ((k + 1) // 2)
                idx = max(0, min(len(d2_edges) - 1, idx))
                order.append(idx)
            # Unique and ordered indices
            used = set()
            for idx in order:
                if idx not in used:
                    self.S_tgt_d2.append(d2_edges[idx])
                    used.add(idx)

        self.S_tgt_d3: List[Tuple[int, int]] = []
        if self.use_d3 and self.n_qubits >= 4 and self.c_pair_cap > 0:
            d3_edges = [(i, i + 3) for i in range(self.n_qubits - 3)]
            mid3 = len(d3_edges) // 2
            take3 = min(self.c_pair_cap, len(d3_edges))
            order3 = []
            for k in range(take3):
                idx = mid3 + ((-1) ** k) * ((k + 1) // 2)
                idx = max(0, min(len(d3_edges) - 1, idx))
                order3.append(idx)
            used3 = set()
            for idx in order3:
                if idx not in used3:
                    self.S_tgt_d3.append(d3_edges[idx])
                    used3.add(idx)

        # OO / VV index sets from HF occupancy
        self.occ_idx: List[int] = list(range(occ))
        self.virt_idx: List[int] = list(range(occ, self.n_qubits))

        # OV matched pairs near HOMO/LUMO frontiers
        if ov_pairs_count is None:
            auto_pairs = min(2, self.n_qubits // 8)
            ov_pairs_count = int(auto_pairs)
        ov_pairs_count = max(0, int(ov_pairs_count))
        self.ov_pairs: List[Tuple[int, int]] = []
        if self.occ_idx and self.virt_idx and ov_pairs_count > 0:
            kmax = min(ov_pairs_count, len(self.occ_idx), len(self.virt_idx))
            for k in range(kmax):
                o = self.occ_idx[max(0, len(self.occ_idx) - 1 - k)]  # HOMO, HOMO-1, ...
                v = self.virt_idx[min(k, len(self.virt_idx) - 1)]    # LUMO, LUMO+1, ...
                self.ov_pairs.append((o, v))

        # Compute total number of trainable parameters
        # Per distance d in use: theta_pre (1) + gamma (1) + post (5: base + 4 harmonics) + beta (1) = 8
        used_distances = [1] + ([2] if len(self.edges_d[2]) > 0 else [])
        per_dist_params = 8 * len(used_distances)
        # Per block extras: alpha1_even (1) + alpha1_odd (1) + alpha2 (1) + kappa (1) + theta_OO (1) + theta_VV (1)
        per_block_extras = 6
        # OV Givens per pair: theta, phi = 2 params
        per_block_ov = 2 * len(self.ov_pairs)
        self.n_params = self.n_blocks * (per_dist_params + per_block_extras + per_block_ov)

    # ------------- helper building blocks -------------
    @staticmethod
    def _xy_mixer(theta: float, wires: Tuple[int, int]) -> None:
        # exp(-i theta/2 (XX + YY)) = IsingXX(theta) * IsingYY(theta), [XX,YY]=0 on 2 qubits
        qml.IsingXX(phi=theta, wires=wires)
        qml.IsingYY(phi=theta, wires=wires)

    @staticmethod
    def _density_coupling(gamma: float, wires: Tuple[int, int]) -> None:
        # Implement exp(-i gamma n_i n_j) exactly up to global phase using Z, ZZ
        i, j = wires
        # exp(i gamma/4 Z_i) * exp(i gamma/4 Z_j)
        qml.RZ(phi=-gamma / 2.0, wires=i)
        qml.RZ(phi=-gamma / 2.0, wires=j)
        # exp(-i gamma/4 Z_i Z_j)
        qml.IsingZZ(phi=gamma / 2.0, wires=wires)

    def _heisenberg_su2(self, beta: float, wires: Tuple[int, int], exact: bool) -> None:
        # SU(2) exchange: exp(-i beta/2 (XX + YY + ZZ))
        # On two qubits, XX, YY, ZZ commute pairwise, so the exact evolution equals
        # the product of the corresponding Ising interactions.
        if exact:
            qml.IsingXX(phi=beta, wires=wires)
            qml.IsingYY(phi=beta, wires=wires)
            qml.IsingZZ(phi=beta, wires=wires)
        else:
            # Symmetric Trotter product (also exact here due to commutation)
            dt = beta / float(self.trotter_steps)
            for _ in range(self.trotter_steps):
                qml.IsingXX(phi=dt, wires=wires)
                qml.IsingYY(phi=dt, wires=wires)
                qml.IsingZZ(phi=dt, wires=wires)

    @staticmethod
    def _givens_rotation(theta: float, phi: float, wires: Tuple[int, int]) -> None:
        # Two-parameter Givens-like exchange using available ops in PL 0.39
        i, j = wires
        qml.PhaseShift(phi / 2.0, wires=i)
        qml.PhaseShift(-phi / 2.0, wires=j)
        qml.SingleExcitation(phi=theta, wires=wires)
        qml.PhaseShift(-phi / 2.0, wires=i)
        qml.PhaseShift(phi / 2.0, wires=j)

    def _theta_post_mod(self, base: float, a: float, b: float, c: float, d: float, i: int):
        N = max(1, self.n_qubits)
        two_pi = 2.0 * qml.numpy.pi
        val = (
            base
            + a * qml.numpy.cos(two_pi * i / N)
            + b * qml.numpy.sin(two_pi * i / N)
            + c * qml.numpy.cos(2.0 * two_pi * i / N)
            + d * qml.numpy.sin(2.0 * two_pi * i / N)
        )
        # Return as a differentiable PennyLane/Autograd-compatible scalar
        return val

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ASMS-SU2x2-Dimer-OO/VV-κTgt ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign.
        """
        # Prepare HF reference
        if self.n_qubits > 0:
            qml.BasisState(state=self.hf_state, wires=range(self.n_qubits))

        p = 0  # parameter cursor

        for _ in range(self.n_blocks):
            # Distance loops
            for d in (1, 2):
                edges = self.edges_d.get(d, [])
                if len(edges) == 0:
                    continue

                # Parameters for this distance d
                theta_pre = params[p]; p += 1
                gamma = params[p]; p += 1
                theta_post_base = params[p]; p += 1
                a_h = params[p]; b_h = params[p + 1]; c_h = params[p + 2]; d_h = params[p + 3]
                p += 4
                beta = params[p]; p += 1

                # Apply per-edge operations
                for (i, j) in edges:
                    # Pre XY hopping
                    self._xy_mixer(theta=theta_pre, wires=(i, j))
                    # Density-density coupling
                    self._density_coupling(gamma=gamma, wires=(i, j))
                    # Post XY with harmonic modulation
                    theta_post_ij = self._theta_post_mod(
                        base=theta_post_base, a=a_h, b=b_h, c=c_h, d=d_h, i=i
                    )
                    self._xy_mixer(theta=theta_post_ij, wires=(i, j))

                # SU(2) Heisenberg layer (exact or hybrid fallback)
                exact = self.su2_exact.get(d, False)
                for (i, j) in edges:
                    self._heisenberg_su2(beta=beta, wires=(i, j), exact=exact)

            # Pairing layers: nearest-neighbor even/odd using particle-number-preserving exchange
            alpha1_even = params[p]; p += 1
            alpha1_odd = params[p]; p += 1
            # Even indices
            for i in range(0, self.n_qubits - 1, 2):
                qml.SingleExcitation(phi=alpha1_even, wires=(i, i + 1))
            # Odd indices
            for i in range(1, self.n_qubits - 1, 2):
                qml.SingleExcitation(phi=alpha1_odd, wires=(i, i + 1))

            # Targeted distance-2 and distance-3 pairing
            alpha2 = params[p]; p += 1
            kappa = params[p]; p += 1
            for (i, j) in self.S_tgt_d2:
                qml.SingleExcitation(phi=alpha2, wires=(i, j))
            if self.use_d3:
                for (i, j) in self.S_tgt_d3:
                    qml.SingleExcitation(phi=(kappa * alpha2), wires=(i, j))

            # OO and VV mixing along their own chains via XY mixer E
            theta_OO = params[p]; p += 1
            theta_VV = params[p]; p += 1
            for i in range(0, max(0, len(self.occ_idx) - 1)):
                w0, w1 = self.occ_idx[i], self.occ_idx[i + 1]
                self._xy_mixer(theta=theta_OO, wires=(w0, w1))
            for i in range(0, max(0, len(self.virt_idx) - 1)):
                w0, w1 = self.virt_idx[i], self.virt_idx[i + 1]
                self._xy_mixer(theta=theta_VV, wires=(w0, w1))

            # OV frontier exchanges via Givens rotations (two-parameter exchange)
            for (o, v) in self.ov_pairs:
                theta_ov = params[p]; phi_ov = params[p + 1]
                p += 2
                self._givens_rotation(theta=theta_ov, phi=phi_ov, wires=(o, v))

        # All parameters consumed
        return
