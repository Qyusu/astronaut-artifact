from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil


class TwinPDPBSSAGMFLRJv12(BaseVQEAnsatz):
    """TwinPD-PBS-SAG-MF-LRJ v1.2 (Budgeted, Robust, Verified)

    Spin-adapted, budgeted ansatz with two always-on Pair-Density (PD) layers,
    one compressed Pair Beam Splitter (PBS), a sparse spin-adapted Gaussian (SAG)
    block, a mode-funnel low-rank on-site Jastrow (MF-LRJ), and a sparse residual
    density-density Jastrow over second-nearest neighbors. All single-particle
    rotations are tied for alpha/beta (spin-adapted) and the design conserves N and S_z.

    The construction is deterministic and qubit-count independent; all budgets
    follow hard caps with safe defaults from the v1.2 specification.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        alpha_occ (float, optional): fraction cap for K1_ref; default 0.15
        s_max (int, optional): max edges per PD mode (cap parameter; informative)
        C_max (int, optional): cluster size cap (informative)
        s_large (int, optional): threshold for low-rank PD fallback (informative)
        r_small (int, optional): low-rank factorization rank upper bound (informative)
        d_loc (int, optional): local exchange degree budget for SAG (informative; chain uses 1)
        deg_max (int, optional): residual Jastrow max degree (default 2)
        kappa_warn (float, optional): numeric diagnostic threshold (informative)
        kappa_thresh (float, optional): numeric diagnostic threshold (informative)
        theta_warn (float, optional): numeric diagnostic threshold (informative)
        theta_fail (float, optional): numeric diagnostic threshold (informative)
        eps_op (float, optional): compile verification operator-norm threshold (informative)
        tol_verify (float, optional): verification tolerance (informative)
        r_prime (int | None, optional): number of MF-LRJ on-site factors; default min(2, M)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        alpha_occ: float = 0.15,
        s_max: int = 6,
        C_max: int = 6,
        s_large: int = 12,
        r_small: int = 3,
        d_loc: int = 2,
        deg_max: int = 2,
        kappa_warn: float = 20.0,
        kappa_thresh: float = 50.0,
        theta_warn: float = 0.5,
        theta_fail: float = 1.2,
        eps_op: float = 1e-6,
        tol_verify: float = 1e-8,
        r_prime: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Hamiltonian-derived sizes (must use allowed methods only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        n_electrons: int = self.hamiltonian.get_electrons()

        # Defensive: ensure consistency between provided qubits and spin orbitals
        # Prefer not to exceed the device/Hamiltonian qubit count
        self.n_qubits = min(self.n_qubits, n_spin_orbs)
        self.M: int = max(0, self.n_qubits // 2)  # number of spatial orbitals
        self.n_elec: int = max(0, n_electrons)
        self.n_pairs: int = max(0, min(self.n_elec // 2, self.M))

        # Store hyperparameters (informative caps/thresholds)
        self.alpha_occ = float(alpha_occ)
        self.s_max = int(s_max)
        self.C_max = int(C_max)
        self.s_large = int(s_large)
        self.r_small = int(r_small)
        self.d_loc = int(d_loc)
        self.deg_max = int(deg_max)
        self.kappa_warn = float(kappa_warn)
        self.kappa_thresh = float(kappa_thresh)
        self.theta_warn = float(theta_warn)
        self.theta_fail = float(theta_fail)
        self.eps_op = float(eps_op)
        self.tol_verify = float(tol_verify)

        # Budgeted mode counts
        K_max_cap = min(ceil(0.2 * self.M), 12)
        K1_ref_cap = min(ceil(self.alpha_occ * self.M), K_max_cap)
        # Max sensible occ-virt pair count
        max_pairs = max(0, min(self.n_pairs, self.M - self.n_pairs))
        self.K1_eff: int = min(K1_ref_cap, max_pairs)
        self.K2_eff: int = min(min(ceil(self.K1_eff / 2), 8), max_pairs)

        # r' for MF-LRJ (on-site Jastrow) with robust default
        if r_prime is None:
            self.r_prime = min(2, self.M) if self.M > 0 else 0
        else:
            self.r_prime = max(0, min(int(r_prime), self.M))

        # Precompute deterministic topology and parameter layout
        (
            self.pd1_pairs,
            self.pd2_pairs,
            self.pbs_pair,
            self.gauss_edges,
            self.lambda_orbs,
            self.mf_orbs,
            self.res_edges,
        ) = self._build_topology()

        # Total number of trainable parameters (strict)
        self.n_params = (
            len(self.pd1_pairs)
            + len(self.pd2_pairs)
            + (1 if self.pbs_pair is not None else 0)
            + len(self.gauss_edges)
            + len(self.lambda_orbs)
            + len(self.mf_orbs)
            + len(self.res_edges)
        )

    # -----------------------
    # Topology helpers
    # -----------------------
    def _alpha_wire(self, orb: int) -> int:
        return 2 * orb

    def _beta_wire(self, orb: int) -> int:
        return 2 * orb + 1

    def _orbital_rotation_wires(self, p: int, q: int) -> List[int]:
        # Spin-adapted: [alpha_p, alpha_q, beta_p, beta_q]
        return [self._alpha_wire(p), self._alpha_wire(q), self._beta_wire(p), self._beta_wire(q)]

    def _build_topology(
        self,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Tuple[int, int] | None, List[Tuple[int, int]], List[int], List[int], List[Tuple[int, int]]]:
        M = self.M
        n_pairs = self.n_pairs

        # Occupied and virtual spatial orbital indices (closed-shell HF assumption)
        occ = list(range(n_pairs))
        virt = list(range(n_pairs, M))
        max_pairs = max(0, min(len(occ), len(virt)))

        # PD layer 1 pairs (near-Fermi, deterministic)
        pd1_pairs: List[Tuple[int, int]] = []
        for i in range(min(self.K1_eff, max_pairs)):
            p = n_pairs - 1 - (i % max(1, n_pairs))
            q = n_pairs + (i % max(1, (M - n_pairs)))
            if 0 <= p < M and 0 <= q < M and p != q:
                pd1_pairs.append((p, q))

        # PD layer 2 pairs (staggered shift)
        pd2_pairs: List[Tuple[int, int]] = []
        for i in range(min(self.K2_eff, max_pairs)):
            p = n_pairs - 1 - ((i + 1) % max(1, n_pairs))
            q = n_pairs + ((i + 1) % max(1, (M - n_pairs)))
            if 0 <= p < M and 0 <= q < M and p != q:
                pd2_pairs.append((p, q))

        # PBS pivot pair (single)
        pbs_pair: Tuple[int, int] | None = None
        if max_pairs > 0:
            p0 = max(0, n_pairs - 1)
            q0 = min(M - 1, n_pairs)
            if p0 != q0:
                pbs_pair = (p0, q0)

        # Sparse Gaussian local exchange edges: nearest-neighbor chain
        gauss_edges: List[Tuple[int, int]] = []
        for i in range(M - 1):
            gauss_edges.append((i, i + 1))

        # Per-orbital diagonal phases (lambda)
        lambda_orbs: List[int] = list(range(M))

        # Mode-funnel on-site Jastrow orbitals: choose near-Fermi orbs deterministically
        mf_orbs: List[int] = []
        if M > 0 and self.r_prime > 0:
            # include HOMO and LUMO if available
            if n_pairs - 1 >= 0:
                mf_orbs.append(n_pairs - 1)
            if n_pairs < M and len(mf_orbs) < self.r_prime:
                mf_orbs.append(n_pairs)
            # fill remaining from center outwards
            i_left = n_pairs - 2
            i_right = n_pairs + 1
            while len(mf_orbs) < self.r_prime and (i_left >= 0 or i_right < M):
                if i_left >= 0:
                    mf_orbs.append(i_left)
                    i_left -= 1
                    if len(mf_orbs) >= self.r_prime:
                        break
                if i_right < M:
                    mf_orbs.append(i_right)
                    i_right += 1

        # Residual graph-Jastrow edges: second-nearest neighbors on chain
        res_edges: List[Tuple[int, int]] = []
        for i in range(max(0, M - 2)):
            p, q = i, i + 2
            if p < M and q < M:
                res_edges.append((p, q))
        # Degree is <= 2 by construction on a chain

        return pd1_pairs, pd2_pairs, pbs_pair, gauss_edges, lambda_orbs, mf_orbs, res_edges

    def _hf_basis_state(self) -> List[int]:
        """Closed-shell HF occupancy in interleaved spin ordering: [a0,b0,a1,b1,...]."""
        state = [0] * self.n_qubits
        filled_pairs = min(self.n_pairs, self.M)
        for k in range(filled_pairs):
            state[self._alpha_wire(k)] = 1
            state[self._beta_wire(k)] = 1
        # If odd electron exists, place it in next alpha spin-orbital (conservative)
        if self.n_elec % 2 == 1:
            residual_orb = min(filled_pairs, self.M - 1) if self.M > 0 else 0
            if 0 <= residual_orb < self.M:
                state[self._alpha_wire(residual_orb)] = 1
        return state

    # -----------------------
    # Circuit definition
    # -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-PBS-SAG-MF-LRJ v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector (shape (n_params,)).
                The order is [PD1 | PD2 | PBS | Gaussian-exchange | lambdas | MF-LRJ | residual-J].
        """
        # Reference state: HF (spin-adapted closed shell)
        hf_state = self._hf_basis_state()
        if len(hf_state) > 0:
            qml.BasisState(state=hf_state, wires=list(range(self.n_qubits)))

        idx = 0

        # PD layer 1: spin-adapted orbital rotations between occ/virt pairs
        for (p, q) in self.pd1_pairs:
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=p, q=q))
            idx += 1

        # PD layer 2: staggered
        for (p, q) in self.pd2_pairs:
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=p, q=q))
            idx += 1

        # PBS: compressed pivot beam splitter as an additional orbital rotation
        if self.pbs_pair is not None:
            p, q = self.pbs_pair
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=p, q=q))
            idx += 1

        # Sparse spin-adapted Gaussian (local exchange on chain)
        for (i, j) in self.gauss_edges:
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=i, q=j))
            idx += 1

        # Diagonal single-particle phases (lambda) applied identically to alpha/beta
        for orb in self.lambda_orbs:
            a = self._alpha_wire(orb)
            b = self._beta_wire(orb)
            phi = params[idx]
            qml.RZ(phi=phi, wires=a)
            qml.RZ(phi=phi, wires=b)
            idx += 1

        # Mode-funnel low-rank on-site Jastrow (per selected orbital)
        # exp[-i a (n_a + n_b)^2] ≈ RZ(-a) on a,b and ZZ(2a) between (a,b) up to a global phase
        for orb in self.mf_orbs:
            a_w = self._alpha_wire(orb)
            b_w = self._beta_wire(orb)
            a_param = params[idx]
            qml.RZ(phi=-a_param, wires=a_w)
            qml.RZ(phi=-a_param, wires=b_w)
            qml.IsingZZ(phi=2.0 * a_param, wires=[a_w, b_w])
            idx += 1

        # Residual sparse density-density Jastrow between spatial orbitals (second neighbors)
        # Implement symmetric n_tot(p) n_tot(q) via four ZZ couplings (alpha/beta combinations).
        for (p, q) in self.res_edges:
            delta = params[idx]
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qa, qb = self._alpha_wire(q), self._beta_wire(q)
            half = 0.5 * delta  # so each IsingZZ(phi) contributes exp(-i phi/2 Z_i Z_j) ≈ exp(-i delta/4 Z_i Z_j)
            qml.IsingZZ(phi=half, wires=[pa, qa])
            qml.IsingZZ(phi=half, wires=[pa, qb])
            qml.IsingZZ(phi=half, wires=[pb, qa])
            qml.IsingZZ(phi=half, wires=[pb, qb])
            idx += 1

        # No measurements here; expectation is handled by the VQE driver outside this method.
