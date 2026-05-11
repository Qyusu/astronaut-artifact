from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from math import ceil, pi


class TwinPDPBSSAGMFIRLRJ(BaseVQEAnsatz):
    """TwinPD-PBS-SAG-MF-IRLRJ (calibrated)

    Spin-adapted, budgeted ansatz with two Pair-Density (PD) layers, a single
    compressed PBS rotation, a sparse spin-adapted Gaussian (local exchange),
    a mode-funnel on-site Jastrow, and a sparse residual low-rank-like Jastrow
    over capped-degree edges. Defaults follow calibrated, conservative settings.

    All single-particle rotations are spin-locked (alpha/beta tied). The initial
    state is the closed-shell HF determinant in interleaved spin ordering.

    Args:
        device (BaseDevice): backend device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        alpha_occ (float, optional): fraction cap for K1_ref (default 0.15)
        s_max (int, optional): max edges per PD mode (informative; default 6)
        C_max (int, optional): cluster size cap (informative; default 6)
        s_large (int, optional): PD low-rank fallback threshold (informative; default 12)
        r_small (int, optional): PD low-rank factorization rank cap (informative; default 3)
        d_loc (int, optional): SAG local exchange degree (default 2)
        deg_max (int, optional): residual Jastrow max degree per node (default 2)
        r_prime (int, optional): number of on-site MF-LRJ factors (default min(3,M))
        phi_mf (float, optional): fixed mode-funnel rotation angle (default pi/8)
        # Calibrated verification constants (informative; not used inside the circuit)
        eps_sym (float, optional): spin-commutator tolerance target (default 1e-3)
        c_safe_w (float, optional): safe constant for W/J block (default 10.0)
        c_safe_pbs (float, optional): safe constant for PBS block (default 2.5)
        c_safe_pd (float, optional): safe constant for PD block (default 8.0)
        sigma_warn_mult (float, optional): early-accept multiple for sigma-threshold (default 0.1)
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
        r_prime: Optional[int] = None,
        phi_mf: float = pi / 8.0,
        eps_sym: float = 1e-3,
        c_safe_w: float = 10.0,
        c_safe_pbs: float = 2.5,
        c_safe_pd: float = 8.0,
        sigma_warn_mult: float = 0.1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Hamiltonian-derived sizes (allowed getters only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        n_electrons: int = self.hamiltonian.get_electrons()

        # Use a conservative qubit count compatible with the device/Hamiltonian
        # to avoid addressing non-existent wires on the backend.
        self.n_qubits = min(self.n_qubits, n_spin_orbs)
        self.M: int = max(0, self.n_qubits // 2)  # spatial orbitals
        self.n_elec: int = max(0, n_electrons)
        self.n_pairs: int = max(0, min(self.n_elec // 2, self.M))

        # Store hyperparameters
        self.alpha_occ = float(alpha_occ)
        self.s_max = int(s_max)
        self.C_max = int(C_max)
        self.s_large = int(s_large)
        self.r_small = int(r_small)
        self.d_loc = int(d_loc)
        self.deg_max = int(deg_max)
        self.phi_mf = float(phi_mf)
        # Calibration constants (informative)
        self.eps_sym = float(eps_sym)
        self.c_safe_w = float(c_safe_w)
        self.c_safe_pbs = float(c_safe_pbs)
        self.c_safe_pd = float(c_safe_pd)
        self.sigma_warn_mult = float(sigma_warn_mult)

        # Budgeted PD mode counts
        K_max_cap = min(ceil(0.2 * self.M), 12)
        K1_ref_cap = min(ceil(self.alpha_occ * self.M), K_max_cap)
        max_pairs = max(0, min(self.n_pairs, self.M - self.n_pairs))
        self.K1_eff: int = min(K1_ref_cap, max_pairs)
        self.K2_eff: int = min(min(ceil(self.K1_eff / 2), 8), max_pairs)

        # Default number of MF on-site factors (mode-funnel)
        if r_prime is None:
            self.r_prime = min(3, self.M) if self.M > 0 else 0
        else:
            self.r_prime = max(0, min(int(r_prime), self.M))

        # Build deterministic, mapping-agnostic topology
        (
            self.pd1_pairs,
            self.pd2_pairs,
            self.pbs_pair,
            self.gauss_edges,
            self.lambda_orbs,
            self.mf_orbs,
            self.res_edges,
        ) = self._build_topology()

        # Parameter count
        self.n_params = (
            len(self.pd1_pairs)  # PD-1
            + len(self.pd2_pairs)  # PD-2
            + (1 if self.pbs_pair is not None else 0)  # PBS
            + len(self.gauss_edges)  # SAG exchange
            + len(self.lambda_orbs)  # diagonal one-body phases
            + len(self.mf_orbs)  # on-site MF-LRJ
            + len(self.res_edges)  # residual Jastrow
        )

    # -----------------------
    # Helpers
    # -----------------------
    def _alpha_wire(self, orb: int) -> int:
        return 2 * orb

    def _beta_wire(self, orb: int) -> int:
        return 2 * orb + 1

    def _orbital_rotation_wires(self, p: int, q: int) -> List[int]:
        # Spin-adapted: apply same rotation on alpha and beta channels
        return [self._alpha_wire(p), self._alpha_wire(q), self._beta_wire(p), self._beta_wire(q)]

    def _build_topology(
        self,
    ) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]], Optional[Tuple[int, int]], List[Tuple[int, int]], List[int], List[int], List[Tuple[int, int]]]:
        M = self.M
        n_pairs = self.n_pairs

        occ = list(range(n_pairs))
        virt = list(range(n_pairs, M))
        max_pairs = max(0, min(len(occ), len(virt)))

        # PD Layer 1: HOMO-LUMO, then next neighbors outward
        pd1_pairs: List[Tuple[int, int]] = []
        for i in range(min(self.K1_eff, max_pairs)):
            p = n_pairs - 1 - (i % max(1, n_pairs))
            q = n_pairs + (i % max(1, (M - n_pairs)))
            if 0 <= p < M and 0 <= q < M and p != q:
                pd1_pairs.append((p, q))

        # PD Layer 2: staggered shift to complement PD1
        pd2_pairs: List[Tuple[int, int]] = []
        for i in range(min(self.K2_eff, max_pairs)):
            p = n_pairs - 1 - ((i + 1) % max(1, n_pairs))
            q = n_pairs + ((i + 1) % max(1, (M - n_pairs)))
            if 0 <= p < M and 0 <= q < M and p != q:
                pd2_pairs.append((p, q))

        # PBS pivot pair: central HOMO-LUMO if available
        pbs_pair: Optional[Tuple[int, int]] = None
        if max_pairs > 0:
            p0 = max(0, n_pairs - 1)
            q0 = min(M - 1, n_pairs)
            if p0 != q0:
                pbs_pair = (p0, q0)

        # SAG local exchange edges up to distance d_loc on a chain
        gauss_edges: List[Tuple[int, int]] = []
        for d in range(1, max(1, min(self.d_loc, max(0, M - 1))) + 1):
            for i in range(max(0, M - d)):
                gauss_edges.append((i, i + d))

        # Per-orbital diagonal phases
        lambda_orbs: List[int] = list(range(M))

        # MF-LRJ orbitals: choose near-Fermi first, then expand outward
        mf_orbs: List[int] = []
        if M > 0 and self.r_prime > 0:
            if n_pairs - 1 >= 0:
                mf_orbs.append(n_pairs - 1)
            if n_pairs < M and len(mf_orbs) < self.r_prime:
                mf_orbs.append(n_pairs)
            l = n_pairs - 2
            r = n_pairs + 1
            while len(mf_orbs) < self.r_prime and (l >= 0 or r < M):
                if l >= 0:
                    mf_orbs.append(l)
                    l -= 1
                    if len(mf_orbs) >= self.r_prime:
                        break
                if r < M:
                    mf_orbs.append(r)
                    r += 1

        # Residual low-rank-like Jastrow: second neighbors (degree <= 2)
        res_edges: List[Tuple[int, int]] = []
        for i in range(max(0, M - 2)):
            p, q = i, i + 2
            if p < M and q < M:
                res_edges.append((p, q))
        # Degree cap deg_max is satisfied for this chain construction when deg_max>=2

        return pd1_pairs, pd2_pairs, pbs_pair, gauss_edges, lambda_orbs, mf_orbs, res_edges

    def _hf_basis_state(self) -> List[int]:
        # Interleaved spin ordering [a0,b0,a1,b1,...]
        state = [0] * self.n_qubits
        filled_pairs = min(self.n_pairs, self.M)
        for k in range(filled_pairs):
            state[self._alpha_wire(k)] = 1
            state[self._beta_wire(k)] = 1
        if self.n_elec % 2 == 1 and self.M > 0:
            residual_orb = min(filled_pairs, self.M - 1)
            state[self._alpha_wire(residual_orb)] = 1
        return state

    # -----------------------
    # Circuit
    # -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-PBS-SAG-MF-IRLRJ (calibrated) ansatz.

        Param order: [PD1 | PD2 | PBS | SAG-exchange | lambdas | MF-LRJ | residual-J].
        """
        # Prepare HF reference state
        hf_state = self._hf_basis_state()
        if len(hf_state) > 0:
            qml.BasisState(state=qml.numpy.array(hf_state, dtype=int), wires=list(range(self.n_qubits)))

        idx = 0

        # PD Layer 1
        for (p, q) in self.pd1_pairs:
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=p, q=q))
            idx += 1

        # PD Layer 2
        for (p, q) in self.pd2_pairs:
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=p, q=q))
            idx += 1

        # PBS compressed pair-exchange (spin-adapted)
        if self.pbs_pair is not None:
            p, q = self.pbs_pair
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=p, q=q))
            idx += 1

        # Sparse spin-adapted Gaussian (local exchange up to d_loc)
        for (i, j) in self.gauss_edges:
            qml.OrbitalRotation(phi=params[idx], wires=self._orbital_rotation_wires(p=i, q=j))
            idx += 1

        # Diagonal one-body phases (lambda) applied identically to alpha/beta
        for orb in self.lambda_orbs:
            a = self._alpha_wire(orb)
            b = self._beta_wire(orb)
            lam = params[idx]
            qml.RZ(phi=lam, wires=a)
            qml.RZ(phi=lam, wires=b)
            idx += 1

        # Mode-funnel low-rank on-site Jastrow with fixed surrounding rotations U_r
        for orb in self.mf_orbs:
            # Choose a neighbor for funnel if available (prefer left)
            neighbor = orb - 1 if orb - 1 >= 0 else (orb + 1 if orb + 1 < self.M else None)
            if neighbor is not None and neighbor != orb:
                # U_r
                qml.OrbitalRotation(phi=self.phi_mf, wires=self._orbital_rotation_wires(p=orb, q=neighbor))
            # exp[-i a (n_a + n_b)^2] via RZ + ZZ on (alpha, beta) of orb
            a_w = self._alpha_wire(orb)
            b_w = self._beta_wire(orb)
            a_param = params[idx]
            qml.RZ(phi=-a_param, wires=a_w)
            qml.RZ(phi=-a_param, wires=b_w)
            qml.IsingZZ(phi=2.0 * a_param, wires=[a_w, b_w])
            # U_r^\dagger
            if neighbor is not None and neighbor != orb:
                qml.OrbitalRotation(phi=-self.phi_mf, wires=self._orbital_rotation_wires(p=orb, q=neighbor))
            idx += 1

        # Residual sparse Jastrow between second neighbors (spin-summed density)
        for (p, q) in self.res_edges:
            delta = params[idx]
            pa, pb = self._alpha_wire(p), self._beta_wire(p)
            qa, qb = self._alpha_wire(q), self._beta_wire(q)
            half = 0.5 * delta
            qml.IsingZZ(phi=half, wires=[pa, qa])
            qml.IsingZZ(phi=half, wires=[pa, qb])
            qml.IsingZZ(phi=half, wires=[pb, qa])
            qml.IsingZZ(phi=half, wires=[pb, qb])
            idx += 1

        # No measurements here; handled externally.
