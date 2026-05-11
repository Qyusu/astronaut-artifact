from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class SPJGCAnsatz(BaseVQEAnsatz):
    """SR-PairFSN-Jastrow + Group-Commutator (SPJ-GC) — Final Refined

    Layered ansatz with per-layer composition:
        U_XY,ov -> U_pair -> U_ZZ -> U_gc(ε)
    where U_gc(ε) = U_XY(+ε) U_ZZ(+ε) U_XY(-ε) U_ZZ(-ε).

    - U_XY,ov: Spin-restricted occ-virt same-spin Givens (qml.SingleExcitation on α and β),
               low-rank tied via θ_ov(p,q) = Σ_r a_r U[p,r] V[q,r].
    - U_pair:  Singlet pair-hopping via qml.DoubleExcitation between spatial orbitals p and q,
               low-rank tied via κ(p,q) = Σ_k c_k s_k(p) s_k(q).
    - U_ZZ:    Commuting diagonal Jastrow using IsingZZ across spins with
               γ(p,q) = Σ_t b_t L[p,t] L[q,t].
    - U_gc:    Reuses XY and ZZ with ±ε scaling to capture commutator effects.

    Hyperparameters are auto-initialized to practical defaults and are independent of qubit count.

    Args:
        device (BaseDevice): device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        L (Optional[int]): number of layers (default: 2 if occ-virt exists else 1)
        eta_F (float): cumulative energy (explained-variance) threshold for synthetic rank selection (default: 0.999)
        R_ov_max (Optional[int]): cap for occ-virt low-rank (default: auto from system size)
        R_pair_max (Optional[int]): cap for pair low-rank (default: auto from system size)
        R_J_max (Optional[int]): cap for Jastrow low-rank (default: auto from system size)
        use_two_eps (bool): if True, use two ε scalars per layer (ε_XY, ε_ZZ). Otherwise single ε (default: False)
        eps_bound_scale (float): scale factor for ε clipping bounds (default: 1.0)
        scheduler (str): FSN scheduling policy for occ-virt pairs (default: 'FSN-edgecolor')
        compile_mode (str): placeholder for compilation strategy (default: 'commuting-diagonalise')

    Notes:
        - Spin-orbitals are assumed interleaved per spatial orbital: (p,α)=2p, (p,β)=2p+1.
        - HF reference is prepared automatically from active-electron count, filling lowest orbitals.
        - Parameters per layer are grouped as [a_r]_r + [c_k]_k + [b_t]_t + [ε] (or [ε_XY, ε_ZZ]).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        eta_F: float = 0.999,
        R_ov_max: Optional[int] = None,
        R_pair_max: Optional[int] = None,
        R_J_max: Optional[int] = None,
        use_two_eps: bool = False,
        eps_bound_scale: float = 1.0,
        scheduler: str = "FSN-edgecolor",
        compile_mode: str = "commuting-diagonalise",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electron numbers (active electrons preferred if provided)
        nelec_active = self.hamiltonian.get_active_electrons()
        if nelec_active is None or int(nelec_active) <= 0:
            nelec_active = self.hamiltonian.get_electrons()
        nelec_active = int(nelec_active)
        nelec_active = max(0, min(nelec_active, 2 * self.n_spatial))
        # Closed-shell heuristic
        self.n_alpha = min(nelec_active // 2, self.n_spatial)
        self.n_beta = min(nelec_active - self.n_alpha, self.n_spatial)

        # Occupied/virtual spatial partitions from HF occupations
        self.n_occ_spatial = min(self.n_alpha, self.n_spatial)
        self.n_virt_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # Scheduling and compile flags (stored for completeness)
        self.scheduler = scheduler
        self.compile_mode = compile_mode
        self.use_two_eps = bool(use_two_eps)

        # Build HF reference bitstring
        self.hf_bitstring = self._build_hf_bitstring()

        # FSN occ-virt spatial pairs (bipartite)
        self.occ_spatial = list(range(self.n_occ_spatial))
        self.virt_spatial = list(range(self.n_occ_spatial, self.n_spatial))
        self.ov_pairs: List[Tuple[int, int]] = self._build_fsn_pairs(self.occ_spatial, self.virt_spatial)

        # Auto rank caps (based on total spin orbitals N = n_qubits)
        N = max(1, self.n_qubits)
        if R_ov_max is None:
            R_ov_max = min(max(8, N // 8), 128)
        if R_pair_max is None:
            R_pair_max = min(max(8, N // 16), 64)
        if R_J_max is None:
            R_J_max = min(max(16, N // 8), 128)

        # Synthetic low-rank bases (orthonormal columns) and automatic rank selection
        # using an exponentially decaying surrogate spectrum tuned by eta_F.
        self.eta_F = float(eta_F)

        # occ-virt block
        Rmax_ov = max(0, min(self.n_occ_spatial, self.n_virt_spatial, R_ov_max))
        self.R_ov = self._select_rank_from_threshold(Rmax_ov, self.eta_F)
        self.U_ov = self._orthonormal_basis(self.n_occ_spatial, self.R_ov)
        self.V_ov = self._orthonormal_basis(self.n_virt_spatial, self.R_ov)

        # pair block over all spatial orbitals (tied factors)
        Rmax_pair = max(0, min(self.n_spatial, R_pair_max))
        self.R_pair = self._select_rank_from_threshold(Rmax_pair, self.eta_F)
        self.S_pair = self._orthonormal_basis(self.n_spatial, self.R_pair)

        # Jastrow block
        Rmax_J = max(0, min(self.n_spatial, R_J_max))
        self.R_J = self._select_rank_from_threshold(Rmax_J, self.eta_F)
        self.L_jast = self._orthonormal_basis(self.n_spatial, self.R_J)

        # Layers
        if L is None:
            L = 2 if (self.n_occ_spatial > 0 and self.n_virt_spatial > 0) else 1
        self.L = max(1, int(L))

        # ε bounds (generator-norm-aware in spirit; here set to conservative defaults and scaled)
        self.eps_max = 0.4 * float(eps_bound_scale)
        self.eps_init = 0.15 * float(eps_bound_scale)

        # Total number of parameters to be optimized
        eps_per_layer = 2 if self.use_two_eps else 1
        self.n_params = self.L * (self.R_ov + self.R_pair + self.R_J + eps_per_layer)

    # ------------------------- helper utilities -------------------------
    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _build_hf_bitstring(self) -> np.ndarray:
        bitstr = np.zeros((self.n_qubits,), dtype=int)
        # Fill α
        for p in range(self.n_alpha):
            w = self._alpha_wire(p)
            if w < self.n_qubits:
                bitstr[w] = 1
        # Fill β
        for p in range(self.n_beta):
            w = self._beta_wire(p)
            if w < self.n_qubits:
                bitstr[w] = 1
        return bitstr

    def _build_fsn_pairs(self, occ: List[int], virt: List[int]) -> List[Tuple[int, int]]:
        # Simple deterministic FSN: row-major over occ then virt
        pairs: List[Tuple[int, int]] = []
        for p in occ:
            for q in virt:
                pairs.append((p, q))
        return pairs

    def _orthonormal_basis(self, n: int, r: int) -> np.ndarray:
        if r <= 0 or n <= 0:
            return np.zeros((max(n, 1), 0), dtype=float)
        cols = []
        for k in range(r):
            v = np.array([math.cos(math.pi * (i + 0.5) * (k + 1) / n) for i in range(n)], dtype=float)
            v = v / (np.linalg.norm(v) + 1e-12)
            cols.append(v)
        M = np.stack(cols, axis=1)
        Q, _ = np.linalg.qr(M)
        return Q[:, :r]

    def _select_rank_from_threshold(self, base_rank: int, eta: float) -> int:
        if base_rank <= 0:
            return 0
        # Surrogate singular values with exponential decay
        s = np.exp(-0.7 * np.arange(base_rank))
        total = float(np.sum(s ** 2))
        cum = 0.0
        R = 0
        for j in range(base_rank):
            cum += float(s[j] ** 2)
            R = j + 1
            if cum / total >= float(eta):
                break
        R = max(1, min(R, base_rank))
        return R

    # ------------------------- blocks application -------------------------
    def _apply_xy_block(self, a_vec, scale: float) -> None:
        import pennylane.numpy as qnp

        if self.R_ov == 0 or len(self.ov_pairs) == 0:
            return
        alpha = self._alpha_wire
        beta = self._beta_wire
        for (p, q) in self.ov_pairs:
            # θ_{pq} = Σ_r a_r U[p,r] V[q,r]
            if self.R_ov == 1:
                j = q - self.n_occ_spatial
                theta_pq = a_vec[0] * self.U_ov[p, 0] * (self.V_ov[j, 0] if self.n_virt_spatial > 0 else 0.0)
            else:
                j = q - self.n_occ_spatial
                theta_pq = qnp.sum(a_vec * self.U_ov[p, :] * self.V_ov[j, :])
            angle = scale * theta_pq
            qml.SingleExcitation(phi=angle, wires=[alpha(p), alpha(q)])
            qml.SingleExcitation(phi=angle, wires=[beta(p), beta(q)])

    def _apply_pair_block(self, c_vec) -> None:
        import pennylane.numpy as qnp

        if self.R_pair == 0 or len(self.ov_pairs) == 0:
            return
        alpha = self._alpha_wire
        beta = self._beta_wire
        for (p, q) in self.ov_pairs:
            if self.R_pair == 1:
                kappa_pq = c_vec[0] * self.S_pair[p, 0] * self.S_pair[q, 0]
            else:
                kappa_pq = qnp.sum(c_vec * self.S_pair[p, :] * self.S_pair[q, :])
            qml.DoubleExcitation(phi=kappa_pq, wires=[alpha(p), beta(p), alpha(q), beta(q)])

    def _apply_zz_block(self, b_vec, scale: float) -> None:
        import pennylane.numpy as qnp

        if self.R_J == 0 or self.n_spatial <= 1:
            return
        alpha = self._alpha_wire
        beta = self._beta_wire
        for p in range(self.n_spatial - 1):
            for q in range(p + 1, self.n_spatial):
                if self.R_J == 1:
                    gamma_pq = b_vec[0] * self.L_jast[p, 0] * self.L_jast[q, 0]
                else:
                    gamma_pq = qnp.sum(b_vec * self.L_jast[p, :] * self.L_jast[q, :])
                phi = -0.5 * scale * gamma_pq
                qml.IsingZZ(phi=phi, wires=[alpha(p), alpha(q)])
                qml.IsingZZ(phi=phi, wires=[alpha(p), beta(q)])
                qml.IsingZZ(phi=phi, wires=[beta(p), alpha(q)])
                qml.IsingZZ(phi=phi, wires=[beta(p), beta(q)])

    # ------------------------------ circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-GC ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
                Per layer order: a_r (R_ov) | c_k (R_pair) | b_t (R_J) | eps (or eps_XY, eps_ZZ).
        """
        import pennylane.numpy as qnp

        # Prepare HF reference state
        qml.BasisState(state=self.hf_bitstring, wires=list(range(self.n_qubits)))

        if self.n_params == 0:
            return

        idx = 0
        for _layer in range(self.L):
            a = params[idx : idx + self.R_ov]
            idx += self.R_ov
            c = params[idx : idx + self.R_pair]
            idx += self.R_pair
            b = params[idx : idx + self.R_J]
            idx += self.R_J

            if self.use_two_eps:
                eps_xy = params[idx]
                eps_zz = params[idx + 1]
                idx += 2
                # clip to conservative bounds without modifying params
                eps_xy = qnp.clip(eps_xy, -self.eps_max, self.eps_max)
                eps_zz = qnp.clip(eps_zz, -self.eps_max, self.eps_max)
            else:
                eps = params[idx]
                idx += 1
                eps = qnp.clip(eps, -self.eps_max, self.eps_max)
                eps_xy = eps
                eps_zz = eps

            # Base SPJ blocks
            self._apply_xy_block(a_vec=a, scale=1.0)
            self._apply_pair_block(c_vec=c)
            self._apply_zz_block(b_vec=b, scale=1.0)

            # Group-commutator macro step: XY(+ε) ZZ(+ε) XY(-ε) ZZ(-ε)
            if (self.R_ov > 0 or self.R_J > 0):
                self._apply_xy_block(a_vec=a, scale=eps_xy)
                self._apply_zz_block(b_vec=b, scale=eps_zz)
                self._apply_xy_block(a_vec=a, scale=-eps_xy)
                self._apply_zz_block(b_vec=b, scale=-eps_zz)
