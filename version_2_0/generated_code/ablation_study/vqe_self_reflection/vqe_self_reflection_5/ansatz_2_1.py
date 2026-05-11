from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SPJv2Ansatz(BaseVQEAnsatz):
    """SR-PairFSN-Jastrow (SPJ) v2 — symmetry-aware, DF-guided low-rank SPJ

    A layered ansatz with three commuting/structured blocks per layer:
      - U_XY,ov: same-spin occ-virt single-excitation rotations (SingleExcitation),
                  with optional ASWAP-style primitive (FermionicSWAP) for strict symmetry at gate-level.
      - U_pair:  singlet pair-hopping between spatial orbitals (DoubleExcitation).
      - U_ZZ:    diagonal Jastrow of total-number fluctuations via ZZ couplings across spins.

    Low-rank factor tying is applied per block with synthetic, orthonormal bases that are
    independent of the system size and do not require integral access.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only allowed getter methods are used)
        L (int, optional): number of layers. If None, set heuristically (default: None -> 2 when ov exists, else 1)
        use_aswap (bool, optional): if True, use FermionicSWAP for U_XY,ov; otherwise use SingleExcitation (default: True)
        delta_B (float, optional): explained-variance threshold for occ-virt low-rank (default: 1e-6)
        delta_pair (float, optional): explained-variance threshold for pair block (default: 5e-6)
        delta_J (float, optional): explained-variance threshold for Jastrow block (default: 1e-6)
        E_cut (float, optional): per-mode energy proxy cutoff for pruning (default: 1e-6)
        max_rank_ov (Optional[int], optional): cap rank for occ-virt block; if None set to min(4, Rmax) (default: None)
        max_rank_pair (Optional[int], optional): cap rank for pair block; if None set to min(4, n_spatial) (default: None)
        max_rank_J (Optional[int], optional): cap rank for Jastrow; if None set to min(4, n_spatial) (default: None)
        fsn_order (str, optional): ordering for FSN application ("row" or "col"), default "row"

    Notes:
        - Hartree-Fock reference is prepared by filling lowest N_alpha and N_beta spin-orbitals.
          Spin-orbitals are assumed interleaved per spatial orbital: (p, alpha)=2p, (p, beta)=2p+1.
        - Trainable parameter vector shape is (n_params,). Per-layer parameters are grouped as
          [a_r]_r for U_XY,ov, then [c_k]_k for U_pair, then [b_t]_t for U_ZZ; repeated for each layer.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        use_aswap: bool = True,
        delta_B: float = 1e-6,
        delta_pair: float = 5e-6,
        delta_J: float = 1e-6,
        E_cut: float = 1e-6,
        max_rank_ov: Optional[int] = None,
        max_rank_pair: Optional[int] = None,
        max_rank_J: Optional[int] = None,
        fsn_order: str = "row",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Assume spin-orbitals interleaved per spatial orbital
        self.n_spatial: int = max(1, self.n_qubits // 2)

        # Electrons and HF reference occupation (closed-shell by default)
        nelec_active = self.hamiltonian.get_active_electrons()
        if nelec_active is None or int(nelec_active) <= 0:
            nelec_active = self.hamiltonian.get_electrons()
        nelec_active = int(nelec_active)
        nelec_active = max(0, min(nelec_active, 2 * self.n_spatial))
        self.n_alpha = nelec_active // 2
        self.n_beta = nelec_active - self.n_alpha
        # closed shell heuristic: truncate to min
        self.n_alpha = min(self.n_alpha, self.n_spatial)
        self.n_beta = min(self.n_beta, self.n_spatial)

        # Occ/virt spatial partition using HF
        self.n_occ_spatial = min(self.n_alpha, self.n_spatial)
        self.n_virt_spatial = max(0, self.n_spatial - self.n_occ_spatial)

        # FSN ordering option
        self.fsn_order = fsn_order
        self.use_aswap = bool(use_aswap)

        # Build HF reference bitstring (interleaved spin wires)
        self.hf_bitstring = self._build_hf_bitstring()

        # Precompute FSN occ-virt pair list over spatial orbitals
        self.occ_spatial = list(range(self.n_occ_spatial))
        self.virt_spatial = list(range(self.n_occ_spatial, self.n_spatial))
        self.ov_pairs: List[Tuple[int, int]] = self._build_fsn_pairs(self.occ_spatial, self.virt_spatial)

        # Low-rank bases setup (synthetic orthonormal modes: DCT-like)
        # occ-virt XY block
        Rmax_ov = max(0, min(self.n_occ_spatial, self.n_virt_spatial))
        if max_rank_ov is None:
            max_rank_ov = min(4, Rmax_ov)
        base_rank_ov = max(0, min(Rmax_ov, max_rank_ov))
        self.R_ov = self._select_rank(base_rank_ov, delta_B, E_cut)
        self.U_ov = self._orthonormal_basis(self.n_occ_spatial, self.R_ov)
        self.V_ov = self._orthonormal_basis(self.n_virt_spatial, self.R_ov)

        # Pair-hopping block
        if max_rank_pair is None:
            max_rank_pair = min(4, self.n_spatial)
        base_rank_pair = max(0, min(self.n_spatial, max_rank_pair))
        self.R_pair = self._select_rank(base_rank_pair, delta_pair, E_cut)
        self.S_pair = self._orthonormal_basis(self.n_spatial, self.R_pair)

        # Jastrow block
        if max_rank_J is None:
            max_rank_J = min(4, self.n_spatial)
        base_rank_J = max(0, min(self.n_spatial, max_rank_J))
        self.R_J = self._select_rank(base_rank_J, delta_J, E_cut)
        self.L_jast = self._orthonormal_basis(self.n_spatial, self.R_J)

        # Layers heuristic
        if L is None:
            L = 2 if (self.n_occ_spatial > 0 and self.n_virt_spatial > 0) else 1
        self.L = max(1, int(L))

        # Total number of parameters
        self.n_params = self.L * (self.R_ov + self.R_pair + self.R_J)

    def _build_hf_bitstring(self) -> qml.numpy.ndarray:
        """Construct HF reference bitstring with interleaved spin mapping.

        Returns:
            qml.numpy.ndarray: integer array of shape (n_qubits,) with 0/1 occupancy
        """
        import pennylane.numpy as qnp

        bitstr = qnp.zeros((self.n_qubits,), dtype=int)
        # Fill alpha electrons into lowest spatial orbitals
        for p in range(self.n_alpha):
            a_w = self._alpha_wire(p)
            if a_w < self.n_qubits:
                bitstr = qnp.array(bitstr)  # ensure new array for safety
                bitstr[a_w] = 1
        # Fill beta electrons
        for p in range(self.n_beta):
            b_w = self._beta_wire(p)
            if b_w < self.n_qubits:
                bitstr = qnp.array(bitstr)
                bitstr[b_w] = 1
        return bitstr

    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _build_fsn_pairs(
        self, occ: List[int], virt: List[int]
    ) -> List[Tuple[int, int]]:
        """Build a fixed sparse network (FSN) schedule of occ-virt spatial pairs.

        Args:
            occ (List[int]): occupied spatial indices
            virt (List[int]): virtual spatial indices
        Returns:
            List[Tuple[int,int]]: list of (p,q) spatial pairs
        """
        pairs: List[Tuple[int, int]] = []
        if self.fsn_order == "col":
            for q in virt:
                for p in occ:
                    pairs.append((p, q))
        else:
            for p in occ:
                for q in virt:
                    pairs.append((p, q))
        return pairs

    def _orthonormal_basis(self, n: int, r: int) -> qml.numpy.ndarray:
        """Generate r orthonormal columns (DCT-like) of length n.

        Args:
            n (int): dimension
            r (int): number of columns
        Returns:
            qml.numpy.ndarray: shape (n, r)
        """
        import pennylane.numpy as qnp

        if r <= 0 or n <= 0:
            return qnp.zeros((max(n, 1), 0))
        # DCT-II-like deterministic basis
        cols = []
        for k in range(r):
            v = qnp.array([math.cos(math.pi * (i + 0.5) * (k + 1) / n) for i in range(n)], dtype=float)
            # Orthonormalize simple: normalize only (columns are near-orthogonal for distinct k)
            norm = qnp.linalg.norm(v) + 1e-12
            v = v / norm
            cols.append(v)
        M = qnp.stack(cols, axis=1)
        # Final orthonormalization via QR for robustness
        if r <= n and r > 0:
            # qnp.linalg.qr returns Q,R; ensure deterministic orientation
            Q, _ = qnp.linalg.qr(M)
            M = Q[:, :r]
        return M

    def _select_rank(self, base_rank: int, delta: float, ecut: float) -> int:
        """Select rank via synthetic explained-variance and energy proxy pruning.

        Args:
            base_rank (int): maximum available modes
            delta (float): explained variance threshold (1 - cumulative fraction)
            ecut (float): energy proxy cutoff
        Returns:
            int: retained rank (>=0)
        """
        if base_rank <= 0:
            return 0
        import pennylane.numpy as qnp

        # Synthetic singular/eigen spectrum: exponentially decaying
        idx = qnp.arange(base_rank)
        s = qnp.exp(-0.7 * idx)  # fast decay encourages compact ranks
        total = qnp.sum(s ** 2)
        cum = 0.0
        R = 0
        for j in range(base_rank):
            cum = cum + float(s[j] ** 2)
            R = j + 1
            if cum >= (1.0 - float(delta)) * float(total):
                break
        # Energy proxy pruning
        keep = 0
        for j in range(R):
            if float(abs(s[j])) >= float(ecut):
                keep += 1
        R_final = max(1, keep) if base_rank > 0 else 0
        R_final = min(R_final, base_rank)
        return R_final

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPJ-v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        import pennylane.numpy as qnp

        # Prepare HF reference
        qml.BasisState(state=self.hf_bitstring, wires=list(range(self.n_qubits)))

        # Nothing to apply if no parameters
        if self.n_params == 0:
            return

        # Helper lambdas for wires
        alpha = self._alpha_wire
        beta = self._beta_wire

        idx = 0
        for _layer in range(self.L):
            # Parameter slices per block
            a = params[idx : idx + self.R_ov]
            idx = idx + self.R_ov
            c = params[idx : idx + self.R_pair]
            idx = idx + self.R_pair
            b = params[idx : idx + self.R_J]
            idx = idx + self.R_J

            # 1) U_XY,ov: same-spin occ-virt singles with low-rank tying
            if self.R_ov > 0 and len(self.ov_pairs) > 0:
                for (p, q) in self.ov_pairs:
                    # theta_{pq} = sum_r a_r U[p,r] V[q,r]
                    if self.R_ov == 1:
                        theta_pq = a[0] * self.U_ov[p, 0] * (self.V_ov[q - self.n_occ_spatial, 0] if self.n_virt_spatial > 0 else 0.0)
                    else:
                        uvec = self.U_ov[p, :]
                        vvec = self.V_ov[q - self.n_occ_spatial, :]
                        theta_pq = qnp.sum(a * uvec * vvec)
                    # Apply to alpha and beta spins separately (conserves N and S_z)
                    wa = [alpha(p), alpha(q)]
                    wb = [beta(p), beta(q)]
                    if self.use_aswap:
                        qml.FermionicSWAP(phi=theta_pq, wires=wa)
                        qml.FermionicSWAP(phi=theta_pq, wires=wb)
                    else:
                        qml.SingleExcitation(phi=theta_pq, wires=wa)
                        qml.SingleExcitation(phi=theta_pq, wires=wb)

            # 2) U_pair: singlet pair-hopping between spatial orbitals
            if self.R_pair > 0 and len(self.ov_pairs) > 0:
                for (p, q) in self.ov_pairs:
                    # kappa_{pq} = sum_k c_k s_k(p) s_k(q)
                    if self.R_pair == 1:
                        kappa_pq = c[0] * self.S_pair[p, 0] * self.S_pair[q, 0]
                    else:
                        sval = qnp.sum(c * self.S_pair[p, :] * self.S_pair[q, :])
                        kappa_pq = sval
                    wires4 = [alpha(p), beta(p), alpha(q), beta(q)]
                    qml.DoubleExcitation(phi=kappa_pq, wires=wires4)

            # 3) U_ZZ: diagonal Jastrow of total-number fluctuations
            # (n_{pα}+n_{pβ}-1)(n_{qα}+n_{qβ}-1) = 1/4 * sum_{σ,τ} Z_{pσ} Z_{qτ}
            if self.R_J > 0 and self.n_spatial > 1:
                for p in range(self.n_spatial - 1):
                    for q in range(p + 1, self.n_spatial):
                        if self.R_J == 1:
                            gamma_pq = b[0] * self.L_jast[p, 0] * self.L_jast[q, 0]
                        else:
                            gamma_pq = qnp.sum(b * self.L_jast[p, :] * self.L_jast[q, :])
                        # Each ZZ term uses phi = -gamma/2 to match exp(i * gamma/4 * ZZ)
                        phi = -0.5 * gamma_pq
                        qml.IsingZZ(phi=phi, wires=[alpha(p), alpha(q)])
                        qml.IsingZZ(phi=phi, wires=[alpha(p), beta(q)])
                        qml.IsingZZ(phi=phi, wires=[beta(p), alpha(q)])
                        qml.IsingZZ(phi=phi, wires=[beta(p), beta(q)])
