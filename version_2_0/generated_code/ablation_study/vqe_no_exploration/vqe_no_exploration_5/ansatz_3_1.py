from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

from pennylane import numpy as pnp
import warnings

# Suppress deprecation warnings related to NumPy's __array_wrap__ signature
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class S2DBJPTEchoV3(BaseVQEAnsatz):
    """S2-DBJ-PTEcho-v3 ansatz.

    Normalized Adaptive-Rank SU(2)-Jastrow with PT echo sandwiching and paired Givens mixers.
    The ansatz is size-adaptive (independent of the number of qubits) and prepares an HF reference
    then applies per-layer: mixer -> PT(+kappa) -> Jastrow(bank1) -> PT(-kappa) -> mixer' -> Jastrow(bank2).

    Notes:
    - Jastrow bank implements exp(-i * theta * (sum_p u_p (n_pa + n_pb) + mu * sum_p u_p n_pa n_pb)^2)
      using canonical normalization u = v / ||v|| with v = W @ alpha + delta (delta optional).
    - Implementation decomposes the dominant diagonal contributions exactly:
        A = sum_i a_i n_i, where a_i duplicates u_p for spin-orbitals; applies exp(-i theta A^2)
        via single-qubit RZ terms and ZZ via CNOT-RZ-CNOT. The mu-part adds exp(-i theta mu^2 sum_p u_p^2 N_p).
      Cross-terms are omitted for practical depth, following a light-weight diagonal approximation.
    - PT blocks are FermionicDoubleExcitation on automatically chosen occupied→virtual pairs, with an echo.

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian (only get_* methods are used)
        layers (int, optional): number of macro layers L. Default 2.
        k_pt (int, optional): number of PT double-excitation edges per layer. Default 3.
        rank (int, optional): effective rank R_eff for the direction basis. Default 2.
        use_delta (bool, optional): enable per-spatial local tweaks delta via tanh-reparam. Default False.
        delta_max (float, optional): max magnitude for per-orbital delta if enabled. Default 0.2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        k_pt: int = 3,
        rank: int = 2,
        use_delta: bool = False,
        delta_max: float = 0.2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.k_pt: int = max(0, int(k_pt))
        self.rank: int = max(1, int(rank))
        self.use_delta: bool = bool(use_delta)
        self.delta_max: float = float(delta_max)

        # Derived sizes
        self.n_spatial: int = self.n_qubits // 2
        self.alpha_index = lambda p: 2 * p
        self.beta_index = lambda p: 2 * p + 1

        # HF reference filling (assume interleaved spin-orbital ordering)
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.n_occ_spin: int = int(pnp.clip(self.n_elec, 0, self.n_qubits))
        self.n_occ_spatial: int = self.n_occ_spin // 2

        # Precompute PT candidate (occupied→virtual) spatial pairs for all layers
        self.pt_pairs = self._build_pt_pairs(self.k_pt)

        # Precompute a fixed direction basis W in R^{rank x n_spatial}
        self.W = self._build_direction_basis(self.rank, self.n_spatial, self.n_occ_spatial)

        # Parameter counting
        mix_per_layer = 2 * max(0, self.n_spatial - 1)  # two mixer banks
        pt_per_layer = self.k_pt
        delta_per_bank = self.n_spatial if self.use_delta else 0
        jastrow_per_bank = 2 + self.rank + delta_per_bank  # theta, mu, alphas[, deltas]
        jastrow_per_layer = 2 * jastrow_per_bank
        self.n_params = self.layers * (mix_per_layer + pt_per_layer + jastrow_per_layer)

    # ----------------------- helpers -----------------------
    def _build_pt_pairs(self, k_pt: int) -> list[tuple[int, int]]:
        pairs: list[tuple[int, int]] = []
        m_occ = self.n_occ_spatial
        m = self.n_spatial
        m_virt = max(0, m - m_occ)
        if m_occ == 0 or m_virt == 0 or k_pt == 0:
            return pairs
        # start from top occupied and lowest virtual; cycle if more requested
        for t in range(k_pt):
            r = (m_occ - 1) - (t % m_occ)
            p = m_occ + (t % m_virt)
            if 0 <= r < m_occ and m_occ <= p < m:
                pairs.append((r, p))
        return pairs

    def _build_direction_basis(self, R: int, m: int, m_occ: int) -> pnp.ndarray:
        # W has shape (R, m)
        W = pnp.zeros((R, m))
        if m == 0:
            return W
        # Basis 1: occupied vs virtual contrast
        vec0 = pnp.concatenate(
            [pnp.full((m_occ,), -1.0), pnp.full((m - m_occ,), 1.0)]
        )
        W = W.copy()
        W[0, :] = W[0, :] + vec0
        if R >= 2:
            # Basis 2: centered linear ramp
            idx = pnp.arange(m, dtype=float)
            ramp = idx - (m - 1) / 2.0
            # remove mean to avoid redundancy with vec0/global shift
            ramp = ramp - pnp.mean(ramp)
            W[1, :] = W[1, :] + ramp
        # Additional DCT-like modes if needed
        for r in range(2, R):
            k = r  # frequency index
            idx = pnp.arange(m, dtype=float)
            mode = pnp.cos(pnp.pi * k * (idx + 0.5) / m)
            mode = mode - pnp.mean(mode)
            W[r, :] = W[r, :] + mode
        return W

    def _prepare_hf(self) -> None:
        # Flip first n_occ_spin wires to |1> for HF in interleaved ordering
        for w in range(self.n_occ_spin):
            qml.PauliX(wires=w)

    def _orbital_rotation_chain(self, betas: list[float]) -> None:
        # Apply nearest-neighbor spin-adapted Givens rotations (alpha&beta together)
        m = self.n_spatial
        Lb = min(len(betas), max(0, m - 1))
        for p in range(Lb):
            a0 = self.alpha_index(p)
            b0 = self.beta_index(p)
            a1 = self.alpha_index(p + 1)
            b1 = self.beta_index(p + 1)
            qml.OrbitalRotation(phi=betas[p], wires=[a0, b0, a1, b1])

    def _apply_zz_rotation(self, i: int, j: int, phi: float) -> None:
        # Implements exp(-i (phi/2) Z_i Z_j) via CNOT-RZ-CNOT
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=phi, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_exp_minus_i_lambda_n(self, wire: int, lam: float) -> None:
        # exp(-i lam n) = global * RZ(-lam)
        qml.RZ(phi=-lam, wires=wire)

    def _apply_exp_minus_i_lambda_ninj(self, i: int, j: int, lam: float) -> None:
        # Decompose exp(-i lam n_i n_j)
        # = e^{-i lam/4} e^{+i lam/4 Z_i} e^{+i lam/4 Z_j} e^{-i lam/4 Z_i Z_j}
        qml.RZ(phi=-lam / 2.0, wires=i)
        qml.RZ(phi=-lam / 2.0, wires=j)
        self._apply_zz_rotation(i, j, phi=lam / 2.0)

    def _normalize_direction(self, alphas: pnp.ndarray, delta: pnp.ndarray | None) -> pnp.ndarray:
        # v = W^T @ alphas + delta; normalize to unit L2
        v = self.W.T @ alphas
        if delta is not None:
            v = v + delta
        norm = pnp.linalg.norm(v) + 1e-12
        u = v / norm
        # safe fallback if all-zero
        return u

    def _apply_jastrow_bank(self, theta: float, mu: float, u_spatial: pnp.ndarray) -> None:
        # Implements exp(-i theta (A + mu B)^2) with A = sum_i a_i n_i, a_i duplicated per spin
        # Diagonal approximation: exp(-i theta A^2) * exp(-i theta mu^2 sum_p u_p^2 N_p)
        if self.n_qubits <= 0:
            return
        # Build per-spin-orbital weights a_i
        a = pnp.zeros((self.n_qubits,))
        for p in range(self.n_spatial):
            val = u_spatial[p]
            a = qml.math.scatter_element_add(a, (self.alpha_index(p),), val)
            a = qml.math.scatter_element_add(a, (self.beta_index(p),), val)
        # exp(-i theta sum_i a_i^2 n_i)
        for i in range(self.n_qubits):
            lam_i = theta * (a[i] ** 2)
            self._apply_exp_minus_i_lambda_n(i, lam_i)
        # exp(-i 2 theta sum_{i<j} a_i a_j n_i n_j)
        for i in range(self.n_qubits):
            ai = a[i]
            for j in range(i + 1, self.n_qubits):
                aj = a[j]
                lam_ij = 2.0 * theta * ai * aj
                self._apply_exp_minus_i_lambda_ninj(i, j, lam_ij)
        # exp(-i theta mu^2 sum_p u_p^2 N_p) with N_p = n_alpha n_beta
        for p in range(self.n_spatial):
            lam_p = theta * (mu ** 2) * (u_spatial[p] ** 2)
            i = self.alpha_index(p)
            j = self.beta_index(p)
            self._apply_exp_minus_i_lambda_ninj(i, j, lam_p)

    # ----------------------- circuit -----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-DBJ-PTEcho-v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): All trainable parameters flattened to shape (n_params,).
                Ordering per layer:
                  [ mixer(beta, p=0..M-2), PT(kappa, k=0..K-1),
                    J1(theta, mu, alpha[0..R-1][, delta_eta[0..M-1]]),
                    mixer'(beta', p=0..M-2),
                    J2(theta, mu, alpha[0..R-1][, delta_eta[0..M-1]]) ] × layers,
                with a PT echo using the same kappas but with negative sign placed between J1 and mixer'.
        """
        # Prepare HF state
        self._prepare_hf()

        idx = 0
        M = self.n_spatial
        for _layer in range(self.layers):
            # Mixer 1
            betas1 = []
            for _p in range(max(0, M - 1)):
                betas1.append(params[idx])
                idx += 1
            self._orbital_rotation_chain(betas1)

            # PT(+kappa)
            kappas_layer = []
            for _k in range(self.k_pt):
                if _k < len(self.pt_pairs):
                    kappa = params[idx]
                    idx += 1
                    kappas_layer.append(kappa)
                    r, p = self.pt_pairs[_k]
                    wires1 = [self.alpha_index(r), self.beta_index(r)]
                    wires2 = [self.alpha_index(p), self.beta_index(p)]
                    qml.FermionicDoubleExcitation(weight=kappa, wires1=wires1, wires2=wires2)
                else:
                    # no-op if fewer available pairs than requested
                    pass

            # Jastrow bank 1
            theta1 = params[idx]
            idx += 1
            mu1 = params[idx]
            idx += 1
            alphas1 = pnp.array([params[idx + r] for r in range(self.rank)])
            idx += self.rank
            delta1 = None
            if self.use_delta:
                etas = pnp.array([params[idx + p] for p in range(M)])
                idx += M
                delta1 = self.delta_max * pnp.tanh(etas)
            u1 = self._normalize_direction(alphas1, delta1)
            self._apply_jastrow_bank(theta=theta1, mu=mu1, u_spatial=u1)

            # PT(-kappa) echo
            for _k, kappa in enumerate(kappas_layer):
                r, p = self.pt_pairs[_k]
                wires1 = [self.alpha_index(r), self.beta_index(r)]
                wires2 = [self.alpha_index(p), self.beta_index(p)]
                qml.FermionicDoubleExcitation(weight=-kappa, wires1=wires1, wires2=wires2)

            # Mixer 2
            betas2 = []
            for _p in range(max(0, M - 1)):
                betas2.append(params[idx])
                idx += 1
            self._orbital_rotation_chain(betas2)

            # Jastrow bank 2
            theta2 = params[idx]
            idx += 1
            mu2 = params[idx]
            idx += 1
            alphas2 = pnp.array([params[idx + r] for r in range(self.rank)])
            idx += self.rank
            delta2 = None
            if self.use_delta:
                etas2 = pnp.array([params[idx + p] for p in range(M)])
                idx += M
                delta2 = self.delta_max * pnp.tanh(etas2)
            u2 = self._normalize_direction(alphas2, delta2)
            self._apply_jastrow_bank(theta=theta2, mu=mu2, u_spatial=u2)

        # done
        return None
