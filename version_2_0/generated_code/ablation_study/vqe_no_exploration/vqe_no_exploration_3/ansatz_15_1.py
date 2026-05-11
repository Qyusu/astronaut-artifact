from typing import Optional, List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress NumPy 2.0 deprecation warning originating from external libs
warnings.filterwarnings(
    "ignore",
    message=r".*__array_wrap__ must accept context and return_scalar arguments.*",
    category=DeprecationWarning,
)


class KHEX_kJ_CS_PEXLF_v2_0(BaseVQEAnsatz):
    """kHEX-kJ-CS-PEXLF v2.0 — Quantized, Router-Aware Low-Rank Jastrow with Adaptive Monitors

    This ansatz prepares an HF reference and applies:
      - seed hardware-efficient (HEX-like) and PEX-style mixers (fixed, non-trainable defaults),
      - an optional FFT-like basis change (Hadamards),
      - a low-rank Jastrow e^{i sigma_r (sum_p u_hat_{rp} N_p)^2} with quantized u_hat (B bits),
      - layered structure with particle-conserving single-excitation chains (Givens-like),
        on-site pair-Z sandwiches, PEX (pair-exchange) mixers, and ZZ-hex entanglers.

    The ansatz scales with the number of spin-orbitals (n_qubits) and is independent of a fixed size.

    Notes:
      - Only the listed MolecularHamiltonian accessors are used.
      - No measurements are included; this is a pure state-preparation ansatz.

    Args:
        device: Backend device wrapper (unused in the circuit definition but kept for API compatibility).
        hamiltonian: MolecularHamiltonian object (accessed only via allowed get_* methods).
        layers: Number of repeating correlation layers L.
        rank: Low-rank Jastrow rank R; if None, chosen adaptively from system size.
        mode: Implementation mode tag ('A'|'B'|'C'); informational only for now.
        quantize_bits: Initial quantization bitwidth B for low-rank vectors.
        min_bits: Minimum allowed bitwidth for quantization safety.
        max_bits: Maximum allowed bitwidth; if tolerance not met by B<=max_bits, the current B is kept.
        quant_tol_mHa: Quantization bias tolerance (mHa) used for a conservative veto check.
        sigma_bound: Conservative bound for |sigma_r| used in the quantization bias estimate.
        use_fft: If True, apply a simple Hadamard layer as an FFT-like change of basis and its inverse.
        j_hex_repeats: Repeats k for pre-Jastrow ZZ-hex entangler depth.
        seed_hex_angle: Fixed small angle for seed HEX mixer.
        seed_pex_angle: Fixed small angle for seed PEX mixers.
        pairz_enabled: Enable the on-site pair-Z sandwich in each layer.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank: Optional[int] = None,
        mode: str = "A",
        quantize_bits: int = 8,
        min_bits: int = 6,
        max_bits: int = 12,
        quant_tol_mHa: float = 1e-4,
        sigma_bound: float = 0.2,
        use_fft: bool = False,
        j_hex_repeats: int = 1,
        seed_hex_angle: float = 0.08,
        seed_pex_angle: float = 0.05,
        pairz_enabled: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.layers = int(max(1, layers))
        self.mode = mode
        self.use_fft = bool(use_fft)
        self.j_hex_repeats = int(max(0, j_hex_repeats))
        self.seed_hex_angle = float(seed_hex_angle)
        self.seed_pex_angle = float(seed_pex_angle)
        self.pairz_enabled = bool(pairz_enabled)

        # System sizes
        self.M = self.n_qubits // 2  # spatial orbitals
        self.has_odd_qubit = (self.n_qubits % 2) == 1

        # Choose low-rank R
        if rank is None:
            # Conservative default: small but expressive rank, capped by orbitals
            self.R = int(min(max(4, self.M // 2 if self.M >= 6 else self.M), min(8, self.M)))
            self.R = max(1, self.R)
        else:
            self.R = int(max(1, min(rank, max(1, self.M))))

        # Quantization configuration
        self.min_bits = int(max(1, min_bits))
        self.max_bits = int(max(self.min_bits, max_bits))
        self.quant_tol_mHa = float(max(0.0, quant_tol_mHa))
        self.sigma_bound = float(max(0.0, sigma_bound))
        self.quantize_bits = int(max(self.min_bits, min(quantize_bits, self.max_bits)))

        # Build HF initialization bitstring (fill first Ne spin-orbitals)
        self._hf_state = self._build_hf_state()

        # Precompute quantized low-rank vectors u_hat[r, p] using an orthonormal DCT-II basis over p
        self.u_hat = self._build_quantized_low_rank_vectors()

        # Parameter bookkeeping
        # Global Jastrow phases (R), pre-J ZZ-hex entanglers (j_hex_repeats)
        n_global = self.R + self.j_hex_repeats

        # Per-layer parameters:
        # - SA chain over both spin chains: 2*(M-1)
        # - pair-Z sandwich: beta_pairZ (1) + zeta_p per spatial orbital (M)
        # - S_g basis rotate around J: theta_Sg (1)
        # - PEX nearest-neighbor across both spins: (M-1)
        # - post block hex ZZ: gamma2 (1)
        per_layer = 2 * max(0, self.M - 1) + (1 + self.M) + 1 + max(0, self.M - 1) + 1
        self._per_layer_counts = {
            "sa": 2 * max(0, self.M - 1),
            "beta_pairz": 1,
            "zeta": self.M,
            "theta_sg": 1,
            "pex": max(0, self.M - 1),
            "gamma2": 1,
        }

        self.n_params = n_global + self.layers * per_layer

        # Precompute wire groupings for convenience
        self._spin_pairs = [(2 * p, 2 * p + 1) for p in range(self.M) if 2 * p + 1 < self.n_qubits]
        self._nn_bonds_spin0 = [(2 * p, 2 * (p + 1)) for p in range(self.M - 1)]
        self._nn_bonds_spin1 = [(2 * p + 1, 2 * (p + 1) + 1) for p in range(self.M - 1) if 2 * (p + 1) + 1 < self.n_qubits]

    def _build_hf_state(self) -> qml.numpy.ndarray:
        """Construct an HF reference bitstring filling the lowest Ne spin-orbitals."""
        N = self.n_qubits
        Ne = int(self.hamiltonian.get_electrons())
        Ne = max(0, min(Ne, N))
        state = qml.numpy.zeros(N, dtype=int)
        if Ne > 0:
            state[:Ne] = 1
        return state

    def _dct_vector(self, r: int, M: int) -> qml.numpy.ndarray:
        """DCT-II orthonormal basis vector over p=0..M-1."""
        p = qml.numpy.arange(M)
        if r == 0:
            vec = qml.numpy.ones(M) / math.sqrt(M)
        else:
            vec = math.sqrt(2.0 / M) * qml.numpy.cos(math.pi * (p + 0.5) * r / M)
        return vec

    def _quantize(self, vec: qml.numpy.ndarray, bits: int) -> qml.numpy.ndarray:
        vmax = qml.numpy.max(qml.numpy.abs(vec))
        if vmax == 0:
            return qml.numpy.zeros_like(vec)
        levels = 2 ** int(bits)
        step = 2 * vmax / (levels - 1)
        q = qml.numpy.round((vec + vmax) / step) * step - vmax
        return q

    def _quant_error_bound_total(self, u_hats: qml.numpy.ndarray, deltas: qml.numpy.ndarray) -> float:
        # Conservative operator-norm bound, summed across ranks with |sigma_r| ≤ sigma_bound
        # ||ΔG|| ≤ 2 ||Δu||_1 (2 ||û||_1 + ||Δu||_1)
        # Total bias ≤ sum_r |σ_r| * ||ΔG_r|| ≤ R * sigma_bound * 2*ϵ * (2*U1 + ϵ)
        eps_per_r = qml.numpy.sum(qml.numpy.abs(deltas), axis=1)  # shape (R,)
        U1_per_r = qml.numpy.sum(qml.numpy.abs(u_hats), axis=1)
        bound_per_r = 2.0 * eps_per_r * (2.0 * U1_per_r + eps_per_r)
        total = float(self.sigma_bound) * float(qml.numpy.sum(bound_per_r))
        return total

    def _build_quantized_low_rank_vectors(self) -> qml.numpy.ndarray:
        # Build R DCT-II basis vectors and quantize with adaptive bitwidth increase if needed
        if self.M <= 0:
            return qml.numpy.zeros((self.R, 0))
        U = qml.numpy.stack([self._dct_vector(r, self.M) for r in range(self.R)], axis=0)
        bits = int(self.quantize_bits)
        u_hat = qml.numpy.stack([self._quantize(U[r], bits) for r in range(self.R)], axis=0)
        deltas = U - u_hat

        # Convert tolerance from mHa to Ha (just scale; relative bound used here)
        tol = float(self.quant_tol_mHa) * 1e-3
        # Try to raise bitwidth conservatively if bound exceeds tolerance
        while bits < self.max_bits:
            est = self._quant_error_bound_total(u_hat, deltas)
            if est <= tol:
                break
            bits += 1
            u_hat = qml.numpy.stack([self._quantize(U[r], bits) for r in range(self.R)], axis=0)
            deltas = U - u_hat
        # Final u_hat stored (constants wrt trainable params)
        self.quantize_bits = bits
        return u_hat

    def _apply_seed_mixers(self) -> None:
        # Hardware-efficient seed within spin pairs (small Givens-like mixers)
        chi = float(self.seed_hex_angle)
        if abs(chi) > 0.0:
            for a, b in self._spin_pairs:
                qml.SingleExcitation(phi=chi, wires=[a, b])
        # PEX seed across nearest neighbors for both spins
        kappa = float(self.seed_pex_angle)
        if abs(kappa) > 0.0:
            for i, j in self._nn_bonds_spin0:
                qml.SingleExcitation(phi=kappa, wires=[i, j])
            for i, j in self._nn_bonds_spin1:
                qml.SingleExcitation(phi=kappa, wires=[i, j])

    def _apply_fft_like(self) -> None:
        # Simple Hadamard layer as a proxy for FFT-like change of basis
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _apply_hex_zz_chain(self, gamma: qml.numpy.ndarray) -> None:
        # Apply ZZ entanglers along both spin chains
        g = gamma
        for i, j in self._nn_bonds_spin0:
            qml.IsingZZ(phi=g, wires=[i, j])
        for i, j in self._nn_bonds_spin1:
            qml.IsingZZ(phi=g, wires=[i, j])

    def _apply_low_rank_jastrow(self, sigma: qml.numpy.ndarray) -> None:
        # Implements product over r: exp(i sigma_r (sum_p u_hat_{rp} N_p)^2)
        # N_p = n_{2p} + n_{2p+1}. Use RZ for singles (global phase ignored) and ControlledPhaseShift for n_i n_j parts.
        R = self.R
        M = self.M
        for r in range(R):
            sr = sigma[r]
            u = self.u_hat[r]
            if M == 0:
                continue
            # Singles terms: for each spatial orbital p, add phase sigma_r * (u_p^2) on both spin orbitals
            for p in range(M):
                a = 2 * p
                b = a + 1
                up2 = u[p] * u[p]
                theta_single = sr * up2
                if a < self.n_qubits:
                    qml.RZ(phi=theta_single, wires=a)
                if b < self.n_qubits:
                    qml.RZ(phi=theta_single, wires=b)
                # Intra-orbital pair term: 2 * sigma_r * u_p^2 on |11> of (a,b)
                if b < self.n_qubits:
                    qml.ControlledPhaseShift(phi=2.0 * sr * up2, wires=[a, b])
            # Inter-orbital pair terms: for p<q, all spin combinations
            for p in range(M):
                a0 = 2 * p
                a1 = a0 + 1
                for q in range(p + 1, M):
                    b0 = 2 * q
                    b1 = b0 + 1
                    coeff = 2.0 * sr * (u[p] * u[q])
                    if a0 < self.n_qubits and b0 < self.n_qubits:
                        qml.ControlledPhaseShift(phi=coeff, wires=[a0, b0])
                    if a0 < self.n_qubits and b1 < self.n_qubits:
                        qml.ControlledPhaseShift(phi=coeff, wires=[a0, b1])
                    if a1 < self.n_qubits and b0 < self.n_qubits:
                        qml.ControlledPhaseShift(phi=coeff, wires=[a1, b0])
                    if a1 < self.n_qubits and b1 < self.n_qubits:
                        qml.ControlledPhaseShift(phi=coeff, wires=[a1, b1])

    def _apply_sa_chain(self, thetas_spin0: qml.numpy.ndarray, thetas_spin1: qml.numpy.ndarray) -> None:
        # Particle-conserving single-excitation chain on both spin ladders
        for (i, j), theta in zip(self._nn_bonds_spin0, thetas_spin0):
            qml.SingleExcitation(phi=theta, wires=[i, j])
        for (i, j), theta in zip(self._nn_bonds_spin1, thetas_spin1):
            qml.SingleExcitation(phi=theta, wires=[i, j])

    def _apply_pairz_sandwich(self, beta: qml.numpy.ndarray, zetas: qml.numpy.ndarray) -> None:
        if not self.pairz_enabled:
            return
        # For each spatial orbital (a,b): U_XY(beta/2) * exp(-i zeta (2 n_a n_b - n_a - n_b)) * U_XY(-beta/2)
        bhalf = 0.5 * beta
        for idx, (a, b) in enumerate(self._spin_pairs):
            qml.SingleExcitation(phi=bhalf, wires=[a, b])
            z = zetas[idx]
            # exp(-i 2 z n_a n_b)
            qml.ControlledPhaseShift(phi=-2.0 * z, wires=[a, b])
            # e^{+i z n_a} e^{+i z n_b} up to global phase via RZ(z)
            qml.RZ(phi=z, wires=a)
            qml.RZ(phi=z, wires=b)
            qml.SingleExcitation(phi=-bhalf, wires=[a, b])

    def _apply_Sg_rotate(self, theta: qml.numpy.ndarray) -> None:
        # Simple collective mixer across both spin ladders (even-odd sweep)
        t = theta
        for i, j in self._nn_bonds_spin0:
            qml.SingleExcitation(phi=t, wires=[i, j])
        for i, j in self._nn_bonds_spin1:
            qml.SingleExcitation(phi=t, wires=[i, j])

    def _apply_pex_mixers(self, kappas: qml.numpy.ndarray) -> None:
        # Nearest-neighbor PEX across spatial neighbors for both spin ladders, share angle per bond
        for (i, j), kappa in zip(self._nn_bonds_spin0, kappas):
            qml.SingleExcitation(phi=kappa, wires=[i, j])
        # mirror the same angles on spin-1 to keep bond indexing consistent
        for (i, j), kappa in zip(self._nn_bonds_spin1, kappas):
            qml.SingleExcitation(phi=kappa, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the kHEX-kJ-CS-PEXLF v2.0 ansatz.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,).
                Indexing scheme:
                  - First R entries: Jastrow phase sigmas [R]
                  - Next j_hex_repeats entries: pre-J ZZ-hex angles [j_hex_repeats]
                  - Then for each layer ℓ in [0..L-1]:
                      sa_spin0 (M-1), sa_spin1 (M-1), beta_pairZ (1), zeta (M), theta_Sg (1), pex (M-1), gamma2 (1)
        """
        # 0) Initialize HF state
        qml.BasisState(state=self._hf_state, wires=range(self.n_qubits))

        # 1) Seed mixers (fixed small angles)
        self._apply_seed_mixers()

        # 2) Optional FFT-like change of basis (U_FFT)
        if self.use_fft:
            self._apply_fft_like()

        # 3) Pre-J hex ZZ blocks controlled by trainable gammas
        idx = 0
        sigmas = params[idx : idx + self.R]
        idx += self.R
        gammas_pre = params[idx : idx + self.j_hex_repeats]
        idx += self.j_hex_repeats
        for g in gammas_pre:
            self._apply_hex_zz_chain(gamma=g)

        # 4) Low-rank Jastrow (global block)
        if self.R > 0 and self.M > 0:
            self._apply_low_rank_jastrow(sigma=sigmas)

        # 5) Inverse FFT-like (U_FFT^dagger)
        if self.use_fft:
            self._apply_fft_like()

        # 6) Layered correlation structure
        for _layer in range(self.layers):
            # SA chains
            n_sa_half = max(0, self.M - 1)
            sa0 = params[idx : idx + n_sa_half]
            idx += n_sa_half
            sa1 = params[idx : idx + n_sa_half]
            idx += n_sa_half
            self._apply_sa_chain(thetas_spin0=sa0, thetas_spin1=sa1)

            # Pair-Z sandwich
            beta = params[idx]
            idx += 1
            zetas = params[idx : idx + self.M]
            idx += self.M
            self._apply_pairz_sandwich(beta=beta, zetas=zetas)

            # S_g rotate, PEX, and post-hex
            theta_sg = params[idx]
            idx += 1
            self._apply_Sg_rotate(theta=theta_sg)

            n_bonds = max(0, self.M - 1)
            kappas = params[idx : idx + n_bonds]
            idx += n_bonds
            self._apply_pex_mixers(kappas=kappas)

            gamma2 = params[idx]
            idx += 1
            self._apply_hex_zz_chain(gamma=gamma2)

        # End of ansatz (no measurements here)
        return None
