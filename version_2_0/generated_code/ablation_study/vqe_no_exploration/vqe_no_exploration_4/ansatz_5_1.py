from typing import cast, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple
import numpy as np


class OFXJRSv12(BaseVQEAnsatz):
    """OFX-JRS v1.2 — Compiled-Safe SU(2)-Anchored OFX-JRS with Quantitative fFFT Selector and Hardened Untying & Boost Protocols

    A hardware- and qubit-count-agnostic SU(2)-anchored ansatz implementing
    spin-summed XY entanglers (E_{pq}), density-density Jastrow phases (n_p n_q),
    a truncated fermionic-FFT-inspired Gaussian layer (optional), and an echo-style
    commutator boost with conservative defaults.

    The ansatz prepares a Hartree-Fock reference and then applies structured, shared-parameter
    layers that preserve spin symmetry by pairing alpha/beta wires. Defaults are tuned for
    robust accuracy across small/medium active spaces.

    Hyperparameters are chosen with safe defaults and can be overridden.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only allowed get_* methods are used)
        depth_L (int, optional): number of macro layers of shared E+J Jastrow layers. Defaults to 2.
        micro_depth (int, optional): include a shared micro E-layer before Gaussian block. 0 disables. Defaults to 1.
        use_commutator_boost (bool, optional): enable commutator-boost echo. Defaults to True.
        epsilon (float, optional): echo step size epsilon. Defaults to 3e-3.
        use_boost_fallback (bool, optional): use single-Pauli fallback for boost with one trainable angle. Defaults to False.
        ffft_rank (Optional[int], optional): truncated Gaussian rank R*. If None, use ceil(sqrt(N_s)). 0 disables. Defaults to None.
        ffft_select_fraction (float, optional): fraction of spatial modes for diagonal phases in fFFT frame. Defaults to 1.0.
        recouple_bins (int, optional): number of SU(2)-scalar recouple bins (shared parameters). 0 disables. Defaults to 0.
        star_d (int, optional): star expansion degree from occupied to virtual (shared parameter). 0 disables. Defaults to 0.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth_L: int = 2,
        micro_depth: int = 1,
        use_commutator_boost: bool = True,
        epsilon: float = 3e-3,
        use_boost_fallback: bool = False,
        ffft_rank: Optional[int] = None,
        ffft_select_fraction: float = 1.0,
        recouple_bins: int = 0,
        star_d: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Hamiltonian-derived sizes via allowed methods only
        n_qubits = self.hamiltonian.get_n_qubits()
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        n_e_active = self.hamiltonian.get_active_electrons()
        if not n_so_active or n_so_active <= 0:
            n_so_active = self.hamiltonian.get_spin_orbitals()
        if not n_e_active or n_e_active <= 0:
            n_e_active = self.hamiltonian.get_electrons()

        self.n_qubits = int(n_qubits)
        self.n_spin_orbitals = int(n_so_active)
        self.n_electrons = int(n_e_active)
        # spatial orbitals assumed alpha-beta adjacent JW ordering
        self.n_spatial = max(1, self.n_spin_orbitals // 2)

        # Hyperparameters
        self.depth_L = int(max(0, depth_L))
        self.micro_depth = int(max(0, micro_depth))
        self.use_commutator_boost = bool(use_commutator_boost)
        self.epsilon = float(abs(epsilon))
        self.use_boost_fallback = bool(use_boost_fallback)
        self.recouple_bins = int(max(0, recouple_bins))
        self.star_d = int(max(0, star_d))

        # fFFT rank default: ceil(sqrt(N_s))
        if ffft_rank is None:
            default_rank = int(np.ceil(np.sqrt(self.n_spatial)))
        else:
            default_rank = int(max(0, ffft_rank))
        self.ffft_rank = int(min(default_rank, self.n_spatial))
        self.ffft_select_fraction = float(np.clip(ffft_select_fraction, 0.0, 1.0))
        self.ffft_sel_count = int(max(0, min(self.n_spatial, int(np.ceil(self.ffft_select_fraction * self.n_spatial)))))

        # Parameter count accounting
        n_params = 0
        # start/end Z phases (shared)
        n_params += 1  # alpha_start
        # micro layer shared E angle
        if self.micro_depth > 0:
            n_params += 1  # vartheta (shared)
        # fFFT Gaussian mixing + diagonal phases in fFFT frame
        if self.ffft_rank > 0:
            n_params += self.ffft_rank  # mixing angles
            n_params += 2 * self.ffft_sel_count  # Φ_k and Ψ_k
        # star expansion (shared)
        if self.star_d > 0:
            n_params += 1  # theta_star shared
        # recouple bins (shared zeta per bin)
        if self.recouple_bins > 0:
            n_params += self.recouple_bins
        # macro layers: per-layer shared θ and φ
        n_params += 2 * self.depth_L
        # commutator fallback single Pauli angle
        if self.use_commutator_boost and self.use_boost_fallback and self.n_spatial >= 2:
            n_params += 1
        # end Z phase
        n_params += 1  # alpha_end

        self.n_params = int(n_params)

    # ---- Helpers: indices and primitives ----
    def _alpha(self, s: int) -> int:
        return 2 * s

    def _beta(self, s: int) -> int:
        return 2 * s + 1

    def _apply_E(self, s: int, t: int, theta: float) -> None:
        # E_{st} = 1/2 sum_sigma (XX + YY) on (sσ, tσ) => exp(-i θ/2 (XX+YY)) per spin, same θ for α/β
        for w_s, w_t in ((self._alpha(s), self._alpha(t)), (self._beta(s), self._beta(t))):
            qml.PauliRot(theta=theta, pauli_word="XX", wires=[w_s, w_t])
            qml.PauliRot(theta=theta, pauli_word="YY", wires=[w_s, w_t])

    def _apply_npnq(self, p: int, q: int, phi: float) -> None:
        # e^{-i φ n_p n_q}, with n_p = 1 - 1/2 (Z_{pα}+Z_{pβ})
        pa = self._alpha(p)
        pb = self._beta(p)
        qa = self._alpha(q)
        qb = self._beta(q)
        # single-Z terms: exp(+i φ/2 Z) => RZ(-φ)
        for w in (pa, pb, qa, qb):
            qml.RZ(phi=-phi, wires=w)
        # ZZ terms (four combos), coefficient +1/4 each => PauliRot with theta=φ/2
        half = 0.5 * phi
        for i, j in ((pa, qa), (pa, qb), (pb, qa), (pb, qb)):
            qml.PauliRot(theta=half, pauli_word="ZZ", wires=[i, j])
        # global phase from constant term ignored

    def _ring_pairs(self) -> List[Tuple[int, int]]:
        # nearest-neighbor spatial pairs (open chain)
        return [(s, s + 1) for s in range(self.n_spatial - 1)]

    def _gaussian_mix(self, thetas: List[float]) -> None:
        # Truncated fFFT-style nearest-neighbor Givens layers with even/odd staggering
        # Apply the same structure to α and β chains via E_{st}
        R = len(thetas)
        for r in range(R):
            theta = thetas[r]
            offset = r % 2  # even/odd staggering
            start = offset
            for s in range(start, self.n_spatial - 1, 2):
                self._apply_E(s, s + 1, theta)

    def _apply_commutator_boost(self) -> None:
        # Echo: e^{+i ε A} e^{+i ε B} e^{-i ε A} e^{-i ε B}
        if self.n_spatial < 3:
            return
        p0, p1, p2 = 0, 1, 2
        eps = self.epsilon
        # A couples (p0, p1); B couples (p1, p2)
        self._apply_E(p0, p1, +eps)
        self._apply_E(p1, p2, +eps)
        self._apply_E(p0, p1, -eps)
        self._apply_E(p1, p2, -eps)

    def _apply_commutator_fallback(self, gamma: float) -> None:
        # Single Pauli ZZ on a long-range pair as dominant BCH direction
        if self.n_spatial < 2:
            return
        pa = self._alpha(0)
        qa = self._alpha(min(1, self.n_spatial - 1))
        pb = self._beta(0)
        qb = self._beta(min(1, self.n_spatial - 1))
        qml.PauliRot(theta=gamma, pauli_word="ZZ", wires=[pa, qa])
        qml.PauliRot(theta=gamma, pauli_word="ZZ", wires=[pb, qb])

    def _prepare_hf(self) -> None:
        occ = np.zeros(self.n_qubits, dtype=int)
        fill = int(min(self.n_electrons, self.n_qubits))
        occ[:fill] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OFX-JRS v1.2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; index into it.
        """
        # Reference state
        self._prepare_hf()

        p_i = 0  # parameter cursor

        # Global start phase (shared across all wires)
        alpha_start = params[p_i]
        p_i += 1
        for w in range(self.n_qubits):
            qml.RZ(phi=alpha_start, wires=w)

        # Optional commutator-boost
        if self.use_commutator_boost:
            if self.use_boost_fallback:
                # trainable single-Pauli angle
                gamma = params[p_i]
                p_i += 1
                self._apply_commutator_fallback(gamma)
            else:
                self._apply_commutator_boost()

        # Micro E-layer (shared)
        if self.micro_depth > 0 and self.n_spatial >= 2:
            vartheta = params[p_i]
            p_i += 1
            for (s, t) in self._ring_pairs():
                self._apply_E(s, t, vartheta)

        # Truncated fFFT-style Gaussian block
        if self.ffft_rank > 0 and self.n_spatial >= 2:
            # Mixing angles
            mix_thetas = []
            for _ in range(self.ffft_rank):
                mix_thetas.append(params[p_i])
                p_i += 1

            def gaussian_block(thetas_block: List[float]) -> None:
                self._gaussian_mix(thetas_block)

            gaussian_block(mix_thetas)

            # Diagonal phases in transformed frame: sum_k [Φ_k n_k + Ψ_k n_k^2]
            # Here n_k^2 ≈ n_k for qubit number operator; implement as single-qubit Z phases on (kα,kβ)
            for k in range(self.ffft_sel_count):
                phi_k = params[p_i]
                psi_k = params[p_i + 1]
                p_i += 2
                # Implement exp(-i Φ n_k) exp(-i Ψ n_k^2) ≈ exp(-i (Φ+Ψ) n_k)
                # n_k across both spins => for each spin wire: exp(+i (Φ+Ψ)/2 Z) => RZ(-(Φ+Ψ))
                angle = -(phi_k + psi_k)
                qml.RZ(phi=angle, wires=self._alpha(k))
                qml.RZ(phi=angle, wires=self._beta(k))

            # Uncompute Gaussian
            qml.adjoint(gaussian_block)(mix_thetas)

        # Optional star expansion from occupied to nearest virtuals (shared)
        if self.star_d > 0 and self.n_spatial >= 2:
            theta_star = params[p_i]
            p_i += 1
            # Determine occupied spatial orbitals estimate from electron count
            n_occ_spatial = min(self.n_spatial, self.n_electrons // 2)
            for o in range(n_occ_spatial):
                for dv in range(1, self.star_d + 1):
                    v = o + dv
                    if v < self.n_spatial:
                        self._apply_E(o, v, theta_star)

        # SU(2)-scalar recoupling bins with shared parameters
        if self.recouple_bins > 0 and self.n_spatial >= 3:
            # Build simple binning over non-nearest neighbors
            long_pairs: List[Tuple[int, int]] = []
            for s in range(self.n_spatial - 2):
                long_pairs.append((s, s + 2))
            if long_pairs:
                # split into bins
                bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.recouple_bins)]
                for idx, pr in enumerate(long_pairs):
                    bins[idx % self.recouple_bins].append(pr)
                for b in range(self.recouple_bins):
                    zeta = params[p_i]
                    p_i += 1
                    for (s, t) in bins[b]:
                        self._apply_E(s, t, zeta)

        # Macro layers: shared θ (E) and φ (Jastrow) per layer on nearest neighbors
        for _ in range(self.depth_L):
            if self.n_spatial >= 2:
                theta_l = params[p_i]
                phi_l = params[p_i + 1]
                p_i += 2
                for (s, t) in self._ring_pairs():
                    self._apply_E(s, t, theta_l)
                    self._apply_npnq(s, t, phi_l)

        # Global end phase
        alpha_end = params[p_i]
        p_i += 1
        for w in range(self.n_qubits):
            qml.RZ(phi=alpha_end, wires=w)

        # Ensure we've consumed exactly n_params
        # (No assertion or print to keep circuit side-effect free.)
        return
