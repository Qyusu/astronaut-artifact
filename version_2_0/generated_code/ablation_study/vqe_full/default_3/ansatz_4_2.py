from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class MCSU2WhitenedV3Ansatz(BaseVQEAnsatz):
    """MC‑SU2‑Whitened v3: Shot‑Aware Shrinkage, Whitened‑Variable Optimization, and Hybrid Circulant Fallback.

    Circuit structure:
      - L_main layers of SU(2) pair blocks on a topology-friendly O(N) set of spatial pairs O*.
      - Each pair block: exp(-i alpha Sx) exp(-i beta Sz) exp(-i gamma Sx), with gamma gated as
            gamma = alpha + tanh(tau) * delta.
      - Parameters are defined in whitened coordinates [alpha_tilde, beta_tilde] and mapped to
        physical angles via a blockwise 2x2 whitening matrix W (default: well-conditioned diagonal).
      - Shared circulant booster across dyadic distances with parameter kappa_d per distance.
      - Local per-qubit Z phases per layer.

    Defaults target high accuracy while keeping depth modest.

    Args:
        device: qxmt device wrapper.
        hamiltonian: MolecularHamiltonian (use only allowed get_* API).
        layers_main: number of main layers (>=0). Default 2.
        alpha_g: pairs-per-layer factor, K ≈ alpha_g * M (M = # spatial orbitals). Default 1.25.
        enable_circulant: enable circulant pair-X booster. Default True.
        max_circ_rank: max number of dyadic distances to include. If None, use min(2, floor(log2 M)).
        whiten_alpha_scale: default whitening scale for alpha (Sx). Default 0.35.
        whiten_beta_scale: default whitening scale for beta (Sz). Default 0.15.
        use_gamma_gating: enable differentiable gamma gating gamma=alpha+tanh(tau)*delta. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_main: int = 2,
        alpha_g: float = 1.25,
        enable_circulant: bool = True,
        max_circ_rank: Optional[int] = None,
        whiten_alpha_scale: float = 0.35,
        whiten_beta_scale: float = 0.15,
        use_gamma_gating: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem size via allowed API only
        n_qubits = self.hamiltonian.get_n_qubits()
        try:
            n_so = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            n_so = 0
        if not isinstance(n_so, int) or n_so <= 0:
            try:
                n_so = self.hamiltonian.get_spin_orbitals()
            except Exception:
                n_so = 0
        if not isinstance(n_so, int) or n_so <= 0:
            n_so = n_qubits
        self.n_qubits = int(n_so)

        try:
            ne = self.hamiltonian.get_active_electrons()
        except Exception:
            ne = 0
        if not isinstance(ne, int) or ne <= 0:
            try:
                ne = self.hamiltonian.get_electrons()
            except Exception:
                ne = 0
        self.n_electrons = max(0, min(int(ne), self.n_qubits))

        # Spatial orbitals assuming interleaved spin ordering [alpha,beta] per spatial orbital
        self.M = max(0, self.n_qubits // 2)

        # Hyperparameters
        self.layers_main = max(0, int(layers_main))
        self.alpha_g = float(alpha_g)
        self.enable_circulant = bool(enable_circulant)
        self.max_circ_rank = None if max_circ_rank is None else max(0, int(max_circ_rank))
        self.use_gamma_gating = bool(use_gamma_gating)

        # Topology-aware O(N) pair set: prioritize short spatial distances
        self.pairs: List[Tuple[int, int]] = self._select_pairs()
        self.K = len(self.pairs)

        # Whitening matrices per pair (2x2 each) mapping [alpha_tilde, beta_tilde] -> [alpha, beta]
        # Defaults to diagonal well-conditioned scales tuned for stable/improving accuracy.
        self.whiten_alpha_scale = float(whiten_alpha_scale)
        self.whiten_beta_scale = float(whiten_beta_scale)
        self.W_blocks: List[Tuple[float, float, float, float]] = [
            (self.whiten_alpha_scale, 0.0, 0.0, self.whiten_beta_scale) for _ in range(self.K)
        ]  # (w00, w01, w10, w11)

        # Circulant dyadic distance set
        self.circ_distances: List[int] = []
        if self.enable_circulant and self.M >= 2:
            d = 1
            while d < self.M:
                self.circ_distances.append(d)
                d *= 2
            if self.max_circ_rank is None:
                # hybrid policy default: keep first two dyadic distances for depth efficiency
                self.circ_distances = self.circ_distances[: min(2, len(self.circ_distances))]
            else:
                self.circ_distances = self.circ_distances[: self.max_circ_rank]

        # Parameter bookkeeping
        # Per pair per layer: [alpha_tilde, beta_tilde, delta, tau] (gamma derived)
        params_per_pair = 4 if self.use_gamma_gating else 3  # if disabled, drop [delta, tau] -> keep gamma_tilde? we keep 3: alpha_tilde,beta_tilde,gamma_tilde
        self.params_per_pair = params_per_pair
        self.params_per_layer = self.K * params_per_pair + self.n_qubits  # + per-qubit phases

        main_total = self.layers_main * self.params_per_layer
        circ_total = len(self.circ_distances)

        self.main_param_offset = 0
        self.circ_param_offset = main_total

        self.n_params = main_total + circ_total

    # ------------------------ helpers ------------------------
    def _alpha_wire(self, s: int) -> int:
        return min(2 * s, self.n_qubits - 1)

    def _beta_wire(self, s: int) -> int:
        return min(2 * s + 1, self.n_qubits - 1)

    def _select_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.M < 2:
            return pairs
        K_target = max(1, int(round(self.alpha_g * self.M)))
        for dist in range(1, self.M):
            for p in range(0, self.M - dist):
                q = p + dist
                pairs.append((p, q))
                if len(pairs) >= K_target:
                    return pairs
        return pairs

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare Hartree–Fock reference (fill lowest n_electrons spin-orbitals)
        for w in range(self.n_electrons):
            qml.PauliX(wires=w)

        if self.n_params == 0 or self.K == 0 or self.layers_main == 0:
            # Still include circulant if present
            pass

        offset = self.main_param_offset
        for _layer in range(self.layers_main):
            # Pair blocks
            for j, (p, q) in enumerate(self.pairs):
                pa = self._alpha_wire(p)
                pb = self._beta_wire(p)
                qa = self._alpha_wire(q)
                qb = self._beta_wire(q)

                base = offset + j * self.params_per_pair
                # Whitened variables
                a_tilde = params[base + 0]
                b_tilde = params[base + 1]

                w00, w01, w10, w11 = self.W_blocks[j]
                alpha_phys = w00 * a_tilde + w01 * b_tilde
                beta_phys = w10 * a_tilde + w11 * b_tilde

                if self.use_gamma_gating:
                    delta = params[base + 2]
                    tau = params[base + 3]
                    gamma_phys = alpha_phys + qml.numpy.tanh(tau) * delta
                else:
                    # If gating disabled, consume third parameter as gamma_tilde mapped like alpha (stable default)
                    gamma_phys = w00 * params[base + 2]

                # exp(-i alpha Sx)
                qml.OrbitalRotation(phi=alpha_phys, wires=[pa, pb, qa, qb])
                # exp(-i beta Sz) realized by opposite Z phases on q relative to p for both spins
                qml.RZ(phi=beta_phys, wires=pa)
                qml.RZ(phi=beta_phys, wires=pb)
                qml.RZ(phi=-beta_phys, wires=qa)
                qml.RZ(phi=-beta_phys, wires=qb)
                # exp(-i gamma Sx)
                qml.OrbitalRotation(phi=gamma_phys, wires=[pa, pb, qa, qb])

            # Local per-qubit Z phases
            phase_start = offset + self.K * self.params_per_pair
            for w in range(self.n_qubits):
                qml.RZ(phi=params[phase_start + w], wires=w)

            offset += self.params_per_layer

        # Circulant dyadic booster
        if self.enable_circulant and len(self.circ_distances) > 0:
            circ_off = self.circ_param_offset
            for d_idx, d in enumerate(self.circ_distances):
                kappa = params[circ_off + d_idx]
                for p in range(0, max(0, self.M - d)):
                    q = p + d
                    pa = self._alpha_wire(p)
                    pb = self._beta_wire(p)
                    qa = self._alpha_wire(q)
                    qb = self._beta_wire(q)
                    qml.OrbitalRotation(phi=kappa, wires=[pa, pb, qa, qb])
