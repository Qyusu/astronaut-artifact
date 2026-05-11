from typing import List, Tuple, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HEXMBJ_IMMXY_R2(BaseVQEAnsatz):
    """HEX-Seeded Multi-Basis Jastrow with Immutable Multi-Scale XY and Range-2 Exchange (HEX-MBJ-IMMXY-R2).

    This ansatz implements the idea with:
      - HF reference preparation
      - Seeded HEX and PEX
      - G2 micro-sandwich Jastrow (fixed mixing + trainable diagonal)
      - Low-rank k-binned diagonal Jastrow via an FFFT-like proxy (fixed mixers + per-bin trainable phases)
      - L layered block with: range-2 HEX exchange, immutable multi-scale XY, on-site pair-Z, nearest-neighbor Jastrow, PEX, and per-qubit SU(2) single-axes (RY/RZ)

    Hyperparameters are independent of the number of qubits, and the circuit scales automatically to the
    problem size derived from the hamiltonian.

    Args:
        device: backend device (unused here but passed to BaseVQEAnsatz)
        hamiltonian: MolecularHamiltonian (use get_* methods only)
        layers (int, optional): number of macro layers L. Default 2.
        rank (int, optional): low-rank for k-binned Jastrow (R). Default 3.
        use_range2 (bool, optional): enable range-2 exchange in layers. Default True.
        use_kbin (bool, optional): enable k-binned Jastrow (layer-1 only). Default True.
        use_pex (bool, optional): enable PEX terms in layers. Default True.
        chi_seed (float, optional): HEX seeding amplitude. Default 0.08.
        kappa_seed (float, optional): PEX seeding amplitude. Default 0.03.
        imm_scales (Optional[List[float]], optional): immutable XY scales (radians) per distance tier.
            If None, defaults to [pi/4, pi/8, pi/16].
        imm_distances (Optional[List[int]], optional): spatial distances for IMMXY tiers.
            If None, defaults to [1, 2, 4].
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank: int = 3,
        use_range2: bool = True,
        use_kbin: bool = True,
        use_pex: bool = True,
        chi_seed: float = 0.08,
        kappa_seed: float = 0.03,
        imm_scales: Optional[List[float]] = None,
        imm_distances: Optional[List[int]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # assume spin-orbital mapping: 2M qubits
        self.M: int = max(1, self.n_qubits // 2)

        # Hyperparameters with sensible defaults
        self.layers: int = max(1, int(layers))
        self.rank: int = max(1, int(rank))
        self.use_range2: bool = bool(use_range2)
        self.use_kbin: bool = bool(use_kbin)
        self.use_pex: bool = bool(use_pex)
        self.chi_seed: float = float(chi_seed)
        self.kappa_seed: float = float(kappa_seed)
        self.imm_scales: List[float] = (
            [math.pi / 4, math.pi / 8, math.pi / 16] if imm_scales is None else list(imm_scales)
        )
        self.imm_distances: List[int] = (
            [1, 2, 4] if imm_distances is None else [int(d) for d in imm_distances]
        )

        # Precompute wire helpers
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Spatial edge sets
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.M - 1))]
        self.r2_pairs: List[Tuple[int, int]] = (
            [(p, p + 2) for p in range(max(0, self.M - 2))] if self.use_range2 else []
        )

        # IMMXY tiers (distances clipped to lattice)
        self.imm_tiers: List[Tuple[int, float]] = []
        for d, phi in zip(self.imm_distances, self.imm_scales):
            if d >= 1 and d < self.M and abs(phi) > 0.0:
                self.imm_tiers.append((int(d), float(phi)))

        # G2 micro-sandwich pairs (use NN spatial pairs)
        self.g2_pairs: List[Tuple[int, int]] = list(self.nn_pairs)

        # FFFT-like proxy: distances doubling up to < M
        self.ffft_distances: List[int] = []
        dd = 1
        while dd < self.M:
            self.ffft_distances.append(dd)
            dd *= 2

        # k-binned partition of spatial orbitals into rank bins (consecutive chunking)
        self.rank_eff: int = max(1, min(self.rank, self.M))
        bins: List[List[int]] = []
        if self.rank_eff > 0:
            # compute chunk sizes as even as possible
            base = self.M // self.rank_eff
            rem = self.M % self.rank_eff
            start = 0
            for b in range(self.rank_eff):
                size = base + (1 if b < rem else 0)
                bins.append(list(range(start, start + size)))
                start += size
        self.kbin_bins: List[List[int]] = bins
        # Only bins with >=2 nodes contribute ZZ chain terms -> trainable bin parameter used
        self.kbin_bins_eff: List[List[int]] = [b for b in self.kbin_bins if len(b) >= 2]
        self.n_bins_eff: int = len(self.kbin_bins_eff)

        # Count trainable parameters
        # Layer-0 (pre-layer) params: G2 Jastrow (|nn_pairs|) + k-binned alphas (|bins_eff|)
        n_eta_prime = len(self.g2_pairs)
        n_alpha_bins = self.n_bins_eff if self.use_kbin else 0

        # Per-layer params
        n_gamma2 = 1 if self.use_range2 else 0
        n_zeta_on_site = self.M
        n_eta_nn = len(self.nn_pairs)
        n_kappa = len(self.nn_pairs) if self.use_pex else 0
        n_single_axes = 2 * self.n_qubits  # RZ + RY per qubit
        n_per_layer = n_gamma2 + n_zeta_on_site + n_eta_nn + n_kappa + n_single_axes

        self.n_params: int = n_eta_prime + n_alpha_bins + self.layers * n_per_layer

    # --- Internal building blocks ---
    def _hf_reference(self) -> None:
        # Fill lowest spin orbitals with electrons
        n_elec = int(self.hamiltonian.get_electrons())
        for w in range(min(n_elec, self.n_qubits)):
            qml.X(wires=w)

    def _hex_exchange(self, phi: float, w1: int, w2: int) -> None:
        # Isotropic exchange via XX+YY+ZZ components
        qml.IsingXX(phi=phi, wires=[w1, w2])
        qml.IsingYY(phi=phi, wires=[w1, w2])
        qml.IsingZZ(phi=phi, wires=[w1, w2])

    def _apply_hex_on_spatial_edge(self, phi: float, p: int, q: int) -> None:
        qml.IsingXX(phi=0.0, wires=[0, 0]) if False else None  # no-op to keep structure explicit
        self._hex_exchange(phi=phi, w1=self._alpha(p), w2=self._alpha(q))
        self._hex_exchange(phi=phi, w1=self._beta(p), w2=self._beta(q))

    def _immxy(self) -> None:
        # Immutable multi-scale XY on both spin channels
        for d, phi in self.imm_tiers:
            for p in range(0, self.M - d):
                pa, qa = self._alpha(p), self._alpha(p + d)
                pb, qb = self._beta(p), self._beta(p + d)
                qml.IsingXY(phi=phi, wires=[pa, qa])
                qml.IsingXY(phi=phi, wires=[pb, qb])

    def _g2_mix(self) -> None:
        # Fixed G2 mixing using SingleExcitation rotations on both channels
        angle = math.pi / 2
        for p, q in self.g2_pairs:
            qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
            qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _ffft_proxy(self) -> None:
        # Fixed fermionic FFT-like proxy (pairwise mixers by doubling distances)
        angle = math.pi / 4
        for d in self.ffft_distances:
            for p in range(0, self.M - d):
                qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(p + d)])
                qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(p + d)])

    # --- Circuit definition ---
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEX-MBJ-IMMXY-R2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable parameters of shape (n_params,).
        """
        # Reference state
        self._hf_reference()

        idx = 0

        # Seeded HEX across nearest neighbors (small amplitude)
        if len(self.nn_pairs) > 0 and abs(self.chi_seed) > 0.0:
            for p, q in self.nn_pairs:
                self._apply_hex_on_spatial_edge(phi=self.chi_seed, p=p, q=q)

        # Seeded on-site PEX (alpha-beta within each spatial orbital)
        if abs(self.kappa_seed) > 0.0:
            for p in range(self.M):
                qml.IsingXY(phi=self.kappa_seed, wires=[self._alpha(p), self._beta(p)])

        # G2 micro-sandwich: G2^
        self._g2_mix()
        # Jastrow diagonal in mixed basis (params per NN spatial pair, shared across spins)
        for k, (p, q) in enumerate(self.g2_pairs):
            phi = params[idx + k]
            qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])
        idx += len(self.g2_pairs)
        # Uncompute G2
        qml.adjoint(self._g2_mix)()

        # Layer-1 only: FFFT-proxy + k-binned diagonal Jastrow (per effective bin)
        if self.use_kbin and self.n_bins_eff > 0:
            self._ffft_proxy()
            for b_idx, bin_nodes in enumerate(self.kbin_bins_eff):
                phi = params[idx + b_idx]
                # apply ZZ chain inside bin with shared phi on both spin channels
                for j in range(len(bin_nodes) - 1):
                    p, q = bin_nodes[j], bin_nodes[j + 1]
                    qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])
            idx += self.n_bins_eff
            qml.adjoint(self._ffft_proxy)()

        # L macro-layers
        for l in range(self.layers):
            # Range-2 HEX exchange (per layer scalar)
            if self.use_range2 and len(self.r2_pairs) > 0:
                gamma2 = params[idx]
                idx += 1
                for p, q in self.r2_pairs:
                    self._apply_hex_on_spatial_edge(phi=gamma2, p=p, q=q)

            # Immutable multi-scale XY
            if len(self.imm_tiers) > 0:
                self._immxy()

            # On-site pair-Z (alpha-beta) per orbital
            for p in range(self.M):
                zphi = params[idx + p]
                qml.IsingZZ(phi=zphi, wires=[self._alpha(p), self._beta(p)])
            idx += self.M

            # Nearest-neighbor Jastrow (same-spin ZZ)
            for k, (p, q) in enumerate(self.nn_pairs):
                phi = params[idx + k]
                qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])
            idx += len(self.nn_pairs)

            # PEX across nearest neighbors (same-spin SingleExcitation)
            if self.use_pex and len(self.nn_pairs) > 0:
                for k, (p, q) in enumerate(self.nn_pairs):
                    kphi = params[idx + k]
                    qml.SingleExcitation(phi=kphi, wires=[self._alpha(p), self._alpha(q)])
                    qml.SingleExcitation(phi=kphi, wires=[self._beta(p), self._beta(q)])
                idx += len(self.nn_pairs)

            # Per-qubit single-axes SU(2) (RY/RZ)
            # Order: RZ then RY
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx + w], wires=w)
            idx += self.n_qubits
            for w in range(self.n_qubits):
                qml.RY(phi=params[idx + w], wires=w)
            idx += self.n_qubits

        # End of circuit (no measurements here)