from typing import List, Tuple, Dict, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class GC_EXS_kFFT_IMMXY(BaseVQEAnsatz):
    """GC‑EXS‑kFFT‑IMMXY (Revised v2: Symmetry‑Aware Routing & Bounded Seed Scaling).

    Design summary:
      - HF reference state.
      - Seeded same‑spin PEX on NN pairs and HEX on NN pairs with bounded seed scaling.
      - kFFT (FFFT proxy) sandwiching low‑rank (bin-wise) diagonal Jastrow phases.
      - L macro-layers with: range‑2 HEX; symmetry‑aware paired single‑qubit rotations (RZ/RY per spatial orbital
        applied identically to both spins); on‑site pairZ with XY sandwich; immutable multi‑scale XY on distances in
        imm_distances; per-distance sandwiched Jastrow (ZZ) and PEX (SingleExcitation).

    Hyperparameters have safe defaults and the circuit scales automatically with get_n_qubits().

    Args:
        device: target device (handled by framework)
        hamiltonian: MolecularHamiltonian (use get_* only)
        layers (int): number of macro layers. Default 2.
        rank (int): low-rank for k-binned diagonal (number of bins). Default 3.
        use_kbin (bool): enable k-binned diagonal Jastrow. Default True.
        use_range2 (bool): enable range-2 HEX layer block. Default True.
        imm_distances (Optional[List[int]]): IMMXY distances. Default [1, 2, 4] clipped by M.
        imm_scales (Optional[List[float]]): fixed XY scales per distance (radians). Default [pi/4, pi/8, pi/16].
        switch_hex_threshold (int): distances >= this use HEX for S(⋅) sandwiches, else XY. Default 3.
        # Bounded seed scaling
        chi_base (float): base HEX seed scaling. Default 0.005.
        chi_max (float): max HEX seed amplitude (rad). Default 0.10.
        kappa_base (float): base PEX seed scaling. Default 0.004.
        kappa_max (float): max PEX seed amplitude (rad). Default 0.08.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        rank: int = 3,
        use_kbin: bool = True,
        use_range2: bool = True,
        imm_distances: Optional[List[int]] = None,
        imm_scales: Optional[List[float]] = None,
        switch_hex_threshold: int = 3,
        chi_base: float = 0.005,
        chi_max: float = 0.10,
        kappa_base: float = 0.004,
        kappa_max: float = 0.08,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.M: int = max(1, self.n_qubits // 2)  # spatial orbitals

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.rank: int = max(1, int(rank))
        self.use_kbin: bool = bool(use_kbin)
        self.use_range2: bool = bool(use_range2)
        self.switch_hex_threshold: int = max(1, int(switch_hex_threshold))
        self.imm_distances: List[int] = [1, 2, 4] if imm_distances is None else [int(d) for d in imm_distances]
        self.imm_scales: List[float] = (
            [math.pi / 4, math.pi / 8, math.pi / 16] if imm_scales is None else list(imm_scales)
        )
        # seed scaling bounds
        self.chi_base: float = float(chi_base)
        self.chi_max: float = float(chi_max)
        self.kappa_base: float = float(kappa_base)
        self.kappa_max: float = float(kappa_max)

        # Wire helpers (spin ordering: [p↑, p↓] per spatial orbital p)
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Distance-based spatial edge sets
        self.nn_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.M - 1))]
        self.dist_pairs: Dict[int, List[Tuple[int, int]]] = {}
        for d in self.imm_distances:
            if 1 <= d < self.M:
                self.dist_pairs[d] = [(p, p + d) for p in range(self.M - d)]
        self.dists_eff: List[int] = [d for d in self.imm_distances if d in self.dist_pairs and len(self.dist_pairs[d]) > 0]
        # immutable XY scale per distance (truncate to available list length)
        self.d_to_scale: Dict[int, float] = {}
        for i, d in enumerate(self.dists_eff):
            scale = self.imm_scales[min(i, len(self.imm_scales) - 1)] if len(self.imm_scales) > 0 else 0.0
            if abs(scale) > 0.0:
                self.d_to_scale[d] = float(scale)
        # range-2 edges
        self.r2_pairs: List[Tuple[int, int]] = self.dist_pairs.get(2, []) if self.use_range2 else []

        # FFFT-like proxy (doubling distances)
        self.ffft_distances: List[int] = []
        dd = 1
        while dd < self.M:
            self.ffft_distances.append(dd)
            dd *= 2

        # k-binned partition of spatial orbitals into rank bins
        self.rank_eff: int = max(1, min(self.rank, self.M))
        bins: List[List[int]] = []
        base = self.M // self.rank_eff
        rem = self.M % self.rank_eff
        start = 0
        for b in range(self.rank_eff):
            sz = base + (1 if b < rem else 0)
            bins.append(list(range(start, start + sz)))
            start += sz
        self.kbin_bins: List[List[int]] = bins
        self.kbin_bins_eff: List[List[int]] = [b for b in self.kbin_bins if len(b) >= 2]
        self.n_bins_eff: int = len(self.kbin_bins_eff) if self.use_kbin else 0

        # Bounded seed scaling for NN edge groups (two spin channels)
        group_edges = max(1, 2 * len(self.nn_pairs))
        self.chi_seed_amp: float = min(self.chi_max, self.chi_base * math.sqrt(group_edges))
        self.kappa_seed_amp: float = min(self.kappa_max, self.kappa_base * math.sqrt(group_edges))

        # Parameter counting
        n_alpha_bins = self.n_bins_eff
        n_gamma2 = 1 if (self.use_range2 and len(self.r2_pairs) > 0) else 0
        n_pairZ_beta = 1
        n_pairZ_zeta = self.M
        n_single_axes = 2 * self.M  # paired per spatial orbital (RZ and RY), applied to both spins
        n_dists = len(self.dists_eff)
        # per distance: theta (sandwich), eta (ZZ), kappa (PEX)
        n_per_d = 3 * n_dists
        n_per_layer = n_gamma2 + n_single_axes + n_pairZ_beta + n_pairZ_zeta + n_per_d

        self.n_params: int = n_alpha_bins + self.layers * n_per_layer

    # --- Internal building blocks (symmetry-aware: always operate on both spin channels identically) ---
    def _hf_reference(self) -> None:
        ne = int(self.hamiltonian.get_electrons())
        for w in range(min(ne, self.n_qubits)):
            qml.X(wires=w)

    def _hex_exchange(self, phi: float, w1: int, w2: int) -> None:
        qml.IsingXX(phi=phi, wires=[w1, w2])
        qml.IsingYY(phi=phi, wires=[w1, w2])
        qml.IsingZZ(phi=phi, wires=[w1, w2])

    def _apply_hex_same_spin(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            self._hex_exchange(phi=phi, w1=self._alpha(p), w2=self._alpha(q))
            self._hex_exchange(phi=phi, w1=self._beta(p), w2=self._beta(q))

    def _apply_xy_same_spin(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.IsingXY(phi=phi, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingXY(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_zz_same_spin(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
            qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _apply_exc_same_spin(self, phi: float, pairs: List[Tuple[int, int]]) -> None:
        for p, q in pairs:
            qml.SingleExcitation(phi=phi, wires=[self._alpha(p), self._alpha(q)])
            qml.SingleExcitation(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _paired_single_axes(self, rz: float, ry: float, p: int) -> None:
        a, b = self._alpha(p), self._beta(p)
        qml.RZ(phi=rz, wires=a)
        qml.RZ(phi=rz, wires=b)
        qml.RY(phi=ry, wires=a)
        qml.RY(phi=ry, wires=b)

    def _ffft_proxy(self) -> None:
        angle = math.pi / 4
        for d in self.ffft_distances:
            for p in range(self.M - d):
                qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(p + d)])
                qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(p + d)])

    # --- Circuit ---
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Prepare HF reference
        self._hf_reference()

        idx = 0

        # Seeded PEX (same-spin, nearest neighbors) with bounded amplitude
        if len(self.nn_pairs) > 0 and self.kappa_seed_amp > 0.0:
            self._apply_exc_same_spin(phi=self.kappa_seed_amp, pairs=self.nn_pairs)

        # Seeded HEX (same-spin, nearest neighbors) with bounded amplitude
        if len(self.nn_pairs) > 0 and self.chi_seed_amp > 0.0:
            self._apply_hex_same_spin(phi=self.chi_seed_amp, pairs=self.nn_pairs)

        # kFFT proxy + bin-wise diagonal Jastrow
        if self.use_kbin and self.n_bins_eff > 0:
            self._ffft_proxy()
            for b in range(self.n_bins_eff):
                phi = params[idx + b]
                # chain ZZ across consecutive sites in bin, both spins
                nodes = self.kbin_bins_eff[b]
                for j in range(len(nodes) - 1):
                    p, q = nodes[j], nodes[j + 1]
                    qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
                    qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])
            idx += self.n_bins_eff
            qml.adjoint(self._ffft_proxy)()

        # Macro layers
        for _ in range(self.layers):
            # Range-2 HEX (shared scalar per layer if available)
            if self.use_range2 and len(self.r2_pairs) > 0:
                gamma2 = params[idx]
                idx += 1
                self._apply_hex_same_spin(phi=gamma2, pairs=self.r2_pairs)

            # Symmetry-aware single-qubit axes, paired on spins, per spatial orbital
            for p in range(self.M):
                rz = params[idx + p]
                ry = params[idx + self.M + p]
                self._paired_single_axes(rz=rz, ry=ry, p=p)
            idx += 2 * self.M

            # On-site pairZ with shared XY pre/post angle beta_pairZ
            beta_pair = params[idx]
            idx += 1
            for p in range(self.M):
                # pre XY sandwich
                qml.IsingXY(phi=+0.5 * beta_pair, wires=[self._alpha(p), self._beta(p)])
                zeta = params[idx + p]
                qml.IsingZZ(phi=zeta, wires=[self._alpha(p), self._beta(p)])
                qml.IsingXY(phi=-0.5 * beta_pair, wires=[self._alpha(p), self._beta(p)])
            idx += self.M

            # For each IMM distance: immutable XY, sandwiched Jastrow, and PEX
            for d in self.dists_eff:
                pairs = self.dist_pairs[d]
                # immutable XY tier (fixed)
                if d in self.d_to_scale and abs(self.d_to_scale[d]) > 0.0:
                    self._apply_xy_same_spin(phi=self.d_to_scale[d], pairs=pairs)
                # sandwich selector S(theta/2)
                theta = params[idx]
                idx += 1
                if d >= self.switch_hex_threshold:
                    self._apply_hex_same_spin(phi=+0.5 * theta, pairs=pairs)
                else:
                    self._apply_xy_same_spin(phi=+0.5 * theta, pairs=pairs)
                # Jastrow ZZ on same-spin edges for this distance
                eta = params[idx]
                idx += 1
                self._apply_zz_same_spin(phi=eta, pairs=pairs)
                # S(-theta/2)
                if d >= self.switch_hex_threshold:
                    self._apply_hex_same_spin(phi=-0.5 * theta, pairs=pairs)
                else:
                    self._apply_xy_same_spin(phi=-0.5 * theta, pairs=pairs)
                # PEX on same-spin edges for this distance
                kappa = params[idx]
                idx += 1
                self._apply_exc_same_spin(phi=kappa, pairs=pairs)

        # End of circuit (no measurements)