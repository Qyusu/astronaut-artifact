from typing import Dict, List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import itertools
import math
import numpy as np


class S2UG1JMDSeedAdaptiveRankKUGLREchoBooster(BaseVQEAnsatz):
    """S2-UG1-J + MD-Seed (S^2-audited) + Adaptive Rank-k UG + LR Echo Booster.

    Topology-aware, spin-adapted UG1 + Jastrow with an MD seed, adaptive rank-k
    Givens chain, and a light-weight echoed booster. Parameters are spin-tied and
    scale automatically with the number of qubits (spin orbitals).

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        nn_only (bool, optional): If True, restrict UG1 base layer to nearest-neighbor
            spatial pairs only. Default False (all-to-all spatial pairs).
        max_distance_ug1 (Optional[int], optional): If set, restrict UG1 base layer to
            spatial pairs with |P-Q| <= max_distance_ug1. If None, no restriction.
            Ignored if nn_only=True. Default None.
        seed_pairs (int, optional): Number of MD-seed frontier excitations to include.
            Default 3.
        include_md_phases (bool, optional): Include per-spatial-orbital MD seed phase
            parameters on the orbitals touched by MD seed excitations. Default True.
        rank_k (int, optional): Number of adaptive rank-k chain modes (layers) of
            nearest-neighbor spin-adapted Givens rotations. Default 1.
        enable_booster (bool, optional): Enable the low-rank echoed booster micro-sequences
            on distance-binned pairs. Default True.
        use_distance_bins (bool, optional): Use distance bins {1}, {2,3}, {>=4} to tie
            Jastrow parameters. Default True.

    Notes:
        - The number of trainable parameters (self.n_params) is computed in __init__
          from the Hamiltonian size and selected hyperparameters.
        - The circuit preserves particle number and is spin-adapted (S^2-audited) by
          tying alpha/beta rotations.
        - The reference state is the closed-shell Hartree-Fock occupation pattern
          constructed from the electron count.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        nn_only: bool = False,
        max_distance_ug1: Optional[int] = None,
        seed_pairs: int = 3,
        include_md_phases: bool = True,
        rank_k: int = 1,
        enable_booster: bool = True,
        use_distance_bins: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes inferred only via allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so_default = self.hamiltonian.get_active_spin_orbitals()
        if n_so_default is None or n_so_default == 0:
            n_so_default = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = int(n_so_default)
        self.m_spatial: int = max(1, self.n_spin_orbitals // 2)

        ne_act = self.hamiltonian.get_active_electrons()
        if ne_act is None or ne_act == 0:
            ne_act = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(ne_act)

        # Hyperparameters
        self.nn_only: bool = bool(nn_only)
        self.max_distance_ug1: Optional[int] = int(max_distance_ug1) if max_distance_ug1 is not None else None
        self.seed_pairs: int = max(0, int(seed_pairs))
        self.include_md_phases: bool = bool(include_md_phases)
        self.rank_k: int = max(0, int(rank_k))
        self.enable_booster: bool = bool(enable_booster)
        self.use_distance_bins: bool = bool(use_distance_bins)

        # Precompute spatial pairing lists
        self.spatial_pairs_all: List[Tuple[int, int]] = [
            (p, q) for p in range(self.m_spatial) for q in range(p + 1, self.m_spatial)
        ]
        self.spatial_pairs_nn: List[Tuple[int, int]] = [
            (p, p + 1) for p in range(self.m_spatial - 1)
        ]

        # UG1 pairs according to restrictions
        if self.nn_only:
            ug1_pairs = list(self.spatial_pairs_nn)
        elif self.max_distance_ug1 is not None:
            D = int(self.max_distance_ug1)
            ug1_pairs = [(p, q) for (p, q) in self.spatial_pairs_all if (q - p) <= D]
        else:
            ug1_pairs = list(self.spatial_pairs_all)
        self.ug1_pairs: List[Tuple[int, int]] = ug1_pairs

        # Distance bins
        # bins: near (1), mid (2,3), far (>=4)
        def dist_bin(p: int, q: int) -> str:
            d = q - p
            if d == 1:
                return "near"
            if 2 <= d <= 3:
                return "mid"
            return "far"

        self.pair_bin: Dict[Tuple[int, int], str] = {(p, q): dist_bin(p, q) for (p, q) in self.spatial_pairs_all}

        # MD seed pairs (frontier excitations): (HOMO - t) -> (LUMO + t)
        n_occ_spatial = max(0, min(self.m_spatial, self.n_electrons // 2))
        homo = max(0, n_occ_spatial - 1)
        lumo = min(self.m_spatial - 1, n_occ_spatial)
        md_pairs: List[Tuple[int, int]] = []
        for t in range(self.seed_pairs):
            r = homo - t
            a = lumo + t
            if 0 <= r < self.m_spatial and 0 <= a < self.m_spatial and r < a:
                md_pairs.append((r, a))
        self.md_pairs: List[Tuple[int, int]] = md_pairs

        # MD phases defined on spatial orbitals touched by MD pairs
        md_phase_orbs: List[int] = sorted(set([i for pq in md_pairs for i in pq])) if self.include_md_phases else []
        self.md_phase_orbitals: List[int] = md_phase_orbs

        # Rank-k chain parameters: for each mode, (m_spatial-1) nearest-neighbor rotations
        self.rank_chain_edges: List[Tuple[int, int]] = list(self.spatial_pairs_nn)

        # Booster is applied only on mid and far bins
        self.booster_bins: List[str] = ["mid", "far"]

        # Parameter bookkeeping
        self.slices: Dict[str, slice] = {}
        idx = 0

        # 1) MD-seed excitation angles (spin-tied per pair)
        self.n_md_exc = len(self.md_pairs)
        self.slices["md_excite"] = slice(idx, idx + self.n_md_exc)
        idx += self.n_md_exc

        # 2) MD-seed phases per spatial orbital (spin-summed, one scalar per spatial orbital)
        self.n_md_phase = len(self.md_phase_orbitals)
        self.slices["md_phase"] = slice(idx, idx + self.n_md_phase)
        idx += self.n_md_phase

        # 3) UG1 base layer angles: one per selected spatial pair, spin-tied
        self.n_ug1 = len(self.ug1_pairs)
        self.slices["ug1"] = slice(idx, idx + self.n_ug1)
        idx += self.n_ug1

        # 4) Jastrow parameters tied by distance bins (near, mid, far)
        if self.use_distance_bins:
            # Only count bins that exist in the system
            bins_present = sorted(set(self.pair_bin[pq] for pq in self.spatial_pairs_all))
            self.jastrow_bins: List[str] = [b for b in ["near", "mid", "far"] if b in bins_present]
        else:
            # Fallback: one parameter per UG1 pair (more expressive but larger)
            self.jastrow_bins = []
        if self.jastrow_bins:
            self.n_jastrow = len(self.jastrow_bins)
            self.slices["jastrow"] = slice(idx, idx + self.n_jastrow)
            idx += self.n_jastrow
        else:
            self.n_jastrow = len(self.ug1_pairs)
            self.slices["jastrow"] = slice(idx, idx + self.n_jastrow)
            idx += self.n_jastrow

        # 5) Rank-k chain: k * (m_spatial-1) parameters
        self.n_rank_params_per_mode = max(0, self.m_spatial - 1)
        self.n_rank_total = self.rank_k * self.n_rank_params_per_mode
        self.slices["rank_chain"] = slice(idx, idx + self.n_rank_total)
        idx += self.n_rank_total

        # 6) Booster parameters: for bins mid/far -> (kappa_d, lambda_d) each + global rho
        if self.enable_booster:
            self.booster_bins_present: List[str] = [
                b for b in self.booster_bins if any(self.pair_bin[pq] == b for pq in self.spatial_pairs_all)
            ]
            self.n_booster_bins = len(self.booster_bins_present)
            # Order: [kappa_mid, kappa_far, lambda_mid, lambda_far] trimmed to present bins + rho
            self.slices["booster_kappa"] = slice(idx, idx + self.n_booster_bins)
            idx += self.n_booster_bins
            self.slices["booster_lambda"] = slice(idx, idx + self.n_booster_bins)
            idx += self.n_booster_bins
            # global rho
            self.slices["booster_rho"] = slice(idx, idx + 1)
            idx += 1
        else:
            self.booster_bins_present = []
            self.n_booster_bins = 0
            self.slices["booster_kappa"] = slice(idx, idx)
            self.slices["booster_lambda"] = slice(idx, idx)
            self.slices["booster_rho"] = slice(idx, idx)

        self.n_params: int = idx

    # ---------------------------- Helper utilities ----------------------------
    def _alpha(self, P: int) -> int:
        return 2 * P

    def _beta(self, P: int) -> int:
        return 2 * P + 1

    def _range_inclusive(self, a: int, b: int) -> List[int]:
        lo, hi = (a, b) if a <= b else (b, a)
        return list(range(lo, hi + 1))

    def _apply_spin_tied_fermionic_excitation(self, angle: float, P: int, Q: int) -> None:
        # Alpha channel
        w_a = self._range_inclusive(self._alpha(P), self._alpha(Q))
        qml.FermionicSingleExcitation(weight=angle, wires=w_a)
        # Beta channel
        w_b = self._range_inclusive(self._beta(P), self._beta(Q))
        qml.FermionicSingleExcitation(weight=angle, wires=w_b)

    def _apply_nbar_phase_spatial(self, phi: float, P: int) -> None:
        # e^{-i phi n̄} on spatial orbital P equals RZ(-phi) on both spins up to a global phase
        qml.RZ(phi=-phi, wires=self._alpha(P))
        qml.RZ(phi=-phi, wires=self._beta(P))

    def _apply_jastrow_pair_spatial(self, lam: float, P: int, Q: int) -> None:
        # Implement exp(-i lam (n̄_P n̄_Q)) exactly (up to global phase)
        # Per-spin single-qubit Z phases
        qml.RZ(phi=-lam, wires=self._alpha(P))
        qml.RZ(phi=-lam, wires=self._beta(P))
        qml.RZ(phi=-lam, wires=self._alpha(Q))
        qml.RZ(phi=-lam, wires=self._beta(Q))
        # Cross ZZ on all spin combinations with coefficient lam/4 -> IsingZZ(phi = lam/2)
        phi = lam / 2.0
        for sP in [self._alpha(P), self._beta(P)]:
            for sQ in [self._alpha(Q), self._beta(Q)]:
                qml.IsingZZ(phi=phi, wires=[sP, sQ])

    # ------------------------------ Main circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-UG1-J + MD-Seed + Rank-k + Echo Booster ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # 0) Reference state: closed-shell HF occupation |11..100..0>
        n1 = max(0, min(self.n_electrons, self.n_qubits))
        bitstring = np.zeros((self.n_qubits,), dtype=int)
        if n1 > 0:
            bitstring[:n1] = 1
        qml.BasisState(state=bitstring, wires=list(range(self.n_qubits)))

        # Guard: return if no params
        if self.n_params == 0:
            return

        # Unpack slices
        s_md_exc = self.slices["md_excite"]
        s_md_ph = self.slices["md_phase"]
        s_ug1 = self.slices["ug1"]
        s_j = self.slices["jastrow"]
        s_rank = self.slices["rank_chain"]
        s_bk = self.slices["booster_kappa"]
        s_bl = self.slices["booster_lambda"]
        s_br = self.slices["booster_rho"]

        # 1) MD seed: frontier excitations
        if self.n_md_exc > 0:
            for (angle, (P, Q)) in zip(params[s_md_exc], self.md_pairs):
                self._apply_spin_tied_fermionic_excitation(angle=angle, P=P, Q=Q)

        # 2) MD phases on touched orbitals
        if self.n_md_phase > 0:
            for (phi, P) in zip(params[s_md_ph], self.md_phase_orbitals):
                self._apply_nbar_phase_spatial(phi=phi, P=P)

        # 3) UG1 base layer: spin-adapted all-to-all (or restricted) orbital rotations
        if self.n_ug1 > 0:
            for (theta, (P, Q)) in zip(params[s_ug1], self.ug1_pairs):
                self._apply_spin_tied_fermionic_excitation(angle=theta, P=P, Q=Q)

        # 4) Jastrow layer (distance-binned or per-pair)
        if self.n_jastrow > 0:
            if self.jastrow_bins:  # binned
                # Map bin -> lambda index
                lam_by_bin: Dict[str, float] = {}
                for i, b in enumerate(self.jastrow_bins):
                    lam_by_bin[b] = params[s_j][i]
                for (P, Q) in self.spatial_pairs_all:
                    b = self.pair_bin[(P, Q)]
                    if b in lam_by_bin:
                        self._apply_jastrow_pair_spatial(lam=lam_by_bin[b], P=P, Q=Q)
            else:
                # per-pair lambdas following ug1_pairs order
                for (lam, (P, Q)) in zip(params[s_j], self.ug1_pairs):
                    self._apply_jastrow_pair_spatial(lam=lam, P=P, Q=Q)

        # 5) Adaptive rank-k UG: k modes of NN chains
        if self.rank_k > 0 and self.n_rank_params_per_mode > 0:
            offset = 0
            for _mode in range(self.rank_k):
                chain_angles = params[s_rank][offset : offset + self.n_rank_params_per_mode]
                for (phi, (P, Q)) in zip(chain_angles, self.rank_chain_edges):
                    self._apply_spin_tied_fermionic_excitation(angle=phi, P=P, Q=Q)
                offset += self.n_rank_params_per_mode

        # 6) Echoed booster on mid/far bins
        if self.enable_booster and self.n_booster_bins > 0:
            # Fetch kappas/lambdas per present bin
            kappa_vals: Dict[str, float] = {}
            lambda_vals: Dict[str, float] = {}
            for i, b in enumerate(self.booster_bins_present):
                kappa_vals[b] = params[s_bk][i]
                lambda_vals[b] = params[s_bl][i]
            rho = params[s_br][0] if s_br.stop > s_br.start else 0.0

            # For each pair in selected bins, apply: Exchange(kappa) -> J(lambda) -> Exchange(-rho*kappa)
            for (P, Q) in self.spatial_pairs_all:
                b = self.pair_bin[(P, Q)]
                if b in self.booster_bins_present:
                    kap = kappa_vals[b]
                    lam = lambda_vals[b]
                    # forward exchange
                    self._apply_spin_tied_fermionic_excitation(angle=kap, P=P, Q=Q)
                    # diagonal booster Jastrow on this pair only
                    self._apply_jastrow_pair_spatial(lam=lam, P=P, Q=Q)
                    # echoed back (scaled by -rho)
                    self._apply_spin_tied_fermionic_excitation(angle=(-rho * kap), P=P, Q=Q)
