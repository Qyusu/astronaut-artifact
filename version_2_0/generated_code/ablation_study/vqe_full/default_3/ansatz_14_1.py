from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class LeanOVSU2DBHeisV3(BaseVQEAnsatz):
    """Lean-OVSU2-DB+Heis v3 — Calibrated Screening, Compile‑Advisor & Shot‑Aware Optimization (circuit core)

    Structure (independent of number of qubits):
    - HF initialization (closed-shell by electron count)
    - Layer 1: OV-first symmetric SU(2) pair blocks (DoubleExcitation, number-imbalance Z rotations, DoubleExcitation)
    - Dyadic delocalizer: distances d in deloc_distances, untied kappa per d (pair-hopping only)
    - Layer 2: distance-binned symmetric SU(2) pair blocks with shared (alpha_d, beta_d) per distance
    - Residual microblocks: small additional symmetric SU(2) pair blocks on frontier-related pairs
    - Spin-paired Heisenberg projector: XX + YY + ZZ on alpha-alpha and beta-beta for distances in heis_distances (shared tau per distance)

    Parameter order in params (flat vector):
        [ (alpha_ov, beta_ov) for each (p,q) in O_ov ]
        + [ kappa_d for each d in deloc_distances_present ]
        + [ (alpha_d, beta_d) for each d in layer2_distances_present ]
        + [ (alpha_hat, beta_hat) for each (p,q) in R_residual ]
        + [ tau_d for each d in heis_distances_present ]

    Hyperparameters are conservative defaults suitable for small/medium molecules.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        max_pairs_ov_per_virtual: int = 2,
        deloc_distances: Optional[Tuple[int, ...]] = None,
        layer2_distances: Optional[Tuple[int, ...]] = None,
        heis_distances: Optional[Tuple[int, ...]] = None,
        residual_pairs_per_distance: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb = self.hamiltonian.get_spin_orbitals()
        # Ensure M_spatial never implies wires beyond the device/Hamiltonian wire count
        self.M_spatial: int = max(1, min(self.n_qubits // 2, n_spin_orb // 2))
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.N_occ: int = max(0, min(self.M_spatial, self.n_elec // 2))

        # Defaults for distance sets
        self.deloc_distances: Tuple[int, ...] = deloc_distances if deloc_distances is not None else (1, 2, 4)
        self.layer2_distances: Tuple[int, ...] = layer2_distances if layer2_distances is not None else (1, 2, 3)
        self.heis_distances: Tuple[int, ...] = heis_distances if heis_distances is not None else (1, 2)

        # Other hyperparameters
        self.max_pairs_ov_per_virtual: int = max(1, int(max_pairs_ov_per_virtual))
        self.residual_pairs_per_distance: int = max(0, int(residual_pairs_per_distance))

        # Build index sets for pairs and distances
        self.O_ov: List[Tuple[int, int]] = self._build_ov_pairs()
        self.D_deloc: List[int] = [d for d in self.deloc_distances if d < self.M_spatial and d > 0]
        self.D_layer2: List[int] = [d for d in self.layer2_distances if d < self.M_spatial and d > 0]
        self.R_residual: List[Tuple[int, int]] = self._build_residual_pairs()
        self.D_heis: List[int] = [d for d in self.heis_distances if d < self.M_spatial and d > 0]

        # Parameter layout bookkeeping
        self.slices: Dict[str, Tuple[int, int]] = {}
        idx = 0
        # OV block: 2 params per pair (alpha, beta)
        idx_ov_end = idx + 2 * len(self.O_ov)
        self.slices["ov"] = (idx, idx_ov_end)
        idx = idx_ov_end
        # Delocalizer: 1 param per distance (kappa_d)
        idx_deloc_end = idx + len(self.D_deloc)
        self.slices["deloc"] = (idx, idx_deloc_end)
        idx = idx_deloc_end
        # Layer 2: 2 params per distance (alpha_d, beta_d)
        idx_l2_end = idx + 2 * len(self.D_layer2)
        self.slices["layer2"] = (idx, idx_l2_end)
        idx = idx_l2_end
        # Residual: 2 params per residual pair (alpha_hat, beta_hat)
        idx_res_end = idx + 2 * len(self.R_residual)
        self.slices["residual"] = (idx, idx_res_end)
        idx = idx_res_end
        # Heisenberg: 1 param per distance (tau_d)
        idx_heis_end = idx + len(self.D_heis)
        self.slices["heis"] = (idx, idx_heis_end)
        idx = idx_heis_end

        self.n_params: int = idx

    # ------------------------ helper builders ------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _build_ov_pairs(self) -> List[Tuple[int, int]]:
        """Select OV-first pairs (virtual p >= N_occ, occupied q < N_occ),
        up to max_pairs_ov_per_virtual per virtual orbital, preferring small |p-q|.
        """
        pairs: List[Tuple[int, int]] = []
        if self.N_occ == 0 or self.N_occ >= self.M_spatial:
            return pairs
        occ = list(range(self.N_occ))
        virt = list(range(self.N_occ, self.M_spatial))
        for p in virt:
            # rank occupied by proximity in index (heuristic for energy gap)
            ranked_q = sorted(occ, key=lambda q: abs(p - q))[: self.max_pairs_ov_per_virtual]
            for q in ranked_q:
                if p != q:
                    pairs.append((p, q))
        # deduplicate while preserving order
        seen = set()
        unique_pairs = []
        for pq in pairs:
            if pq not in seen:
                unique_pairs.append(pq)
                seen.add(pq)
        return unique_pairs

    def _build_residual_pairs(self) -> List[Tuple[int, int]]:
        """Small orthogonal residual microblocks near the HOMO-LUMO frontier and next-nearest bins."""
        res: List[Tuple[int, int]] = []
        if self.M_spatial <= 1:
            return res
        ho = max(0, self.N_occ - 1)
        lu = min(self.M_spatial - 1, self.N_occ)
        # Candidate seeds emphasizing frontier and small distances
        candidates: List[Tuple[int, int]] = []
        for d in self.layer2_distances or ():
            if d <= 0 or d >= self.M_spatial:
                continue
            # HOMO-side within occupied
            if ho - d >= 0:
                candidates.append((ho, ho - d))
            # LUMO-side within virtual
            if lu + d < self.M_spatial:
                candidates.append((lu + d, lu))
            # Cross frontier small-gap
            if lu + d < self.M_spatial and ho >= 0:
                candidates.append((lu + d, ho))
            if lu < self.M_spatial and ho - d >= 0:
                candidates.append((lu, ho - d))
        # Fill up to residual_pairs_per_distance per distinct |p-q|
        by_dist: Dict[int, List[Tuple[int, int]]] = {}
        for (p, q) in candidates:
            if p == q:
                continue
            dd = abs(p - q)
            by_dist.setdefault(dd, [])
            if (p, q) not in by_dist[dd]:
                by_dist[dd].append((p, q))
        for dd in sorted(by_dist.keys()):
            take = by_dist[dd][: self.residual_pairs_per_distance]
            for pq in take:
                if pq not in res:
                    res.append(pq)
        # Remove any duplicates that already exist in OV or Layer-2 canonical pairs to keep orthogonality heuristic
        canonical_l2 = set()
        for d in self.layer2_distances or ():
            if d <= 0 or d >= self.M_spatial:
                continue
            for p in range(self.M_spatial - d):
                canonical_l2.add((p + d, p))
        res = [pq for pq in res if pq not in canonical_l2]
        return res

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Lean-OVSU2-DB+Heis v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of length self.n_params containing the trainable parameters
                in the order described in the class docstring.
        """
        # 1) Prepare Hartree-Fock state (closed-shell by electron count, interleaved alpha/beta wires)
        bits = np.zeros(self.n_qubits, dtype=int)
        for s in range(self.N_occ):
            a = self._alpha(s)
            b = self._beta(s)
            if a < self.n_qubits:
                bits[a] = 1
            if b < self.n_qubits:
                bits[b] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

        # Helper: SU(2) symmetric pair block on spatial orbitals (p, q)
        def pair_block(alpha_val, beta_val, p: int, q: int):
            # DoubleExcitation acts on four wires. We use ordering [qα, qβ, pα, pβ]
            qa, qb, pa, pb = self._alpha(q), self._beta(q), self._alpha(p), self._beta(p)
            # First half rotation (maps to e^{-i (alpha/2)/2 P} = e^{-i alpha/4 P})
            qml.DoubleExcitation(phi=0.5 * alpha_val, wires=[qa, qb, pa, pb])
            # Number-imbalance rotation: exp(-i beta (N_p - N_q)/2)
            # Implemented as RZ on the four spin wires: p: -beta/2, q: +beta/2
            rz_p = -0.5 * beta_val
            rz_q = +0.5 * beta_val
            qml.RZ(phi=rz_p, wires=pa)
            qml.RZ(phi=rz_p, wires=pb)
            qml.RZ(phi=rz_q, wires=qa)
            qml.RZ(phi=rz_q, wires=qb)
            # Second half rotation
            qml.DoubleExcitation(phi=0.5 * alpha_val, wires=[qa, qb, pa, pb])

        # Parameter pointers per section
        ov_start, ov_end = self.slices["ov"]
        deloc_start, deloc_end = self.slices["deloc"]
        l2_start, l2_end = self.slices["layer2"]
        res_start, res_end = self.slices["residual"]
        heis_start, heis_end = self.slices["heis"]

        # 2) OV-first symmetric SU(2) pair blocks
        t = ov_start
        for (p, q) in self.O_ov:
            if t + 1 >= ov_end:
                break
            alpha_ov = params[t]
            beta_ov = params[t + 1]
            t += 2
            pair_block(alpha_ov, beta_ov, p, q)

        # 3) Dyadic delocalizer: distances in D_deloc, untied kappa per distance
        t = deloc_start
        for d in self.D_deloc:
            if t >= deloc_end:
                break
            kappa_d = params[t]
            t += 1
            # exp(-i kappa_d P) ~ DoubleExcitation with phi = 2*kappa_d
            phi = 2.0 * kappa_d
            for p in range(self.M_spatial - d):
                q = p + d
                qa, qb, pa, pb = self._alpha(q), self._beta(q), self._alpha(p), self._beta(p)
                qml.DoubleExcitation(phi=phi, wires=[qa, qb, pa, pb])

        # 4) Distance-binned Layer-2 symmetric SU(2) pair blocks with shared (alpha_d, beta_d)
        t = l2_start
        for d in self.D_layer2:
            if t + 1 >= l2_end:
                break
            alpha_d = params[t]
            beta_d = params[t + 1]
            t += 2
            for p in range(self.M_spatial - d):
                q = p + d
                pair_block(alpha_d, beta_d, p, q)

        # 5) Residual microblocks (small set)
        t = res_start
        for (p, q) in self.R_residual:
            if t + 1 >= res_end:
                break
            alpha_hat = params[t]
            beta_hat = params[t + 1]
            t += 2
            pair_block(alpha_hat, beta_hat, p, q)

        # 6) Spin-paired Heisenberg projector (XX + YY + ZZ) on alpha-alpha and beta-beta per distance
        t = heis_start
        for d in self.D_heis:
            if t >= heis_end:
                break
            tau_d = params[t]
            t += 1
            for p in range(self.M_spatial - d):
                q = p + d
                # alpha-alpha
                qa, pa = self._alpha(q), self._alpha(p)
                qml.IsingXX(phi=tau_d, wires=[pa, qa])
                qml.IsingYY(phi=tau_d, wires=[pa, qa])
                qml.IsingZZ(phi=tau_d, wires=[pa, qa])
                # beta-beta
                qb, pb = self._beta(q), self._beta(p)
                qml.IsingXX(phi=tau_d, wires=[pb, qb])
                qml.IsingYY(phi=tau_d, wires=[pb, qb])
                qml.IsingZZ(phi=tau_d, wires=[pb, qb])
