from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings
import re

# Suppress known NumPy 2.0 deprecation warnings from upstream libraries
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__.*",
)


class OV2LWhitenedDBHeisMuRes(BaseVQEAnsatz):
    """OV-2L-WhitenedDB+Heis-µRes (stabilized + robust ref/compile)

    Circuit structure (qubit-count independent):
      HF or mild correlated reference → OV-first symmetric SU(2) pair blocks →
      Dyadic delocalizer (pair-hopping) → Distance-binned SU(2) with 2×2 whitening per distance →
      Tiny residual microblocks near the frontier → Paired Heisenberg projectors.

    Parameter order in the flat vector 'params':
      [ (alpha_ov, beta_ov) for (p,q) in O_ov ]
      + [ kappa_d for d in D_deloc ]
      + [ (tildeA_d, tildeB_d) for d in D_layer2 ]  (mapped to (alpha_d, beta_d) via whitening W_d)
      + [ (alpha_hat, beta_hat) for (p,q) in R_residual ]
      + [ tau_d for d in D_heis ]

    Defaults are conservative and portable. Whitening matrices W_d are set to a
    stable, deterministic choice (mild mixing + regularization) when Gram data
    is unavailable, and can be overridden by users if desired.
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
        correlated_reference: bool = True,
        mu_ref_angle: float = 0.06,
        mu_ref_beta: float = 0.04,
        whiten_eps_abs: float = 1e-3,
        whiten_eps_rel: float = 0.1,
        whiten_mix_angle: float = 0.39269908169872414,  # pi/8
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        # Clamp spatial orbitals to available qubits to avoid out-of-range wires
        self.M_spatial: int = max(1, min(n_spin_orb // 2, self.n_qubits // 2))
        self.n_elec: int = int(self.hamiltonian.get_electrons())
        self.N_occ: int = max(0, min(self.M_spatial, self.n_elec // 2))

        # Hyperparameters and defaults
        self.max_pairs_ov_per_virtual: int = max(1, int(max_pairs_ov_per_virtual))
        self.deloc_distances: Tuple[int, ...] = deloc_distances if deloc_distances is not None else (1, 2)
        self.layer2_distances: Tuple[int, ...] = layer2_distances if layer2_distances is not None else (1, 2, 3)
        self.heis_distances: Tuple[int, ...] = heis_distances if heis_distances is not None else (1, 2)
        self.residual_pairs_per_distance: int = max(0, int(residual_pairs_per_distance))
        self.correlated_reference: bool = bool(correlated_reference)
        self.mu_ref_angle: float = float(mu_ref_angle)
        self.mu_ref_beta: float = float(mu_ref_beta)
        self.whiten_eps_abs: float = float(whiten_eps_abs)
        self.whiten_eps_rel: float = float(whiten_eps_rel)
        self.whiten_mix_angle: float = float(whiten_mix_angle)

        # Build index sets
        self.D_deloc: List[int] = [d for d in self.deloc_distances if 0 < d < self.M_spatial]
        self.D_layer2: List[int] = [d for d in self.layer2_distances if 0 < d < self.M_spatial]
        self.D_heis: List[int] = [d for d in self.heis_distances if 0 < d < self.M_spatial]

        self.O_ov: List[Tuple[int, int]] = self._build_ov_pairs()
        self.O2_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: [(p + d, p) for p in range(self.M_spatial - d)] for d in self.D_layer2
        }
        self.R_residual: List[Tuple[int, int]] = self._build_residual_pairs()

        # Whitening matrices per distance for Layer-2 (default: mild mixing + reg scaling)
        self.W_by_d: Dict[int, qml.numpy.ndarray] = self._build_default_whiteners(self.D_layer2)

        # Parameter layout
        self.slices: Dict[str, Tuple[int, int]] = {}
        idx = 0
        # OV: 2 params per ov pair
        ov_end = idx + 2 * len(self.O_ov)
        self.slices["ov"] = (idx, ov_end)
        idx = ov_end
        # Delocalizer: 1 per distance
        deloc_end = idx + len(self.D_deloc)
        self.slices["deloc"] = (idx, deloc_end)
        idx = deloc_end
        # Layer2: 2 per distance (tilde parameters)
        l2_end = idx + 2 * len(self.D_layer2)
        self.slices["layer2"] = (idx, l2_end)
        idx = l2_end
        # Residual: 2 per residual pair
        res_end = idx + 2 * len(self.R_residual)
        self.slices["residual"] = (idx, res_end)
        idx = res_end
        # Heisenberg: 1 per distance
        heis_end = idx + len(self.D_heis)
        self.slices["heis"] = (idx, heis_end)
        idx = heis_end

        self.n_params: int = idx

    # ------------------------ helpers ------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _build_ov_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.N_occ <= 0 or self.N_occ >= self.M_spatial:
            return pairs
        occ = list(range(self.N_occ))
        virt = list(range(self.N_occ, self.M_spatial))
        for p in virt:
            ranked_q = sorted(occ, key=lambda q: (abs(p - q), q))[: self.max_pairs_ov_per_virtual]
            for q in ranked_q:
                if p != q:
                    pairs.append((p, q))
        # Deduplicate
        seen = set()
        unique: List[Tuple[int, int]] = []
        for pq in pairs:
            if pq not in seen:
                unique.append(pq)
                seen.add(pq)
        return unique

    def _build_residual_pairs(self) -> List[Tuple[int, int]]:
        res: List[Tuple[int, int]] = []
        if self.M_spatial <= 1:
            return res
        ho = max(0, self.N_occ - 1)
        lu = min(self.M_spatial - 1, self.N_occ)
        # candidate pool near frontier for each requested distance
        pool: List[Tuple[int, int]] = []
        for d in self.layer2_distances or ():
            if not (0 < d < self.M_spatial):
                continue
            if ho - d >= 0:
                pool.append((ho, ho - d))
            if lu + d < self.M_spatial:
                pool.append((lu + d, lu))
            if lu + d < self.M_spatial:
                pool.append((lu + d, ho))
            if ho - d >= 0:
                pool.append((lu, ho - d))
            # exact frontier
            pool.append((lu, ho))
        # group by distance and take a tiny set deterministically
        by_d: Dict[int, List[Tuple[int, int]]] = {}
        for p, q in pool:
            if p == q:
                continue
            dd = abs(p - q)
            if dd <= 0 or dd >= self.M_spatial:
                continue
            by_d.setdefault(dd, [])
            if (p, q) not in by_d[dd]:
                by_d[dd].append((p, q))
        for dd in sorted(by_d.keys()):
            for pq in by_d[dd][: self.residual_pairs_per_distance]:
                if pq not in res:
                    res.append(pq)
        # Avoid duplicating canonical layer-2 pairs
        canonical = set()
        for d in self.layer2_distances or ():
            if 0 < d < self.M_spatial:
                canonical.update((p + d, p) for p in range(self.M_spatial - d))
        res = [pq for pq in res if pq not in canonical]
        return res

    def _build_default_whiteners(self, distances: List[int]) -> Dict[int, qml.numpy.ndarray]:
        W: Dict[int, qml.numpy.ndarray] = {}
        theta = self.whiten_mix_angle
        c = qml.numpy.cos(theta)
        s = qml.numpy.sin(theta)
        U = qml.numpy.array([[c, -s], [s, c]], dtype=float)
        for d in distances:
            # synthetic eigenvalues (lambda1>=lambda2>0), mildly distance dependent
            lam1 = 1.0
            lam2 = max(0.2, 0.6 - 0.1 * d)
            reg = max(self.whiten_eps_abs, self.whiten_eps_rel * lam1)
            Dinv = qml.numpy.array([
                1.0 / qml.numpy.sqrt(lam1 + reg),
                1.0 / qml.numpy.sqrt(lam2 + reg),
            ])
            Dinv = qml.numpy.diag(Dinv)
            Wd = U @ Dinv @ U.T
            W[d] = Wd
        return W

    # ------------------------ circuit ------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Reference state (HF by electron count)
        bits = qml.numpy.zeros(self.n_qubits, dtype=int)
        for s in range(self.N_occ):
            a = self._alpha(s)
            b = self._beta(s)
            if a < self.n_qubits:
                bits[a] = 1
            if b < self.n_qubits:
                bits[b] = 1
        qml.BasisState(state=bits, wires=list(range(self.n_qubits)))

        # Optional: tiny pre-correlation near frontier (deterministic, device-friendly)
        if self.correlated_reference and self.M_spatial >= 2 and self.N_occ > 0:
            ho = max(0, self.N_occ - 1)
            lu = min(self.M_spatial - 1, self.N_occ)
            def micro_block(p: int, q: int):
                qa, qb, pa, pb = self._alpha(q), self._beta(q), self._alpha(p), self._beta(p)
                qml.DoubleExcitation(phi=self.mu_ref_angle, wires=[qa, qb, pa, pb])
                rz_p = -0.5 * self.mu_ref_beta
                rz_q = +0.5 * self.mu_ref_beta
                qml.RZ(phi=rz_p, wires=pa)
                qml.RZ(phi=rz_p, wires=pb)
                qml.RZ(phi=rz_q, wires=qa)
                qml.RZ(phi=rz_q, wires=qb)
            micro_block(lu, ho)
            if lu + 1 < self.M_spatial:
                micro_block(lu + 1, ho)
            if ho - 1 >= 0:
                micro_block(lu, ho - 1)

        # Symmetric SU(2) pair block for spatial orbitals (p, q)
        def pair_block(alpha_val, beta_val, p: int, q: int):
            qa, qb, pa, pb = self._alpha(q), self._beta(q), self._alpha(p), self._beta(p)
            qml.DoubleExcitation(phi=0.5 * alpha_val, wires=[qa, qb, pa, pb])
            rz_p = -0.5 * beta_val
            rz_q = +0.5 * beta_val
            qml.RZ(phi=rz_p, wires=pa)
            qml.RZ(phi=rz_p, wires=pb)
            qml.RZ(phi=rz_q, wires=qa)
            qml.RZ(phi=rz_q, wires=qb)
            qml.DoubleExcitation(phi=0.5 * alpha_val, wires=[qa, qb, pa, pb])

        # Parameter slice pointers
        ov_start, ov_end = self.slices["ov"]
        deloc_start, deloc_end = self.slices["deloc"]
        l2_start, l2_end = self.slices["layer2"]
        res_start, res_end = self.slices["residual"]
        heis_start, heis_end = self.slices["heis"]

        # Layer 1: OV-first symmetric SU(2)
        t = ov_start
        for (p, q) in self.O_ov:
            if t + 1 >= ov_end:
                break
            alpha_ov = params[t]
            beta_ov = params[t + 1]
            t += 2
            pair_block(alpha_ov, beta_ov, p, q)

        # Delocalizer: pair-hopping exp(-i kappa_d P_{p,p+d}) ~ DoubleExcitation(phi=2 kappa_d)
        t = deloc_start
        for d in self.D_deloc:
            if t >= deloc_end:
                break
            kappa_d = params[t]
            t += 1
            phi = 2.0 * kappa_d
            for p in range(self.M_spatial - d):
                q = p + d
                qa, qb, pa, pb = self._alpha(q), self._beta(q), self._alpha(p), self._beta(p)
                qml.DoubleExcitation(phi=phi, wires=[qa, qb, pa, pb])

        # Layer 2: distance-binned SU(2) with whitening per distance
        t = l2_start
        for d in self.D_layer2:
            if t + 1 >= l2_end:
                break
            tilA = params[t]
            tilB = params[t + 1]
            t += 2
            Wd = self.W_by_d.get(d, qml.numpy.eye(2))
            vec = qml.numpy.array([tilA, tilB])
            ab = Wd @ vec
            alpha_d = ab[0]
            beta_d = ab[1]
            for (p, q) in self.O2_by_d.get(d, []):
                pair_block(alpha_d, beta_d, p, q)

        # µ-Residual microblocks
        t = res_start
        for (p, q) in self.R_residual:
            if t + 1 >= res_end:
                break
            alpha_hat = params[t]
            beta_hat = params[t + 1]
            t += 2
            pair_block(alpha_hat, beta_hat, p, q)

        # Heisenberg (XX+YY+ZZ) on union of O2_d and R for each d in D_heis
        t = heis_start
        for d in self.D_heis:
            if t >= heis_end:
                break
            tau_d = params[t]
            t += 1
            # build union set for this distance
            pairs_d = set((p, q) for (p, q) in self.O2_by_d.get(d, []))
            for (p, q) in self.R_residual:
                if abs(p - q) == d:
                    pairs_d.add((p, q))
            for (p, q) in pairs_d:
                pa, qa = self._alpha(p), self._alpha(q)
                pb, qb = self._beta(p), self._beta(q)
                qml.IsingXX(phi=tau_d, wires=[pa, qa])
                qml.IsingYY(phi=tau_d, wires=[pa, qa])
                qml.IsingZZ(phi=tau_d, wires=[pa, qa])
                qml.IsingXX(phi=tau_d, wires=[pb, qb])
                qml.IsingYY(phi=tau_d, wires=[pb, qb])
                qml.IsingZZ(phi=tau_d, wires=[pb, qb])
