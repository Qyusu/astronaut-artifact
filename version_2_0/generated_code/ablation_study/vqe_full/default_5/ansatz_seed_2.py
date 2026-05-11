from typing import Dict, List, Optional, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRFCEAAnsatz(BaseVQEAnsatz):
    """Low-Rank Factorized Coulomb–Exchange Ansatz (LRF-CEA).

    Physics-aware, compressed ansatz driven by a low-rank factorization of two-electron
    interactions. Each retained factor contributes a weighted ZZ Jastrow and a weighted
    particle-conserving XY mixing within spin sectors. Optional global diagonal rephase
    per layer is included.

    The ansatz scales primarily with the effective rank R of the factorization and the
    number of layers L. If explicit two-electron integrals are not provided, synthetic
    low-rank factors are generated from a smooth orbital-distance kernel, keeping the
    design device-agnostic and independent of qubit count beyond R.

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian
        L (int, optional): Number of layers (depth). Defaults to 2.
        tol_factor (float, optional): Factor-selection tolerance for qml.qchem.factorize. Defaults to 1e-5.
        tol_eigval (float, optional): Eigenvalue truncation tolerance for qml.qchem.factorize. Defaults to 1e-5.
        prune_eta (float, optional): Prune threshold for absolute weights |W|; pairs with |W|<eta are dropped. Defaults to 1e-2.
        include_phase (bool, optional): Include per-layer global diagonal rephase with shared parameter. Defaults to True.
        spin_order (str, optional): Spin-wire ordering: {'interleaved','block'}. Defaults to 'interleaved'.
        two_electron (Optional[np.ndarray], optional): 4D two-electron tensor in chemist notation (N,N,N,N).
            If provided, qml.qchem.factorize is used to obtain factors. Defaults to None.
        max_rank (Optional[int], optional): Cap on number of retained factors. If None, keep all (after tolerances) or
            a robust default when synthetic. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        tol_factor: float = 1e-5,
        tol_eigval: float = 1e-5,
        prune_eta: float = 1e-2,
        include_phase: bool = True,
        spin_order: str = "interleaved",
        two_electron: Optional[np.ndarray] = None,
        max_rank: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L = max(1, int(L))
        self.tol_factor = float(tol_factor)
        self.tol_eigval = float(tol_eigval)
        self.prune_eta = max(0.0, float(prune_eta))
        self.include_phase = bool(include_phase)
        self.spin_order = spin_order if spin_order in {"interleaved", "block"} else "interleaved"
        self.two_electron = two_electron
        self.max_rank = max_rank if (max_rank is None or max_rank > 0) else None

        # Electron counts and spin partition (closed shell default)
        ne_active = self._safe_int(self.hamiltonian.get_active_electrons())
        ne_total = self._safe_int(self.hamiltonian.get_electrons())
        ne = ne_active if ne_active > 0 else ne_total
        self.n_alpha = math.ceil(ne / 2)
        self.n_beta = math.floor(ne / 2)

        # Build spin-wire lists based on ordering
        self.alpha_wires, self.beta_wires = self._build_spin_wires(self.n_qubits, self.spin_order)
        self.n_alpha = min(self.n_alpha, len(self.alpha_wires))
        self.n_beta = min(self.n_beta, len(self.beta_wires))

        # HF reference occupancy: lowest-energy assumption -> first n_alpha / n_beta spin-orbitals occupied
        self.occ_alpha_wires = self.alpha_wires[: self.n_alpha]
        self.virt_alpha_wires = self.alpha_wires[self.n_alpha :]
        self.occ_beta_wires = self.beta_wires[: self.n_beta]
        self.virt_beta_wires = self.beta_wires[self.n_beta :]

        # Spatial-orbital dimension per spin sector (effective)
        self.Nmo_alpha = len(self.alpha_wires)
        self.Nmo_beta = len(self.beta_wires)
        self.Nmo_eff = max(self.Nmo_alpha, self.Nmo_beta)
        if self.Nmo_eff == 0:
            self.R = 0
            self.zz_pairs_by_factor = []
            self.xy_edges_alpha_by_factor = []
            self.xy_edges_beta_by_factor = []
            self.f_phase = []
            self.n_params = 0
            return

        # Obtain low-rank factor matrices in spatial basis (size ~ Nmo_eff x Nmo_eff)
        factor_mats = self._make_factor_mats(
            two_electron=self.two_electron,
            Nmo_target=self.Nmo_eff,
            tol_factor=self.tol_factor,
            tol_eigval=self.tol_eigval,
            max_rank=self.max_rank,
        )
        self.R = len(factor_mats)
        if self.R == 0:
            # Robust fallback: single identity-like factor
            self.R = 1
            factor_mats = [np.eye(self.Nmo_eff)]

        # Precompute mappings from wire -> (spin, mo_index)
        self.pos_alpha = {w: i for i, w in enumerate(self.alpha_wires)}
        self.pos_beta = {w: i for i, w in enumerate(self.beta_wires)}

        # Build weighted edge lists per factor with normalization and pruning
        self.zz_pairs_by_factor: List[List[Tuple[int, int, float]]] = []  # (p, q, w_norm)
        self.xy_edges_alpha_by_factor: List[List[Tuple[int, int, float]]] = []  # (i, a, w_norm)
        self.xy_edges_beta_by_factor: List[List[Tuple[int, int, float]]] = []  # (i, a, w_norm)

        for k in range(self.R):
            Fk = np.array(factor_mats[k], dtype=float)
            # Normalize ZZ weights to max |Fk[i,j]| (i<j)
            zz_max = self._matrix_offdiag_max_abs(Fk)
            if zz_max <= 0.0:
                zz_max = 1.0
            # Normalize XY weights to max over occ-virt pairs (both spins)
            xy_max = 0.0
            # Alpha occ-virt
            for i_mo in range(0, min(self.n_alpha, self.Nmo_alpha)):
                for a_mo in range(self.n_alpha, self.Nmo_alpha):
                    xy_max = max(xy_max, abs(Fk[i_mo, a_mo]))
            # Beta occ-virt
            for i_mo in range(0, min(self.n_beta, self.Nmo_beta)):
                for a_mo in range(self.n_beta, self.Nmo_beta):
                    xy_max = max(xy_max, abs(Fk[i_mo, a_mo]))
            if xy_max <= 0.0:
                xy_max = 1.0

            # Build ZZ pair list across all spin-orbital wires
            zz_list_k: List[Tuple[int, int, float]] = []
            for p in range(self.n_qubits):
                for q in range(p + 1, self.n_qubits):
                    mo_p = self._wire_to_mo_index(p)
                    mo_q = self._wire_to_mo_index(q)
                    if mo_p is None or mo_q is None:
                        continue
                    w = float(Fk[mo_p, mo_q]) / zz_max
                    if abs(w) >= self.prune_eta:
                        zz_list_k.append((p, q, w))
            self.zz_pairs_by_factor.append(zz_list_k)

            # Build XY edge lists within each spin sector (occupied -> virtual)
            xy_alpha_k: List[Tuple[int, int, float]] = []
            for i_w in self.occ_alpha_wires:
                i_mo = self.pos_alpha[i_w]
                for a_w in self.virt_alpha_wires:
                    a_mo = self.pos_alpha[a_w]
                    w = float(Fk[i_mo, a_mo]) / xy_max
                    if abs(w) >= self.prune_eta:
                        xy_alpha_k.append((i_w, a_w, w))
            self.xy_edges_alpha_by_factor.append(xy_alpha_k)

            xy_beta_k: List[Tuple[int, int, float]] = []
            for i_w in self.occ_beta_wires:
                i_mo = self.pos_beta[i_w]
                for a_w in self.virt_beta_wires:
                    a_mo = self.pos_beta[a_w]
                    w = float(Fk[i_mo, a_mo]) / xy_max
                    if abs(w) >= self.prune_eta:
                        xy_beta_k.append((i_w, a_w, w))
            self.xy_edges_beta_by_factor.append(xy_beta_k)

        # Phase profile f_p: -1 for occupied, +1 for virtual (normalized)
        self.f_phase: List[float] = [0.0] * self.n_qubits
        occ_set = set(self.occ_alpha_wires + self.occ_beta_wires)
        for w in range(self.n_qubits):
            self.f_phase[w] = -1.0 if w in occ_set else 1.0

        # Parameter count: per layer we have [alpha_k, beta_k] for k in [0..R-1], plus optional delta
        per_layer = 2 * self.R + (1 if self.include_phase else 0)
        self.params_per_layer = per_layer
        self.n_params = self.L * per_layer

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LRF-CEA ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Prepare Hartree–Fock reference state in JW mapping
        for w in self.occ_alpha_wires:
            qml.PauliX(wires=w)
        for w in self.occ_beta_wires:
            qml.PauliX(wires=w)

        # Apply layers
        for layer in range(self.L):
            base = layer * self.params_per_layer
            # For each factor k: apply weighted ZZ block then weighted XY block
            for k in range(self.R):
                alpha_idx = base + 2 * k
                beta_idx = base + 2 * k + 1

                # Weighted ZZ: qml.IsingZZ implements exp(-i * phi / 2 * ZZ)
                # We want exp(i * alpha * W * ZZ) => set phi = -2 * alpha * W
                for (p, q, w_norm) in self.zz_pairs_by_factor[k]:
                    qml.IsingZZ(phi=-2.0 * params[alpha_idx] * w_norm, wires=[p, q])

                # Weighted XY within spin sectors: qml.IsingXY implements exp(i * phi / 4 * (XX+YY))
                # We want exp(i * beta * W * (XX+YY)) => set phi = 4 * beta * W
                for (i_w, a_w, w_norm) in self.xy_edges_alpha_by_factor[k]:
                    qml.IsingXY(phi=4.0 * params[beta_idx] * w_norm, wires=[i_w, a_w])
                for (i_w, a_w, w_norm) in self.xy_edges_beta_by_factor[k]:
                    qml.IsingXY(phi=4.0 * params[beta_idx] * w_norm, wires=[i_w, a_w])

            # Global diagonal rephase per layer: exp(i * delta * sum_p f_p Z_p) => RZ with phi = -2 * delta * f_p
            if self.include_phase:
                delta_idx = base + 2 * self.R
                for w in range(self.n_qubits):
                    qml.RZ(phi=-2.0 * params[delta_idx] * self.f_phase[w], wires=w)

    # ---------------------- Helpers ----------------------
    @staticmethod
    def _safe_int(x: Optional[int]) -> int:
        try:
            return int(x) if x is not None else 0
        except Exception:
            return 0

    @staticmethod
    def _build_spin_wires(n_qubits: int, spin_order: str) -> Tuple[List[int], List[int]]:
        if spin_order == "block":
            half = n_qubits // 2
            alpha = list(range(0, half))
            beta = list(range(half, n_qubits))
        else:  # interleaved: even -> alpha, odd -> beta
            alpha = [w for w in range(n_qubits) if w % 2 == 0]
            beta = [w for w in range(n_qubits) if w % 2 == 1]
        return alpha, beta

    def _wire_to_mo_index(self, w: int) -> Optional[int]:
        # Map spin-orbital wire to spatial-orbital index position within its spin sector
        if w in self.pos_alpha:
            return self.pos_alpha[w]
        if w in self.pos_beta:
            return self.pos_beta[w]
        return None

    @staticmethod
    def _matrix_offdiag_max_abs(M: np.ndarray) -> float:
        n = M.shape[0]
        if n <= 1:
            return 0.0
        maxv = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(M[i, j])
                if v > maxv:
                    maxv = v
        return maxv

    def _make_factor_mats(
        self,
        two_electron: Optional[np.ndarray],
        Nmo_target: int,
        tol_factor: float,
        tol_eigval: float,
        max_rank: Optional[int],
    ) -> List[np.ndarray]:
        # Use provided two-electron tensor if available; otherwise synthesize factors
        factors: List[np.ndarray] = []
        if two_electron is not None:
            try:
                # Factorize full tensor to symmetric factors in spatial basis
                facs, _eigvals, _eigvecs = qml.qchem.factorize(
                    two_electron, tol_factor=tol_factor, tol_eigval=tol_eigval
                )
                # Harmonize dimensions to Nmo_target via slice or pad
                for F in facs:
                    F = np.array(F, dtype=float)
                    n = F.shape[0]
                    if n >= Nmo_target:
                        Fh = F[:Nmo_target, :Nmo_target]
                    else:
                        Fh = np.zeros((Nmo_target, Nmo_target), dtype=float)
                        Fh[:n, :n] = F
                    factors.append(Fh)
            except Exception:
                factors = []
        if len(factors) == 0:
            # Synthetic smooth kernel and rank-approximation
            N = max(1, int(Nmo_target))
            lam1 = 2.0
            lam2 = 6.0
            K = np.zeros((N, N), dtype=float)
            for i in range(N):
                for j in range(N):
                    d = abs(i - j)
                    K[i, j] = math.exp(-d / lam1) + 0.2 * (1.0 if i == j else 0.0) + 0.1 * math.exp(-d / lam2)
            # Symmetrize just in case
            K = 0.5 * (K + K.T)
            # Eigen-decompose (symmetric) and form rank-1 factors s_k u_k u_k^T
            evals, evecs = np.linalg.eigh(K)
            # Sort by descending eigenvalue magnitude
            idx = np.argsort(np.abs(evals))[::-1]
            evals = evals[idx]
            evecs = evecs[:, idx]
            # Default rank choice adaptive to N
            r_default = min(max(4, int(0.5 * N)), 12)
            R = r_default if max_rank is None else min(r_default, int(max_rank))
            R = max(1, R)
            for k in range(R):
                s = float(evals[k])
                u = evecs[:, k : k + 1]
                Fk = s * (u @ u.T)
                factors.append(Fk)
        if max_rank is not None and len(factors) > max_rank:
            factors = factors[: int(max_rank)]
        return factors
