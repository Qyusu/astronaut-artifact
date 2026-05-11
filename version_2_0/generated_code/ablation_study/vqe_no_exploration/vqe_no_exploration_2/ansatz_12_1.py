from typing import cast, List, Tuple, Optional

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDCoreR2SAGLRJAnsatz(BaseVQEAnsatz):
    """TwinPD-Core-R2-SAG-LRJ (Lean Backbone, Always-On) — Mode-Tracked & Trainability-Validated

    A lean, number- and spin-conserving ansatz backbone with:
      - PD(1) front layer (spin-adapted pair Givens on a sparse graph)
      - Spin-adapted Gaussian local phases and range-1/2 orbital rotations
      - PD(2) residual layer
      - Low-rank Jastrow via exact basis-rotation (ancilla-free) per factor
      - Sparse residual Jastrow (density-density) on a ring graph

    Hyperparameters default to accurate-yet-lean settings and are independent of qubit count.

    Args:
        device: Backend device
        hamiltonian: MolecularHamiltonian
        pd_range (int, optional): Interaction range for PD layers over spatial orbitals (ring metric). Defaults to 1.
        include_pd2 (bool, optional): Include the second PD layer. Defaults to True.
        include_gaussian_r2 (bool, optional): Include range-2 spin-adapted Gaussian orbital rotations. Defaults to True.
        residual_jastrow_edges_per_orb (int, optional): Number of ring-neighbor edges per spatial orbital for residual Jastrow. Defaults to 1 (nearest-neighbor ring).
        lr_factors (int, optional): Number of low-rank Jastrow factors (R'). Defaults to 1.
        lr_vectors (Optional[List[np.ndarray]], optional): List of LR eigenvectors over spatial orbitals. Each of length n_spatial. If None, defaults to one uniform vector. Defaults to None.
        periodic_ring (bool, optional): Use periodic ring connectivity for pairwise graphs. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        pd_range: int = 1,
        include_pd2: bool = True,
        include_gaussian_r2: bool = True,
        residual_jastrow_edges_per_orb: int = 1,
        lr_factors: int = 1,
        lr_vectors: Optional[List[np.ndarray]] = None,
        periodic_ring: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Spin/spatial structure
        so = self.hamiltonian.get_spin_orbitals()
        if so is None or so <= 0:
            so = self.n_qubits
        self.n_spin_orb = int(so)
        self.n_spatial = max(1, self.n_spin_orb // 2)
        # Ensure spatial orbitals do not exceed available qubit pairs
        self.n_spatial = int(max(1, min(self.n_spatial, self.n_qubits // 2)))

        # Wire mapping (interleaved alpha/beta):
        # spatial index s -> alpha wire 2*s, beta wire 2*s+1
        self.alpha_wires = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
        self.beta_wires = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]

        # Connectivity builders
        def ring_pairs(n: int, max_range: int = 1, periodic: bool = True) -> List[Tuple[int, int]]:
            if n < 2:
                return []
            pairs = set()
            for d in range(1, max_range + 1):
                for i in range(n):
                    j = (i + d) % n if periodic else i + d
                    if j < n:
                        a, b = (i, j) if i < j else (j, i)
                        pairs.add((a, b))
            return sorted(pairs)

        # PD layers connectivity (range-limited ring)
        self.pd_pairs: List[Tuple[int, int]] = ring_pairs(self.n_spatial, max_range=max(pd_range, 1), periodic=periodic_ring)

        # Spin-adapted Gaussian orbital rotation connectivities
        self.gauss_r1_pairs: List[Tuple[int, int]] = ring_pairs(self.n_spatial, max_range=1, periodic=periodic_ring)
        self.gauss_r2_pairs: List[Tuple[int, int]] = ring_pairs(self.n_spatial, max_range=2, periodic=periodic_ring)
        self.include_gaussian_r2 = bool(include_gaussian_r2)

        # Residual Jastrow sparse graph (density-density on ring neighbors)
        e_per = max(0, int(residual_jastrow_edges_per_orb))
        if e_per <= 0:
            self.residual_pairs: List[Tuple[int, int]] = []
        else:
            # Use the first e_per distances in ring
            res_pairs: List[Tuple[int, int]] = []
            for d in range(1, e_per + 1):
                res_pairs.extend(ring_pairs(self.n_spatial, max_range=d, periodic=periodic_ring))
            # Deduplicate
            self.residual_pairs = sorted(list(set(res_pairs)))

        # Low-rank Jastrow configuration
        self.Rprime = max(0, int(lr_factors))
        if lr_vectors is None or len(lr_vectors) == 0:
            # Default: uniform vector (well-conditioned) for high accuracy
            default_v = np.ones((self.n_spatial,), dtype=float)
            lr_vectors = [default_v for _ in range(self.Rprime if self.Rprime > 0 else 1)]
        # Ensure we have exactly R' vectors
        if self.Rprime <= 0:
            self.Rprime = 1
        if len(lr_vectors) < self.Rprime:
            # Pad by repeating last vector
            last_v = lr_vectors[-1]
            lr_vectors = list(lr_vectors) + [np.array(last_v, dtype=float) for _ in range(self.Rprime - len(lr_vectors))]
        self.lr_vectors: List[np.ndarray] = [np.array(v, dtype=float).reshape(-1)[: self.n_spatial] for v in lr_vectors[: self.Rprime]]

        # Precompute Householder-based unitary U_r mapping v -> e1 for each LR factor
        self.lr_U_mats: List[np.ndarray] = [self._householder_to_e1(v) for v in self.lr_vectors]

        # Parameter accounting (flat params array)
        self.include_pd2 = bool(include_pd2)

        n_pd1 = len(self.pd_pairs)
        n_lambda = self.n_spatial  # on-site spin-adapted Z phases
        n_gauss_r1 = len(self.gauss_r1_pairs)
        n_gauss_r2 = len(self.gauss_r2_pairs) if self.include_gaussian_r2 else 0
        n_pd2 = len(self.pd_pairs) if self.include_pd2 else 0
        n_lrj = self.Rprime  # one scalar a_r per LR factor
        n_res = len(self.residual_pairs)

        # Store segment sizes and cumulative slices
        self._seg_sizes = {
            "pd1": n_pd1,
            "gauss_lambda": n_lambda,
            "gauss_r1": n_gauss_r1,
            "gauss_r2": n_gauss_r2,
            "pd2": n_pd2,
            "lrj": n_lrj,
            "resj": n_res,
        }
        # Total parameter count
        self.n_params = sum(self._seg_sizes.values())

        # Precompute index offsets for slicing
        self._offsets = {}
        off = 0
        for k in ["pd1", "gauss_lambda", "gauss_r1", "gauss_r2", "pd2", "lrj", "resj"]:
            self._offsets[k] = (off, off + self._seg_sizes[k])
            off += self._seg_sizes[k]

    def _householder_to_e1(self, v: np.ndarray) -> np.ndarray:
        """Construct a real orthogonal matrix H such that H @ v_hat = e1.
        Falls back to identity for near-zero vectors.
        """
        n = int(self.n_spatial)
        if n <= 1:
            return np.eye(n, dtype=float)
        v = np.array(v, dtype=float).reshape(-1)[:n]
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            return np.eye(n, dtype=float)
        v_hat = v / nv
        e1 = np.zeros((n,), dtype=float)
        e1[0] = 1.0
        diff = v_hat - e1
        nd = np.linalg.norm(diff)
        if nd < 1e-12:
            return np.eye(n, dtype=float)
        u = diff / nd
        H = np.eye(n, dtype=float) - 2.0 * np.outer(u, u)
        return H

    def _orbital_rotation(self, phi: float, p: int, q: int) -> None:
        """Spin-adapted orbital rotation between spatial orbitals p and q."""
        # Map spatial orbitals to wires (alpha p, alpha q, beta p, beta q)
        ap = 2 * p
        aq = 2 * q
        bp = 2 * p + 1
        bq = 2 * q + 1
        # Ensure wires are within device size
        if max(ap, aq, bp, bq) >= self.n_qubits:
            return
        qml.OrbitalRotation(phi=phi, wires=[ap, aq, bp, bq])

    def _apply_lr_basis(self, U: np.ndarray) -> None:
        """Apply spin-adapted single-particle basis rotation for LR factor using qml.BasisRotation.
        If fewer than two spatial orbitals, this is a no-op.
        """
        if self.n_spatial < 2:
            return
        # Apply identical basis rotation on alpha and beta sectors
        # Ensure the unitary dimension matches the number of wires to avoid decomposition errors
        target_dim = self.n_spatial
        aw = self.alpha_wires
        bw = self.beta_wires
        if len(aw) != target_dim or len(bw) != target_dim:
            eff = min(len(aw), len(bw), target_dim)
            if eff < 2:
                return
            U_eff = np.array(U, dtype=float)[:eff, :eff]
            qml.BasisRotation(wires=aw[:eff], unitary_matrix=U_eff, check=False)
            qml.BasisRotation(wires=bw[:eff], unitary_matrix=U_eff, check=False)
            return
        qml.BasisRotation(wires=aw, unitary_matrix=U, check=False)
        qml.BasisRotation(wires=bw, unitary_matrix=U, check=False)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the TwinPD-Core-R2-SAG-LRJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length n_params.
        """
        # 0) Prepare Hartree-Fock reference |HF> (fill lowest spin orbitals)
        nelec_active = 0
        try:
            nelec_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec_active = 0
        if nelec_active is None or nelec_active <= 0:
            try:
                nelec_active = int(self.hamiltonian.get_electrons())
            except Exception:
                nelec_active = 0
        nelec = max(0, min(nelec_active, self.n_qubits))
        if nelec > 0:
            occ = qml.numpy.zeros((self.n_qubits,), dtype=int)
            occ[:nelec] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        # Parameter slices
        s_pd1 = self._offsets["pd1"]
        s_gl = self._offsets["gauss_lambda"]
        s_gr1 = self._offsets["gauss_r1"]
        s_gr2 = self._offsets["gauss_r2"]
        s_pd2 = self._offsets["pd2"]
        s_lrj = self._offsets["lrj"]
        s_res = self._offsets["resj"]

        # 1) PD(1)
        idx = s_pd1[0]
        for (p, q) in self.pd_pairs:
            if p < q:
                self._orbital_rotation(phi=params[idx], p=p, q=q)
                idx += 1

        # 2) Spin-adapted Gaussian: on-site phases then range-1 and optional range-2 orbital rotations
        # 2a) On-site Z phases (spin-adapted): exp(-i lambda (Z_a + Z_b)/2)
        idx = s_gl[0]
        for s in range(self.n_spatial):
            a = 2 * s
            b = 2 * s + 1
            if a < self.n_qubits:
                qml.RZ(phi=params[idx], wires=a)
            if b < self.n_qubits:
                qml.RZ(phi=params[idx], wires=b)
            idx += 1

        # 2b) Range-1 orbital rotations
        idx = s_gr1[0]
        for (p, q) in self.gauss_r1_pairs:
            if p < q:
                self._orbital_rotation(phi=params[idx], p=p, q=q)
                idx += 1

        # 2c) Range-2 orbital rotations (optional)
        if s_gr2[1] - s_gr2[0] > 0:
            idx = s_gr2[0]
            for (p, q) in self.gauss_r2_pairs:
                if p < q:
                    self._orbital_rotation(phi=params[idx], p=p, q=q)
                    idx += 1

        # 3) PD(2) residual layer (optional)
        if s_pd2[1] - s_pd2[0] > 0:
            idx = s_pd2[0]
            for (p, q) in self.pd_pairs:
                if p < q:
                    self._orbital_rotation(phi=params[idx], p=p, q=q)
                    idx += 1

        # 4) Low-rank Jastrow via exact basis-rotation (ancilla-free)
        # For each factor r: U_r -> diag quadratic on mode 0 -> U_r^†
        if self.Rprime > 0:
            idx = s_lrj[0]
            for r in range(self.Rprime):
                Ur = self.lr_U_mats[r]

                def apply_Ur() -> None:
                    self._apply_lr_basis(U=Ur)

                apply_Ur()
                # Diagonal quadratic on the singled-out spatial mode (index 0): (n_a + n_b)^2
                # Implemented exactly via commuting terms: up to global phase
                # e^{-i a (n_a + n_b)} -> RZ(-a) on each spin; e^{-i 2a n_a n_b} -> IsingZZ(theta=a)
                a0 = 0
                b0 = 1
                if self.n_qubits >= 2:
                    qml.RZ(phi=-params[idx], wires=a0)
                    qml.RZ(phi=-params[idx], wires=b0)
                    qml.IsingZZ(phi=params[idx], wires=[a0, b0])
                idx += 1
                qml.adjoint(apply_Ur)()

        # 5) Residual Jastrow on sparse ring graph (density-density couplings)
        if s_res[1] - s_res[0] > 0:
            idx = s_res[0]
            for (i, j) in self.residual_pairs:
                # Implement four ZZ couplings approximating e^{-i delta (n_i^tot n_j^tot)} two-body part
                # Each term contributes e^{-i (delta/4) Z_i Z_j}; IsingZZ(theta) = exp(-i theta/2 Z_i Z_j)
                theta = 0.5 * params[idx]
                ai, bi = 2 * i, 2 * i + 1
                aj, bj = 2 * j, 2 * j + 1
                if ai < self.n_qubits and aj < self.n_qubits:
                    qml.IsingZZ(phi=theta, wires=[ai, aj])
                if ai < self.n_qubits and bj < self.n_qubits:
                    qml.IsingZZ(phi=theta, wires=[ai, bj])
                if bi < self.n_qubits and aj < self.n_qubits:
                    qml.IsingZZ(phi=theta, wires=[bi, aj])
                if bi < self.n_qubits and bj < self.n_qubits:
                    qml.IsingZZ(phi=theta, wires=[bi, bj])
                idx += 1
        # No measurements here.
