from typing import cast, List, Tuple, Optional, Dict

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDDFOHIRLRJv2Ansatz(BaseVQEAnsatz):
    """TwinPD-DFO-Hybrid-IRLRJ-v2

    Lean backbone with:
      - PD(1) pair-doubles on a ring graph (spin-adapted Givens via qml.OrbitalRotation)
      - Spin-adapted Gaussian: on-site phases + range-1 ring rotations + optional range-2 ring
      - PD(2) residual layer (subset of ring pairs)
      - Per-irrep low-rank Jastrow via exact basis-rotation (ancilla-free)
      - Sparse residual Jastrow (density-density) on a ring graph

    Defaults are size-agnostic and chosen for high accuracy within a lean budget.

    Args:
        device: Quantum device wrapper
        hamiltonian: MolecularHamiltonian
        pd1_range: PD(1) pair-doubles range over spatial-orbital ring (>=1). Defaults to 1.
        include_gaussian_r2: Include Gaussian range-2 ring. Defaults to True.
        pd2_enable: Include PD(2) layer. Defaults to True.
        pd2_range: Base range for PD(2) pairs (>=1). Defaults to 2.
        pd2_frac: Fraction of PD(2) candidate pairs to include (0..1]. Defaults to 0.5.
        residual_jastrow_edges_per_orb: Residual Jastrow ring distances per orbital (>=0). Defaults to 1.
        irreps: Optional list of irreps, each a list of spatial-orbital indices. Defaults to a single irrep of all orbitals.
        lr_factors_per_irrep: Optional list giving number of LR Jastrow factors per irrep. Defaults to 1 per irrep.
        lr_vectors_per_irrep: Optional list (per irrep) of lists of vectors (one per LR factor), each length = irrep size.
            If None, defaults to uniform vector per factor in each irrep.
        periodic_ring: Use periodic ring connectivity. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        pd1_range: int = 1,
        include_gaussian_r2: bool = True,
        pd2_enable: bool = True,
        pd2_range: int = 2,
        pd2_frac: float = 0.5,
        residual_jastrow_edges_per_orb: int = 1,
        irreps: Optional[List[List[int]]] = None,
        lr_factors_per_irrep: Optional[List[int]] = None,
        lr_vectors_per_irrep: Optional[List[List[np.ndarray]]] = None,
        periodic_ring: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        so = self.hamiltonian.get_spin_orbitals()
        if so is None or so <= 0:
            so = self.n_qubits
        self.n_spin_orb = int(so)
        self.n_spatial = max(1, self.n_spin_orb // 2)

        # Spin-interleaved wire mapping: spatial s -> (alpha=2s, beta=2s+1)
        self.alpha_wires_all: List[int] = [2 * s for s in range(self.n_spatial) if 2 * s < self.n_qubits]
        self.beta_wires_all: List[int] = [2 * s + 1 for s in range(self.n_spatial) if 2 * s + 1 < self.n_qubits]

        # Irreps over spatial orbitals
        if irreps is None or len(irreps) == 0:
            self.irreps: List[List[int]] = [list(range(self.n_spatial))]
        else:
            # sanitize indices and clip to available orbitals
            self.irreps = []
            for ir in irreps:
                filtered = sorted({i for i in ir if 0 <= i < self.n_spatial})
                if len(filtered) > 0:
                    self.irreps.append(filtered)
            if len(self.irreps) == 0:
                self.irreps = [list(range(self.n_spatial))]

        # Helper: ring pairs over a given ordered list of spatial indices
        def ring_pairs(indices: List[int], max_range: int, periodic: bool) -> List[Tuple[int, int]]:
            n = len(indices)
            if n < 2:
                return []
            pairs = set()
            for d in range(1, max_range + 1):
                for t, i in enumerate(indices):
                    j_pos = (t + d) % n if periodic else t + d
                    if j_pos < n:
                        a = indices[t]
                        b = indices[j_pos]
                        if a != b:
                            u, v = (a, b) if a < b else (b, a)
                            pairs.add((u, v))
            return sorted(pairs)

        self.periodic_ring = bool(periodic_ring)

        # PD(1) pairs: ring on all spatial orbitals up to pd1_range
        self.pd1_range = max(1, int(pd1_range))
        self.pd1_pairs: List[Tuple[int, int]] = ring_pairs(list(range(self.n_spatial)), self.pd1_range, self.periodic_ring)

        # Gaussian rotations: range-1 ring always, optional range-2 ring
        self.gauss_r1_pairs: List[Tuple[int, int]] = ring_pairs(list(range(self.n_spatial)), 1, self.periodic_ring)
        self.include_gaussian_r2 = bool(include_gaussian_r2)
        self.gauss_r2_pairs: List[Tuple[int, int]] = ring_pairs(list(range(self.n_spatial)), 2, self.periodic_ring)

        # PD(2) candidate pairs (residual layer)
        self.pd2_enable = bool(pd2_enable)
        self.pd2_range = max(1, int(pd2_range))
        self.pd2_frac = float(pd2_frac) if pd2_frac > 0 else 0.0
        pd2_candidates: List[Tuple[int, int]] = ring_pairs(list(range(self.n_spatial)), self.pd2_range, self.periodic_ring)
        k2 = int(np.ceil(self.pd2_frac * len(pd2_candidates))) if self.pd2_enable else 0
        self.pd2_pairs: List[Tuple[int, int]] = pd2_candidates[:k2] if k2 > 0 else []

        # Residual Jastrow sparse pairs on global ring distances 1..E
        E = max(0, int(residual_jastrow_edges_per_orb))
        res_pairs: List[Tuple[int, int]] = []
        for d in range(1, E + 1):
            res_pairs += ring_pairs(list(range(self.n_spatial)), d, self.periodic_ring)
        self.residual_pairs: List[Tuple[int, int]] = sorted(list(set(res_pairs)))

        # Per-irrep LR Jastrow configuration
        n_ir = len(self.irreps)
        if lr_factors_per_irrep is None or len(lr_factors_per_irrep) != n_ir:
            self.lr_factors_per_irrep: List[int] = [1 for _ in range(n_ir)]
        else:
            self.lr_factors_per_irrep = [max(0, int(x)) for x in lr_factors_per_irrep]

        # Default LR vectors: uniform over each irrep, repeated per factor
        if lr_vectors_per_irrep is None or len(lr_vectors_per_irrep) != n_ir:
            lr_vectors_per_irrep = []
            for ir in self.irreps:
                m = len(ir)
                vec = np.ones((m,), dtype=float)
                lr_vectors_per_irrep.append([vec.copy() for _ in range(max(1, self.lr_factors_per_irrep[self.irreps.index(ir)]))])
        # Normalize shapes and counts
        self.lr_vectors_per_irrep: List[List[np.ndarray]] = []
        for i_ir, ir in enumerate(self.irreps):
            m = len(ir)
            vecs = lr_vectors_per_irrep[i_ir] if i_ir < len(lr_vectors_per_irrep) else []
            if len(vecs) < self.lr_factors_per_irrep[i_ir]:
                if len(vecs) == 0:
                    base = np.ones((m,), dtype=float)
                    vecs = [base.copy() for _ in range(self.lr_factors_per_irrep[i_ir])]
                else:
                    last = np.array(vecs[-1], dtype=float).reshape(-1)[:m]
                    vecs = list(vecs) + [last.copy() for _ in range(self.lr_factors_per_irrep[i_ir] - len(vecs))]
            # clip each to irrep size
            clipped = [np.array(v, dtype=float).reshape(-1)[:m] for v in vecs[: self.lr_factors_per_irrep[i_ir]]]
            self.lr_vectors_per_irrep.append(clipped)

        # Precompute per-irrep wires and U matrices per LR factor
        self.irrep_alpha_wires: List[List[int]] = []
        self.irrep_beta_wires: List[List[int]] = []
        self.lr_U_mats: List[List[np.ndarray]] = []
        for ir in self.irreps:
            a_w = [2 * s for s in ir if 2 * s < self.n_qubits]
            b_w = [2 * s + 1 for s in ir if 2 * s + 1 < self.n_qubits]
            # Ensure alpha/beta sectors use the same number of wires to match unitary dimensions
            n_avail = min(len(a_w), len(b_w))
            a_w = a_w[:n_avail]
            b_w = b_w[:n_avail]
            self.irrep_alpha_wires.append(a_w)
            self.irrep_beta_wires.append(b_w)
        for i_ir, ir in enumerate(self.irreps):
            mats = []
            # dimension available equals number of wires in either sector (kept equal above)
            m_avail = min(len(self.irrep_alpha_wires[i_ir]), len(self.irrep_beta_wires[i_ir]))
            for v in self.lr_vectors_per_irrep[i_ir]:
                v_clip = np.array(v, dtype=float).reshape(-1)[:m_avail]
                mats.append(self._householder_to_e1(v_clip))
            self.lr_U_mats.append(mats)

        # Parameter accounting
        n_pd1 = len(self.pd1_pairs)
        n_lambda = self.n_spatial
        n_gr1 = len(self.gauss_r1_pairs)
        n_gr2 = len(self.gauss_r2_pairs) if self.include_gaussian_r2 else 0
        n_pd2 = len(self.pd2_pairs)
        n_lrj = sum(self.lr_factors_per_irrep)
        n_res = len(self.residual_pairs)

        self._seg_sizes: Dict[str, int] = {
            "pd1": n_pd1,
            "gauss_lambda": n_lambda,
            "gauss_r1": n_gr1,
            "gauss_r2": n_gr2,
            "pd2": n_pd2,
            "lrj": n_lrj,
            "resj": n_res,
        }

        self.n_params = sum(self._seg_sizes.values())

        # Parameter offsets for flat slicing
        self._offsets: Dict[str, Tuple[int, int]] = {}
        off = 0
        for key in ["pd1", "gauss_lambda", "gauss_r1", "gauss_r2", "pd2", "lrj", "resj"]:
            size = self._seg_sizes[key]
            self._offsets[key] = (off, off + size)
            off += size

    def _householder_to_e1(self, v: np.ndarray) -> np.ndarray:
        """Real orthogonal matrix H such that H @ (v/||v||) = e1. Identity if v ~ 0 or already aligned."""
        m = int(v.size)
        if m <= 1:
            return np.eye(m, dtype=float)
        nv = float(np.linalg.norm(v))
        if nv < 1e-12:
            return np.eye(m, dtype=float)
        vh = v.reshape(-1) / nv
        e1 = np.zeros((m,), dtype=float)
        e1[0] = 1.0
        d = vh - e1
        nd = float(np.linalg.norm(d))
        if nd < 1e-12:
            return np.eye(m, dtype=float)
        u = d / nd
        H = np.eye(m, dtype=float) - 2.0 * np.outer(u, u)
        return H

    def _orbital_rotation(self, phi: float, p: int, q: int) -> None:
        """Spin-adapted orbital rotation between spatial orbitals p, q using qml.OrbitalRotation."""
        ap, aq = 2 * p, 2 * q
        bp, bq = 2 * p + 1, 2 * q + 1
        if max(ap, aq, bp, bq) >= self.n_qubits:
            return
        qml.OrbitalRotation(phi=phi, wires=[ap, aq, bp, bq])

    def _apply_basis_rotation(self, U: np.ndarray, alpha_wires: List[int], beta_wires: List[int]) -> None:
        """Apply identical single-particle basis rotation on alpha/beta sectors for a given irrep.

        Note: In PennyLane 0.39, qml.BasisRotation expects the number of wires to match the unitary dimension.
        Ensure this by only applying when we have at least two wires and clipping U accordingly during init.
        """
        if len(alpha_wires) >= 2 and U.shape[0] == len(alpha_wires):
            qml.BasisRotation(wires=alpha_wires, unitary_matrix=U, check=False)
        if len(beta_wires) >= 2 and U.shape[0] == len(beta_wires):
            qml.BasisRotation(wires=beta_wires, unitary_matrix=U, check=False)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the TwinPD-DFO-Hybrid-IRLRJ-v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length n_params.
        """
        # Prepare Hartree-Fock reference |HF>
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

        # Slices
        s_pd1 = self._offsets["pd1"]
        s_gl = self._offsets["gauss_lambda"]
        s_gr1 = self._offsets["gauss_r1"]
        s_gr2 = self._offsets["gauss_r2"]
        s_pd2 = self._offsets["pd2"]
        s_lrj = self._offsets["lrj"]
        s_res = self._offsets["resj"]

        # 1) PD(1): pair Givens on ring
        idx = s_pd1[0]
        for (p, q) in self.pd1_pairs:
            if p < q:
                self._orbital_rotation(phi=params[idx], p=p, q=q)
                idx += 1

        # 2) Spin-adapted Gaussian layer
        # 2a) On-site phases: exp(-i lambda (Z_a+Z_b)/2) -> RZ(lambda) on both spins (note: RZ(phi) = e^{-i phi Z/2})
        idx = s_gl[0]
        for s in range(self.n_spatial):
            a, b = 2 * s, 2 * s + 1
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

        # 3) PD(2): residual layer (subset)
        if s_pd2[1] - s_pd2[0] > 0:
            idx = s_pd2[0]
            for (p, q) in self.pd2_pairs:
                if p < q:
                    self._orbital_rotation(phi=params[idx], p=p, q=q)
                    idx += 1

        # 4) Per-irrep Low-Rank Jastrow via exact basis-rotation
        # For each irrep and each LR factor r: U_r -> exp(-i a (n_tot,mode0)^2) -> U_r^†
        if s_lrj[1] - s_lrj[0] > 0:
            idx = s_lrj[0]
            for i_ir, ir in enumerate(self.irreps):
                a_wires = self.irrep_alpha_wires[i_ir]
                b_wires = self.irrep_beta_wires[i_ir]
                # mode-0 wires in this irrep's ordering, if present
                has_mode0 = (len(a_wires) >= 1) and (len(b_wires) >= 1)
                for r in range(self.lr_factors_per_irrep[i_ir]):
                    U = self.lr_U_mats[i_ir][r]

                    def apply_U() -> None:
                        self._apply_basis_rotation(U=U, alpha_wires=a_wires, beta_wires=b_wires)

                    apply_U()
                    if has_mode0:
                        wa0 = a_wires[0]
                        wb0 = b_wires[0]
                        # Exact mapping up to global phase:
                        # e^{-i a (n_a+n_b)^2} = e^{-i 3a/2} RZ_a(-2a) RZ_b(-2a) IsingZZ(a)
                        qml.RZ(phi=-2.0 * params[idx], wires=wa0)
                        qml.RZ(phi=-2.0 * params[idx], wires=wb0)
                        qml.IsingZZ(phi=params[idx], wires=[wa0, wb0])
                    idx += 1
                    qml.adjoint(apply_U)()

        # 5) Residual Jastrow: sparse density-density on ring graph
        if s_res[1] - s_res[0] > 0:
            idx = s_res[0]
            for (i, j) in self.residual_pairs:
                ai, bi = 2 * i, 2 * i + 1
                aj, bj = 2 * j, 2 * j + 1
                theta = 0.5 * params[idx]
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
