from typing import cast
from math import ceil, pi

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class TwinPDiSAGLRJAnsatz(BaseVQEAnsatz):
    """TwinPD‑iSAG‑LRJ: Interleaved Orthogonal Pair‑Doubles with Split Spin‑Adapted Gaussian and Low‑Rank Jastrow.

    Layers (interleaved):
      1) PD1: selected pair-doubles on occ→virt spatial pairs (spin-adapted double excitations)
      2) iSAG-local: spin-adapted Gaussian (pairwise SingleExcitation on α and β) within distance d_loc,
         plus per-orbital shared Z phases
      3) PD2: second PD layer with disjoint/nonlocal edges
      4) iSAG-skip: spin-adapted Gaussian on skip edges (|p-q|==d_skip)
      5) LRJ: low-rank Jastrow with R_lr rank-one density factors and trainable strengths
      6) Residual Jastrow: local density-density couplings with per-edge parameters

    The ansatz derives all connectivity from the Hamiltonian qubit count and active electrons.
    Defaults target good accuracy and robustness on small/medium active spaces.

    Args:
        device: execution device
        hamiltonian: MolecularHamiltonian (only get_* methods used)
        K (int | None): number of PD edges per PD layer; default min(8, ceil(N/4))
        d_loc (int): max local distance for iSAG-local edges (|p-q|<=d_loc)
        d_skip (int): skip distance for iSAG-skip edges and PD2 bias
        R_lr (int): rank of low-rank Jastrow (number of global factors)
        prepare_hf (bool): prepare Hartree-Fock reference by occupying lowest spin-orbitals
        use_skip_layer (bool): include PD2 and iSAG-skip layers
        use_lr_jastrow (bool): include low-rank Jastrow block
        use_residual_jastrow (bool): include residual local Jastrow block
        use_per_orbital_z (bool): include shared per-orbital Z phases (α and β)
        jastrow_lr_max_range (int | None): restrict LRJ ZZ pairs to |p-q|<=value (None = all)
        lr_basis (str): basis for LRJ vectors v_rp; 'cosine' supported
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        K: int | None = None,
        d_loc: int = 2,
        d_skip: int = 2,
        R_lr: int = 2,
        prepare_hf: bool = True,
        use_skip_layer: bool = True,
        use_lr_jastrow: bool = True,
        use_residual_jastrow: bool = True,
        use_per_orbital_z: bool = True,
        jastrow_lr_max_range: int | None = None,
        lr_basis: str = "cosine",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters only
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals = max(0, self.n_spin_orbitals // 2)
        self.active_electrons = int(self.hamiltonian.get_active_electrons())
        if self.active_electrons <= 0:
            self.active_electrons = int(self.hamiltonian.get_electrons())
        self.n_occ_spatial = 0 if self.n_spatial_orbitals == 0 else min(
            self.n_spatial_orbitals, max(0, self.active_electrons // 2)
        )

        # Hyperparameters
        N = self.n_spatial_orbitals
        self.K = int(min(8, ceil(N / 4))) if K is None else int(max(0, K))
        self.d_loc = int(max(1, d_loc))
        self.d_skip = int(max(1, d_skip))
        self.R_lr = int(max(0, R_lr))
        self.prepare_hf = bool(prepare_hf)
        self.use_skip_layer = bool(use_skip_layer)
        self.use_lr_jastrow = bool(use_lr_jastrow)
        self.use_residual_jastrow = bool(use_residual_jastrow)
        self.use_per_orbital_z = bool(use_per_orbital_z)
        self.jastrow_lr_max_range = (
            None if jastrow_lr_max_range is None else int(max(1, jastrow_lr_max_range))
        )
        self.lr_basis = lr_basis if lr_basis in ("cosine",) else "cosine"

        # Build connectivity and parameter layout
        self._build_connectivity()
        self._build_lr_vectors()
        self._build_param_layout()

    # -------- helper indexers --------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    def _valid_spatial(self, p: int) -> bool:
        return 0 <= p < self.n_spatial_orbitals and self._beta(p) < self.n_spin_orbitals

    # -------- connectivity builders --------
    def _build_pd_edges(self) -> None:
        N = self.n_spatial_orbitals
        occ = list(range(self.n_occ_spatial))
        virt = list(range(self.n_occ_spatial, N))
        pairs: list[tuple[int, int]] = []
        for p in occ:
            for q in virt:
                if self._valid_spatial(p) and self._valid_spatial(q) and p < q:
                    pairs.append((p, q))
        # Rank by increasing |p-q| for PD1 (more local), reserve nonlocal for PD2
        pairs.sort(key=lambda pq: abs(pq[0] - pq[1]))
        K1 = min(self.K, len(pairs))
        self.pd1_edges = pairs[:K1]
        remaining = [pq for pq in pairs if pq not in self.pd1_edges]
        # PD2: prefer nonlocal (descending |p-q|), optionally bias towards skip distance
        remaining.sort(key=lambda pq: (abs(pq[0] - pq[1]) != self.d_skip, -abs(pq[0] - pq[1])))
        self.pd2_edges = remaining[:K1] if self.use_skip_layer else []

    def _build_givens_edges(self) -> None:
        N = self.n_spatial_orbitals
        s_loc: list[tuple[int, int]] = []
        for p in range(N):
            for q in range(p + 1, N):
                if abs(p - q) <= self.d_loc and self._valid_spatial(p) and self._valid_spatial(q):
                    s_loc.append((p, q))
        self.s_loc_edges = s_loc

        s_skip: list[tuple[int, int]] = []
        if self.use_skip_layer:
            for p in range(N):
                q = p + self.d_skip
                if q < N and self._valid_spatial(p) and self._valid_spatial(q):
                    s_skip.append((p, q))
        self.s_skip_edges = s_skip

        # Residual Jastrow edges (use local graph)
        self.ej_edges = list(self.s_loc_edges)

    def _build_jastrow_lr_pairs(self) -> None:
        N = self.n_spatial_orbitals
        pairs: list[tuple[int, int]] = []
        for p in range(N):
            for q in range(p + 1, N):
                if not (self._valid_spatial(p) and self._valid_spatial(q)):
                    continue
                if self.jastrow_lr_max_range is not None and abs(p - q) > self.jastrow_lr_max_range:
                    continue
                pairs.append((p, q))
        self.jastrow_lr_pairs = pairs

    def _build_connectivity(self) -> None:
        self._build_pd_edges()
        self._build_givens_edges()
        self._build_jastrow_lr_pairs()

    # -------- low-rank Jastrow basis --------
    def _cosine_basis(self, r: int, N: int) -> list[float]:
        # r in [1..R_lr]; DCT-II like vector, normalized
        if N <= 0:
            return []
        vec = [float(qml.numpy.cos(pi * (p + 0.5) * r / N)) for p in range(N)]
        norm = (sum(v * v for v in vec) ** 0.5) or 1.0
        return [v / norm for v in vec]

    def _build_lr_vectors(self) -> None:
        N = self.n_spatial_orbitals
        self.lr_vectors: list[list[float]] = []
        if not self.use_lr_jastrow or self.R_lr <= 0 or N <= 1:
            return
        R = min(self.R_lr, N)
        for r in range(1, R + 1):
            if self.lr_basis == "cosine":
                self.lr_vectors.append(self._cosine_basis(r, N))
            else:
                self.lr_vectors.append(self._cosine_basis(r, N))

    # -------- parameter layout --------
    def _build_param_layout(self) -> None:
        n_pd1 = len(self.pd1_edges)
        n_g_loc = len(self.s_loc_edges)
        n_lambda = self.n_spatial_orbitals if self.use_per_orbital_z else 0
        n_pd2 = len(self.pd2_edges) if self.use_skip_layer else 0
        n_g_skip = len(self.s_skip_edges) if self.use_skip_layer else 0
        n_j_lr = self.R_lr if (self.use_lr_jastrow and len(self.lr_vectors) > 0) else 0
        n_j_res = len(self.ej_edges) if self.use_residual_jastrow else 0

        off = 0
        self.off_pd1 = off; off += n_pd1
        self.off_g_loc = off; off += n_g_loc
        self.off_lambda = off; off += n_lambda
        self.off_pd2 = off; off += n_pd2
        self.off_g_skip = off; off += n_g_skip
        self.off_j_lr = off; off += n_j_lr
        self.off_j_res = off; off += n_j_res

        self.n_params = off

    # -------- circuit --------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        n_spin = self.n_spin_orbitals
        N = self.n_spatial_orbitals

        # HF reference
        if self.prepare_hf and n_spin > 0:
            n_fill = int(min(max(0, self.active_electrons), n_spin))
            for w in range(n_fill):
                qml.PauliX(wires=w)

        # PD1
        for k, (p, q) in enumerate(self.pd1_edges):
            theta = params[self.off_pd1 + k]
            wa, wb, wc, wd = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
            if wd < n_spin:
                qml.DoubleExcitation(phi=theta, wires=[wa, wb, wc, wd])

        # iSAG-local (spin-adapted Gaussian) + per-orbital Z
        for k, (p, q) in enumerate(self.s_loc_edges):
            kappa = params[self.off_g_loc + k]
            wa, wb, wc, wd = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
            if wc < n_spin:
                qml.SingleExcitation(phi=kappa, wires=[wa, wc])
            if wd < n_spin:
                qml.SingleExcitation(phi=kappa, wires=[wb, wd])
        if self.use_per_orbital_z:
            for p in range(N):
                lam = params[self.off_lambda + p]
                wa, wb = self._alpha(p), self._beta(p)
                if wa < n_spin:
                    qml.RZ(phi=lam, wires=wa)
                if wb < n_spin:
                    qml.RZ(phi=lam, wires=wb)

        # PD2
        if self.use_skip_layer:
            for k, (p, q) in enumerate(self.pd2_edges):
                theta = params[self.off_pd2 + k]
                wa, wb, wc, wd = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
                if wd < n_spin:
                    qml.DoubleExcitation(phi=theta, wires=[wa, wb, wc, wd])

        # iSAG-skip
        if self.use_skip_layer:
            for k, (p, q) in enumerate(self.s_skip_edges):
                kappa = params[self.off_g_skip + k]
                wa, wb, wc, wd = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
                if wc < n_spin:
                    qml.SingleExcitation(phi=kappa, wires=[wa, wc])
                if wd < n_spin:
                    qml.SingleExcitation(phi=kappa, wires=[wb, wd])

        # Low-rank Jastrow (apply ZZ with rank-weighted strengths)
        if self.use_lr_jastrow and len(self.lr_vectors) > 0 and len(self.jastrow_lr_pairs) > 0:
            for r, v in enumerate(self.lr_vectors):
                a_r = params[self.off_j_lr + r]
                for (p, q) in self.jastrow_lr_pairs:
                    coeff = a_r * v[p] * v[q]
                    wa, wb, wc, wd = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
                    if wc < n_spin:
                        qml.IsingZZ(phi=coeff, wires=[wa, wc])
                    if wd < n_spin:
                        qml.IsingZZ(phi=coeff, wires=[wa, wd])
                    if wc < n_spin:
                        qml.IsingZZ(phi=coeff, wires=[wb, wc])
                    if wd < n_spin:
                        qml.IsingZZ(phi=coeff, wires=[wb, wd])

        # Residual Jastrow (local per-edge)
        if self.use_residual_jastrow:
            for k, (p, q) in enumerate(self.ej_edges):
                delta = params[self.off_j_res + k]
                wa, wb, wc, wd = self._alpha(p), self._beta(p), self._alpha(q), self._beta(q)
                if wc < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wa, wc])
                if wd < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wa, wd])
                if wc < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wb, wc])
                if wd < n_spin:
                    qml.IsingZZ(phi=delta, wires=[wb, wd])
