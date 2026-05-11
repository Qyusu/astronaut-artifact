from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRScafSinglesEXJXdbUFPS2J(BaseVQEAnsatz):
    """LR-Scaf+Singles-EXJXdb-UFP-S2J (spin-aware v3: constrained SU(2) & robust sampling)

    Design goals implemented:
    - Particle-number- and S_z-preserving core using fermionic singles/doubles and density Jastrow (ZZ)
    - Low-rank scaffolding: nearest-neighbour spatial structure and limited singles selection
    - Optional constrained SU(2)-like exchange (pair-selective top-K over spatial adjacency) built from
      number-conserving excitations + ZZ to emulate S_i·S_j while preserving N and S_z
    - Device- and problem-size-independent construction: wires and parameters scale from Hamiltonian only

    Notes:
    - Spin-orbital wire convention assumed interleaved [orb0_a, orb0_b, orb1_a, orb1_b, ...]
    - |HF> is prepared as the computational basis with the first Ne electrons occupied
    - The optimizer manages 'params'. This class only defines structure and parameter indexing

    Args:
        device (BaseDevice): Backend device
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (methods used: get_n_qubits, get_electrons)
        use_su2_jastrow (bool, optional): Enable constrained SU(2) pair exchange block. Defaults to False.
        su2_K (int, optional): Number of spatial pairs for SU(2) block (top-K by spatial adjacency). Defaults to 4.
        singles_per_occ (int, optional): Number of virtual targets per occupied spatial orbital for singles/doubles. Defaults to 2.
        share_spin_params (bool, optional): Share parameters between alpha/beta channels where applicable. Defaults to True.
        include_geminal (bool, optional): Include geminal intra-orbital IsingXY layers (G1 and G2). Defaults to True.
        include_xjx_early (bool, optional): Include early density Jastrow (ZZ) on spatial neighbours. Defaults to True.
        include_xjx_late (bool, optional): Include late density Jastrow (ZZ) on spatial neighbours. Defaults to True.
        include_mes (bool, optional): Include MES-like XY couplings along alpha/beta chains. Defaults to True.
        include_pair_loc (bool, optional): Include final local XX couplings along alpha/beta chains. Defaults to True.
        seed (Optional[int], optional): Random seed placeholder (unused, for API symmetry). Defaults to None.

    Example:
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_su2_jastrow: bool = False,
        su2_K: int = 4,
        singles_per_occ: int = 2,
        share_spin_params: bool = True,
        include_geminal: bool = True,
        include_xjx_early: bool = True,
        include_xjx_late: bool = True,
        include_mes: bool = True,
        include_pair_loc: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = self.n_spin_orb // 2
        self.nelec: int = min(self.hamiltonian.get_electrons(), self.n_spin_orb)

        # Hyperparameters
        self.use_su2_jastrow: bool = bool(use_su2_jastrow)
        self.su2_K: int = int(max(0, su2_K))
        self.singles_per_occ: int = int(max(0, singles_per_occ))
        self.share_spin_params: bool = bool(share_spin_params)
        self.include_geminal: bool = bool(include_geminal)
        self.include_xjx_early: bool = bool(include_xjx_early)
        self.include_xjx_late: bool = bool(include_xjx_late)
        self.include_mes: bool = bool(include_mes)
        self.include_pair_loc: bool = bool(include_pair_loc)

        # Spin populations (robust to odd electron counts)
        n_alpha = self.nelec // 2 + (self.nelec % 2)
        n_beta = self.nelec - n_alpha
        # Count of fully doubly-occupied spatial orbitals
        self.n_docc: int = min(n_alpha, n_beta, self.n_spatial)
        # First virtual spatial index
        self.first_virt: int = min(self.n_docc, self.n_spatial)

        # Helper lambdas for interleaved wires
        self._wa = lambda s: 2 * s
        self._wb = lambda s: 2 * s + 1

        # Precompute connectivity structures
        self.nn_spatial_pairs: List[Tuple[int, int]] = [
            (s, s + 1) for s in range(max(0, self.n_spatial - 1))
        ] if self.n_spatial >= 2 else []

        # Singles/doubles selection (low-rank nearest-virtual policy)
        max_L = max(0, min(self.singles_per_occ, max(0, self.n_spatial - self.first_virt)))
        singles_pairs: List[Tuple[int, int]] = []
        for i in range(self.n_docc):
            for k in range(max_L):
                a = self.first_virt + k
                if a < self.n_spatial:
                    singles_pairs.append((i, a))
        self.singles_pairs: List[Tuple[int, int]] = singles_pairs

        # SU(2) Jastrow pair selection: top-K by adjacency (nearest neighbours first)
        su2_candidates: List[Tuple[int, int]] = list(self.nn_spatial_pairs)
        self.su2_pairs: List[Tuple[int, int]] = su2_candidates[: min(self.su2_K, len(su2_candidates))]

        # Parameter slicing plan
        self._slices: Dict[str, Tuple[int, int]] = {}
        cursor = 0

        def add_slice(name: str, count: int) -> None:
            nonlocal cursor
            if count <= 0:
                self._slices[name] = (cursor, cursor)
                return
            self._slices[name] = (cursor, cursor + count)
            cursor += count

        # U_orb / Geminal G1
        add_slice("gem1", self.n_spatial if self.include_geminal else 0)
        # Early XJX (density ZZ on spatial NN)
        add_slice("xjx_early", (self.n_spatial - 1) if (self.include_xjx_early and self.n_spatial >= 2) else 0)
        # Singles (shared α/β if share_spin_params else two per pair)
        singles_count = len(self.singles_pairs)
        add_slice(
            "singles",
            singles_count if self.share_spin_params else 2 * singles_count,
        )
        # MES XY along α/β chains (shared parameter per spatial edge)
        add_slice("mes", (self.n_spatial - 1) if (self.include_mes and self.n_spatial >= 2) else 0)
        # Filter preconditioner global phase ω
        add_slice("omega", 1)
        # EXJXdb core: pair-doubles (i->a) with DoubleExcitation
        add_slice("doubles", len(self.singles_pairs))
        # Geminal G2
        add_slice("gem2", self.n_spatial if self.include_geminal else 0)
        # Late XJX (density ZZ on spatial NN)
        add_slice("xjx_late", (self.n_spatial - 1) if (self.include_xjx_late and self.n_spatial >= 2) else 0)
        # Pair-localization XX along α/β chains (shared parameter per edge)
        add_slice("pair_loc", (self.n_spatial - 1) if (self.include_pair_loc and self.n_spatial >= 2) else 0)
        # Optional constrained SU(2)-like exchange
        add_slice("su2", len(self.su2_pairs) if self.use_su2_jastrow else 0)

        self.n_params: int = cursor if cursor > 0 else 1  # at least 1 to comply with base API

    def _path(self, p: int, q: int) -> List[int]:
        """Inclusive monotone path [min..max] for JW parity chains."""
        if p <= q:
            return list(range(p, q + 1))
        return list(range(q, p + 1))

    def _slice(self, name: str) -> Tuple[int, int]:
        return self._slices.get(name, (0, 0))

    def _prepare_hf(self) -> None:
        """Prepare the Hartree-Fock reference state |HF> in computational basis."""
        occ = qml.numpy.zeros(shape=(self.n_spin_orb,), dtype=int)
        for w in range(self.nelec):
            if w < self.n_spin_orb:
                occ[w] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_spin_orb)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-Scaf+Singles-EXJXdb-UFP-S2J ansatz.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
        """
        # Prepare reference
        self._prepare_hf()

        # Unpack slices
        s_g1 = self._slice("gem1")
        s_xe = self._slice("xjx_early")
        s_s = self._slice("singles")
        s_mes = self._slice("mes")
        s_om = self._slice("omega")
        s_db = self._slice("doubles")
        s_g2 = self._slice("gem2")
        s_xl = self._slice("xjx_late")
        s_pl = self._slice("pair_loc")
        s_su2 = self._slice("su2")

        # Helper to guard empty slices
        def seg(a: Tuple[int, int]) -> qml.numpy.ndarray:
            return params[a[0]: a[1]] if (a[1] - a[0]) > 0 else qml.numpy.array([])

        p_g1 = seg(s_g1)
        p_xe = seg(s_xe)
        p_s = seg(s_s)
        p_mes = seg(s_mes)
        p_om = seg(s_om)
        p_db = seg(s_db)
        p_g2 = seg(s_g2)
        p_xl = seg(s_xl)
        p_pl = seg(s_pl)
        p_su2 = seg(s_su2)

        idx = 0  # local indices for some segments

        # U_orb / Geminal G1: IsingXY on each spatial (alpha,beta)
        if p_g1.size > 0:
            for s, phi in enumerate(p_g1):
                a = self._wa(s)
                b = self._wb(s)
                if b < self.n_spin_orb:
                    qml.IsingXY(phi=phi, wires=[a, b])

        # U_{XJX}^{S2,early}: density-density Jastrow on spatial nearest-neighbour pairs (α-α and β-β)
        if p_xe.size > 0 and len(self.nn_spatial_pairs) > 0:
            for (k, (i, j)) in enumerate(self.nn_spatial_pairs[: p_xe.size]):
                gamma = p_xe[k]
                qa_i, qa_j = self._wa(i), self._wa(j)
                qb_i, qb_j = self._wb(i), self._wb(j)
                qml.IsingZZ(phi=gamma, wires=[qa_i, qa_j])
                qml.IsingZZ(phi=gamma, wires=[qb_i, qb_j])

        # U_singles: fermionic single excitations (i -> a), shared α/β when configured
        if p_s.size > 0 and len(self.singles_pairs) > 0:
            if self.share_spin_params:
                for k, (i, a) in enumerate(self.singles_pairs[: p_s.size]):
                    theta = p_s[k]
                    # alpha channel
                    qa_i, qa_a = self._wa(i), self._wa(a)
                    qml.FermionicSingleExcitation(weight=theta, wires=self._path(qa_i, qa_a))
                    # beta channel
                    qb_i, qb_a = self._wb(i), self._wb(a)
                    qml.FermionicSingleExcitation(weight=theta, wires=self._path(qb_i, qb_a))
            else:
                # separate α and β parameters (in order: alpha block then beta block)
                half = p_s.size // 2
                p_sa = p_s[:half]
                p_sb = p_s[half: half + half]
                for k, (i, a) in enumerate(self.singles_pairs[: p_sa.size]):
                    theta = p_sa[k]
                    qa_i, qa_a = self._wa(i), self._wa(a)
                    qml.FermionicSingleExcitation(weight=theta, wires=self._path(qa_i, qa_a))
                for k, (i, a) in enumerate(self.singles_pairs[: p_sb.size]):
                    theta = p_sb[k]
                    qb_i, qb_a = self._wb(i), self._wb(a)
                    qml.FermionicSingleExcitation(weight=theta, wires=self._path(qb_i, qb_a))

        # U_{MES}: XY along α and β chains on spatial neighbours (shared parameter per edge)
        if p_mes.size > 0 and len(self.nn_spatial_pairs) > 0:
            for (k, (i, j)) in enumerate(self.nn_spatial_pairs[: p_mes.size]):
                lam = p_mes[k]
                qml.IsingXY(phi=lam, wires=[self._wa(i), self._wa(j)])
                qml.IsingXY(phi=lam, wires=[self._wb(i), self._wb(j)])

        # U_{FP}(omega): global RZ(omega) on all wires; later U_{FP}^\dagger(-omega)
        if p_om.size > 0:
            omega = p_om[0]
            for w in range(self.n_spin_orb):
                qml.RZ(phi=omega, wires=w)

        # U_{EXJXdb}^{core}: Pair-doubles on (i,a) with DoubleExcitation
        if p_db.size > 0 and len(self.singles_pairs) > 0:
            for k, (i, a) in enumerate(self.singles_pairs[: p_db.size]):
                th = p_db[k]
                wires = [self._wa(i), self._wb(i), self._wa(a), self._wb(a)]
                if max(wires) < self.n_spin_orb:
                    qml.DoubleExcitation(phi=th, wires=wires)

        # U_{gem}^{(G2)}: second geminal layer
        if p_g2.size > 0:
            for s, phi in enumerate(p_g2):
                a = self._wa(s)
                b = self._wb(s)
                if b < self.n_spin_orb:
                    qml.IsingXY(phi=phi, wires=[a, b])

        # U_{F,out}^\dagger: apply inverse filter RZ(-omega)
        if p_om.size > 0:
            omega = p_om[0]
            for w in range(self.n_spin_orb):
                qml.RZ(phi=-omega, wires=w)

        # U_{XJX}^{S2,late}
        if p_xl.size > 0 and len(self.nn_spatial_pairs) > 0:
            for (k, (i, j)) in enumerate(self.nn_spatial_pairs[: p_xl.size]):
                gamma = p_xl[k]
                qml.IsingZZ(phi=gamma, wires=[self._wa(i), self._wa(j)])
                qml.IsingZZ(phi=gamma, wires=[self._wb(i), self._wb(j)])

        # U_{pair_loc}^{pruned}: local XX on α/β chains (shared parameter per edge)
        if p_pl.size > 0 and len(self.nn_spatial_pairs) > 0:
            for (k, (i, j)) in enumerate(self.nn_spatial_pairs[: p_pl.size]):
                chi = p_pl[k]
                qml.IsingXX(phi=chi, wires=[self._wa(i), self._wa(j)])
                qml.IsingXX(phi=chi, wires=[self._wb(i), self._wb(j)])

        # Optional constrained SU(2)-like Jastrow (pair-selective):
        # Implemented with number-preserving XY exchange on α and β plus ZZ on αα and ββ,
        # sharing one parameter per spatial pair to emulate S_i·S_j while preserving N and S_z.
        if p_su2.size > 0 and len(self.su2_pairs) > 0:
            for k, (i, j) in enumerate(self.su2_pairs[: p_su2.size]):
                eta = p_su2[k]
                # α channel exchange
                qa_i, qa_j = self._wa(i), self._wa(j)
                qml.FermionicSingleExcitation(weight=eta, wires=self._path(qa_i, qa_j))
                qml.IsingZZ(phi=eta, wires=[qa_i, qa_j])
                # β channel exchange
                qb_i, qb_j = self._wb(i), self._wb(j)
                qml.FermionicSingleExcitation(weight=eta, wires=self._path(qb_i, qb_j))
                qml.IsingZZ(phi=eta, wires=[qb_i, qb_j])
