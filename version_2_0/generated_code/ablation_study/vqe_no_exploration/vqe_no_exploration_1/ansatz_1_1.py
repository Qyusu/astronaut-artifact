from typing import List, Tuple, Optional, Dict, Any, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SPQEGJRev2(BaseVQEAnsatz):
    """SPQE-GJ (rev.2): Topology-aware Spin/Particle-Conserving Givens + Jastrow ansatz.

    This implementation prepares an HF reference and applies, in order:
      1) D_orb layers of spin-adapted orbital Givens rotations (two SingleExcitations per spatial pair: alpha and beta).
      2) Spin-paired XX+YY mixers (pair-conserving) between selected occupied/virtual spatial orbital pairs.
      3) Optional spin-conserving singles (SingleExcitations) between selected occupied/virtual spatial orbital pairs.
      4) Sparse ZZ Jastrow terms across a selected subset of qubit pairs.
      5) Per-qubit Z phases (RZ), one parameter per qubit.

    Edge selections are built to be size-agnostic and device-topology agnostic by default, with
    light heuristics that prioritize near-neighbour spatial couplings for good performance.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian handle (use only get_* methods)
        D_orb (int, optional): number of orbital Givens layers. Defaults to 2.
        include_singles (bool, optional): include spin-conserving singles block. Defaults to False.
        include_pair_mixers (bool, optional): include pair XX+YY mixers. Defaults to True.
        jastrow_density (float, optional): fraction of candidate ZZ edges to keep (0..1]. Defaults to 0.25.
        include_local_phases (bool, optional): include one RZ parameter per qubit. Defaults to True.
        pair_window (int, optional): spatial range window for pair/single edges. Defaults to 2.
        max_pair_edges (Optional[int], optional): hard cap on number of pair edges. None for auto. Defaults to None.
        max_single_edges (Optional[int], optional): hard cap on number of singles edges. None for auto. Defaults to None.
        seed (int, optional): RNG seed for any tie-breaking in edge selection. Defaults to 123.

    Notes:
        - Parameter initialization is intentionally not handled here. The optimization framework supplies `params`.
        - Wires are treated as interleaved spin-orbitals by default: for spatial index s, alpha=2*s, beta=2*s+1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        D_orb: int = 2,
        include_singles: bool = False,
        include_pair_mixers: bool = True,
        jastrow_density: float = 0.25,
        include_local_phases: bool = True,
        pair_window: int = 2,
        max_pair_edges: Optional[int] = None,
        max_single_edges: Optional[int] = None,
        seed: int = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes (strictly via allowed getters)
        n_qubits = self.hamiltonian.get_n_qubits()
        n_so_act = self.hamiltonian.get_active_spin_orbitals()
        if not n_so_act:
            n_so_act = self.hamiltonian.get_spin_orbitals()
        if not n_so_act:
            n_so_act = n_qubits
        self.n_qubits: int = int(n_qubits)
        self.n_spin_orbitals: int = int(n_so_act)
        self.n_spatial: int = self.n_spin_orbitals // 2

        # Electrons (for HF reference and occ/virt split)
        n_e_act = self.hamiltonian.get_active_electrons()
        if not n_e_act:
            n_e_act = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(n_e_act) if n_e_act is not None else max(0, self.n_spin_orbitals // 2)

        # Hyperparameters
        self.D_orb: int = max(0, int(D_orb))
        self.include_singles: bool = bool(include_singles)
        self.include_pair_mixers: bool = bool(include_pair_mixers)
        self.jastrow_density: float = float(max(0.0, min(1.0, jastrow_density)))
        self.include_local_phases: bool = bool(include_local_phases)
        self.pair_window: int = max(1, int(pair_window))
        self.max_pair_edges: Optional[int] = int(max_pair_edges) if max_pair_edges is not None else None
        self.max_single_edges: Optional[int] = int(max_single_edges) if max_single_edges is not None else None
        self.seed: int = int(seed)

        # Build HF occupation bitstring (first n_electrons spin orbitals occupied)
        n_fill = min(self.n_electrons, self.n_spin_orbitals)
        self.hf_occ: List[int] = [1 if i < n_fill else 0 for i in range(self.n_spin_orbitals)]

        # Build orbital Givens matchings per layer: chain on spatial orbitals (alternating even/odd)
        self._orbital_pairs_per_layer: List[List[Tuple[int, int]]] = []  # pairs of spatial indices
        if self.n_spatial >= 2 and self.D_orb > 0:
            chain_pairs_even = [(i, i + 1) for i in range(0, self.n_spatial - 1, 2)]
            chain_pairs_odd = [(i, i + 1) for i in range(1, self.n_spatial - 1, 2)]
            # Each layer applies both matchings; parameters count is (n_spatial-1) per layer
            for _ in range(self.D_orb):
                layer_pairs = []
                layer_pairs.extend(chain_pairs_even)
                layer_pairs.extend(chain_pairs_odd)
                self._orbital_pairs_per_layer.append(layer_pairs)
        else:
            self._orbital_pairs_per_layer = [[] for _ in range(self.D_orb)]

        # Build pair and single edges between occupied and virtual spatial orbitals
        self.occ_spatial: int = max(0, min(self.n_spatial, self.n_electrons // 2))
        occ_set = list(range(self.occ_spatial))
        virt_set = list(range(self.occ_spatial, self.n_spatial))

        def near_window_edges(src: List[int], dst: List[int], w: int) -> List[Tuple[int, int]]:
            edges: List[Tuple[int, int]] = []
            for p in src:
                # prefer virtuals close in spatial index to p
                candidates = [a for a in dst if 1 <= (a - p) <= w]
                if not candidates:
                    # fallback: farthest within window inclusive if none in 1..w
                    candidates = [a for a in dst if a > p]
                for a in candidates:
                    edges.append((p, a))
            # de-duplicate while preserving order
            seen: set = set()
            uniq: List[Tuple[int, int]] = []
            for e in edges:
                if e not in seen:
                    seen.add(e)
                    uniq.append(e)
            return uniq

        pair_edges: List[Tuple[int, int]] = []
        if self.include_pair_mixers and self.n_spatial >= 2 and len(occ_set) > 0 and len(virt_set) > 0:
            pair_edges = near_window_edges(occ_set, virt_set, self.pair_window)
            if self.max_pair_edges is not None:
                pair_edges = pair_edges[: max(0, self.max_pair_edges)]
        self.pair_edges_spatial: List[Tuple[int, int]] = pair_edges

        single_edges: List[Tuple[int, int]] = []
        if self.include_singles and self.n_spatial >= 2 and len(occ_set) > 0 and len(virt_set) > 0:
            single_edges = near_window_edges(occ_set, virt_set, self.pair_window)
            if self.max_single_edges is not None:
                single_edges = single_edges[: max(0, self.max_single_edges)]
        self.single_edges_spatial: List[Tuple[int, int]] = single_edges

        # Build sparse ZZ edges (Jastrow): intra-orbital (alpha-beta) and nearest-neighbour same-spin
        zz_candidates: List[Tuple[int, int]] = []
        # intra-orbital alpha-beta for each spatial
        for s in range(self.n_spatial):
            qa = 2 * s
            qb = 2 * s + 1
            if qa < self.n_spin_orbitals and qb < self.n_spin_orbitals:
                zz_candidates.append((qa, qb))
        # nearest-neighbour same spin across adjacent spatial orbitals
        for s in range(self.n_spatial - 1):
            qa_a = 2 * s
            qa_b = 2 * (s + 1)
            qb_a = 2 * s + 1
            qb_b = 2 * (s + 1) + 1
            if qa_b < self.n_spin_orbitals:
                zz_candidates.append((qa_a, qa_b))  # alpha-alpha
            if qb_b < self.n_spin_orbitals:
                zz_candidates.append((qb_a, qb_b))  # beta-beta
        # take fraction according to density
        keep = int(math.ceil(self.jastrow_density * len(zz_candidates))) if zz_candidates else 0
        self.zz_edges_qubit: List[Tuple[int, int]] = zz_candidates[:keep]

        # Parameter accounting and block slices
        n_orb_params = self.D_orb * max(0, self.n_spatial - 1)
        n_pair_params = len(self.pair_edges_spatial)
        n_single_params = len(self.single_edges_spatial)
        n_zz_params = len(self.zz_edges_qubit)
        n_phase_params = self.n_spin_orbitals if self.include_local_phases else 0

        self._slices: Dict[str, slice] = {}
        k = 0
        self._slices["orbital"] = slice(k, k + n_orb_params)
        k += n_orb_params
        self._slices["pair"] = slice(k, k + n_pair_params)
        k += n_pair_params
        self._slices["singles"] = slice(k, k + n_single_params)
        k += n_single_params
        self._slices["zz"] = slice(k, k + n_zz_params)
        k += n_zz_params
        self._slices["phase"] = slice(k, k + n_phase_params)
        k += n_phase_params

        self.n_params = k  # total number of trainable parameters

    def _spatial_to_spin_wires(self, s: int) -> Tuple[int, int]:
        """Return (alpha_wire, beta_wire) for spatial orbital index s under interleaved mapping."""
        qa = 2 * s
        qb = 2 * s + 1
        return qa, qb

    def _prepare_hf(self) -> None:
        """Prepare Hartree-Fock reference using BasisState."""
        # Truncate/extend to device wire count if needed
        occ = self.hf_occ[: self.n_qubits]
        if len(occ) < self.n_qubits:
            occ = occ + [0] * (self.n_qubits - len(occ))
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SPQE-GJ (rev.2) ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Note: The 'params' argument is directly updated by the optimization library.
                Do not reassign or modify 'params' itself.
        """
        # 0) HF reference
        self._prepare_hf()

        # Local views into parameter vector
        phi_orb = params[self._slices["orbital"]]
        theta_pair = params[self._slices["pair"]]
        kappa_single = params[self._slices["singles"]]
        gamma_zz = params[self._slices["zz"]]
        phi_phase = params[self._slices["phase"]]

        # 1) Orbital Givens rotations (spin-adapted): for each layer apply alternating matchings
        # One parameter per adjacent spatial pair per layer; alpha and beta share the same angle
        idx = 0
        for layer in range(self.D_orb):
            # even then odd pairs stored in this layer list in __init__
            for (i, j) in self._orbital_pairs_per_layer[layer]:
                if i < 0 or j < 0 or i >= self.n_spatial or j >= self.n_spatial:
                    continue
                angle = 0.0
                if idx < len(phi_orb):
                    angle = phi_orb[idx]
                idx += 1
                ai, bi = self._spatial_to_spin_wires(i)
                aj, bj = self._spatial_to_spin_wires(j)
                # alpha spin SingleExcitation
                if aj < self.n_qubits and ai < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[ai, aj])
                # beta spin SingleExcitation
                if bj < self.n_qubits and bi < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[bi, bj])

        # 2) Pair XX+YY mixers (spin-paired) between selected occ/virt spatial pairs
        if self.include_pair_mixers and len(self.pair_edges_spatial) > 0:
            idx = 0
            for (p, a) in self.pair_edges_spatial:
                angle = 0.0
                if idx < len(theta_pair):
                    angle = theta_pair[idx]
                idx += 1
                pa, pb = self._spatial_to_spin_wires(p)
                aa, ab = self._spatial_to_spin_wires(a)
                # Alpha spin XX + YY
                if pa < self.n_qubits and aa < self.n_qubits:
                    qml.IsingXX(phi=angle, wires=[pa, aa])
                    qml.IsingYY(phi=angle, wires=[pa, aa])
                # Beta spin XX + YY
                if pb < self.n_qubits and ab < self.n_qubits:
                    qml.IsingXX(phi=angle, wires=[pb, ab])
                    qml.IsingYY(phi=angle, wires=[pb, ab])

        # 3) Optional singles (spin-conserving SingleExcitations)
        if self.include_singles and len(self.single_edges_spatial) > 0:
            idx = 0
            for (p, a) in self.single_edges_spatial:
                angle = 0.0
                if idx < len(kappa_single):
                    angle = kappa_single[idx]
                idx += 1
                pa, pb = self._spatial_to_spin_wires(p)
                aa, ab = self._spatial_to_spin_wires(a)
                if pa < self.n_qubits and aa < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[pa, aa])
                if pb < self.n_qubits and ab < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[pb, ab])

        # 4) Sparse ZZ Jastrow terms
        if len(self.zz_edges_qubit) > 0:
            for idx_zz, (i, j) in enumerate(self.zz_edges_qubit):
                angle = 0.0
                if idx_zz < len(gamma_zz):
                    angle = gamma_zz[idx_zz]
                if i < self.n_qubits and j < self.n_qubits:
                    qml.IsingZZ(phi=angle, wires=[i, j])

        # 5) Per-qubit Z phases (RZ via Rot(phi, 0, 0))
        if self.include_local_phases and len(phi_phase) == self.n_qubits:
            for q in range(self.n_qubits):
                qml.Rot(phi=phi_phase[q], theta=0.0, omega=0.0, wires=q)
