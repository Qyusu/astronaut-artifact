from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SafeMesSjR2Ansatz(BaseVQEAnsatz):
    r"""SAFE-MES-SJ-R2 ansatz with shot-aware design principles.

    The circuit preserves the high-level block structure:
      U_XJX^late · U_pair_loc^pruned · U_gem^(2) · U_SA-FLR2^(2)
      · U_FP,out^\dagger · U_F,out^\dagger · U_EXJX^core
      · U_SA-FLR2^(1) · U_FP,in · U_F,in · U_MES · U_singles · U_XJX^early · U_orb

    Defaults scale with problem size and target robust accuracy.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian (use only allowed get_* methods)

    Hyperparameters (defaults chosen for accuracy-oriented yet pruned setup):
        use_reference (bool): prepare HF reference |11..100..0>. Default True
        depth_orb (int): layers of orbital-like singles brickwork. Default 2
        depth_mes (int): layers of MES (XX+YY) brickwork. Default 2
        singles_k (int): singles per occupied orbital (occ->virt). Default 2
        r1 (Optional[int]): SA-FLR2 first stage rank/depth. Default set from n_qubits
        r2 (Optional[int]): SA-FLR2 second stage rank/depth. Default set from n_qubits
        echo_reps (int): EXJX echo repetitions. Default 1
        k_pair (Optional[int]): pruned pair-local excitations count. Default set from electrons
        k_gem (Optional[int]): geminal double excitations count. Default set from electrons
        periodic_brickwork (bool): if True, wrap-around in brickwork pairings. Default False
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        use_reference: bool = True,
        depth_orb: int = 2,
        depth_mes: int = 2,
        singles_k: int = 2,
        r1: Optional[int] = None,
        r2: Optional[int] = None,
        echo_reps: int = 1,
        k_pair: Optional[int] = None,
        k_gem: Optional[int] = None,
        periodic_brickwork: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes (must use allowed methods only)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        active_e = self.hamiltonian.get_active_electrons()
        if active_e is None or active_e <= 0:
            active_e = self.hamiltonian.get_electrons()
        # clamp electrons to available qubits
        self.n_electrons: int = int(max(0, min(self.n_qubits, active_e)))

        # hyperparameters
        self.use_reference: bool = bool(use_reference)
        self.depth_orb: int = max(0, int(depth_orb))
        self.depth_mes: int = max(0, int(depth_mes))
        self.singles_k: int = max(0, int(singles_k))
        self.echo_reps: int = max(0, int(echo_reps))
        self.periodic_brickwork: bool = bool(periodic_brickwork)

        # adaptive defaults based on problem size
        num_edges = max(self.n_qubits - 1, 0)
        if r1 is None:
            self.r1: int = max(0, min(6, num_edges))  # top low-rank tier
        else:
            self.r1 = max(0, int(r1))
        if r2 is None:
            self.r2: int = max(0, min(4, num_edges))  # secondary low-rank tier
        else:
            self.r2 = max(0, int(r2))

        # occupied/virtual partition
        self.occ_indices: List[int] = list(range(min(self.n_electrons, self.n_qubits)))
        self.virt_indices: List[int] = list(range(len(self.occ_indices), self.n_qubits))

        # default counts for pruned local pairs and geminals
        if k_pair is None:
            # prioritize 1-8 localized pairs depending on electrons
            base_kp = max(2, min(8, len(self.occ_indices)))
            self.k_pair: int = base_kp
        else:
            self.k_pair = max(0, int(k_pair))

        if k_gem is None:
            max_gem = min(len(self.occ_indices) // 2, len(self.virt_indices) // 2)
            self.k_gem: int = max(0, min(3, max_gem))
        else:
            self.k_gem = max(0, int(k_gem))

        # cached topology helpers
        self.num_edges: int = num_edges
        self.pairs_per_brick: int = self._brickwork_pairs_per_layer()

        # precompute pairing schedules for electron-aware blocks
        self.singles_pairs: List[Tuple[int, int]] = self._build_singles_pairs()
        self.pair_loc_pairs: List[Tuple[int, int]] = self._build_pair_loc_pairs()
        self.gem_quads: List[Tuple[int, int, int, int]] = self._build_gem_quads()

        # parameter counts per block
        self.num_orb_params: int = self.depth_orb * self.pairs_per_brick
        self.num_xjx_early_params: int = self.num_edges
        self.num_singles_params: int = len(self.singles_pairs)
        self.num_mes_params: int = self.depth_mes * 2 * self.pairs_per_brick  # XX and YY per pair
        self.num_fin_params: int = self.n_qubits
        self.num_fpin_params: int = self.n_qubits
        self.num_sa1_params: int = self.r1 * self.num_edges
        self.num_exjx_params: int = 2 * self.echo_reps * self.num_edges  # gamma and theta per edge per echo
        self.num_fout_params: int = self.n_qubits
        self.num_fpout_params: int = self.n_qubits
        self.num_sa2_params: int = self.r2 * self.num_edges
        self.num_gem_params: int = len(self.gem_quads)
        self.num_pair_loc_params: int = len(self.pair_loc_pairs)
        self.num_xjx_late_params: int = self.num_edges

        # total parameter count
        self.n_params = (
            self.num_orb_params
            + self.num_xjx_early_params
            + self.num_singles_params
            + self.num_mes_params
            + self.num_fin_params
            + self.num_fpin_params
            + self.num_sa1_params
            + self.num_exjx_params
            + self.num_fout_params
            + self.num_fpout_params
            + self.num_sa2_params
            + self.num_gem_params
            + self.num_pair_loc_params
            + self.num_xjx_late_params
        )

    # -------------------------- helper topology builders --------------------------

    def _brickwork_pairs_per_layer(self) -> int:
        if self.n_qubits < 2:
            return 0
        # number of disjoint pairs in a brick layer (no wrap-around by default)
        return self.n_qubits // 2

    def _chain_edges(self) -> List[Tuple[int, int]]:
        # linear chain edges (0,1), (1,2), ... used for ZZ/XX/YY layers
        return [(i, i + 1) for i in range(max(0, self.n_qubits - 1))]

    def _brick_pairs(self, offset: int) -> List[Tuple[int, int]]:
        # disjoint neighbor pairs with offset parity. If periodic, optionally add wrap pair.
        pairs: List[Tuple[int, int]] = []
        start = 1 if offset % 2 else 0
        i = start
        while i + 1 < self.n_qubits:
            pairs.append((i, i + 1))
            i += 2
        if self.periodic_brickwork and self.n_qubits % 2 == 1:
            # wrap-around last with first for odd n, keeping parity
            last = self.n_qubits - 1
            if (last, 0) not in pairs and (0, last) not in pairs:
                pairs.append((last, 0))
        return pairs

    def _build_singles_pairs(self) -> List[Tuple[int, int]]:
        if not self.occ_indices or not self.virt_indices or self.singles_k <= 0:
            return []
        pairs: List[Tuple[int, int]] = []
        V = len(self.virt_indices)
        for oi, p in enumerate(self.occ_indices):
            take = min(self.singles_k, V)
            for t in range(take):
                a = self.virt_indices[(oi * self.singles_k + t) % V]
                pair = (p, a) if p < a else (a, p)
                pairs.append(pair)
        # deduplicate while preserving order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for pr in pairs:
            if pr not in seen:
                seen.add(pr)
                uniq.append(pr)
        return uniq

    def _build_pair_loc_pairs(self) -> List[Tuple[int, int]]:
        # choose up to k_pair localized singles, prioritizing small index distance
        all_pairs: List[Tuple[int, int]] = []
        for p in self.occ_indices:
            for a in self.virt_indices:
                all_pairs.append((p, a) if p < a else (a, p))
        # sort by locality (index distance)
        all_pairs = sorted(set(all_pairs), key=lambda pr: abs(pr[0] - pr[1]))
        return all_pairs[: self.k_pair]

    def _build_gem_quads(self) -> List[Tuple[int, int, int, int]]:
        # build non-overlapping (i,j -> a,b) quadruplets for DoubleExcitation
        quads: List[Tuple[int, int, int, int]] = []
        occ_pairs: List[Tuple[int, int]] = []
        virt_pairs: List[Tuple[int, int]] = []
        # disjoint adjacent pairs inside occ and virt sectors
        for i in range(0, len(self.occ_indices) - 1, 2):
            occ_pairs.append((self.occ_indices[i], self.occ_indices[i + 1]))
        for i in range(0, len(self.virt_indices) - 1, 2):
            virt_pairs.append((self.virt_indices[i], self.virt_indices[i + 1]))
        take = min(self.k_gem, len(occ_pairs), len(virt_pairs))
        for t in range(take):
            i, j = occ_pairs[t]
            a, b = virt_pairs[t]
            quads.append((i, j, a, b))
        return quads

    # ------------------------------ circuit blocks ------------------------------

    def _prepare_reference(self) -> None:
        if self.use_reference and self.n_electrons > 0:
            for w in range(min(self.n_electrons, self.n_qubits)):
                qml.PauliX(wires=w)

    def _U_orb(self, params: qml.numpy.ndarray, idx: int) -> int:
        # orbital-like singles brickwork
        for l in range(self.depth_orb):
            pairs = self._brick_pairs(offset=l)
            for (i, j) in pairs:
                if idx >= len(params):
                    return idx
                qml.SingleExcitation(phi=params[idx], wires=[i, j])
                idx += 1
        return idx

    def _U_XJX(self, params: qml.numpy.ndarray, idx: int) -> int:
        # X-J-X with ZZ entanglers on chain
        edges = self._chain_edges()
        for w in range(self.n_qubits):
            qml.PauliX(wires=w)
        for (i, j) in edges:
            if idx >= len(params):
                return idx
            qml.IsingZZ(phi=params[idx], wires=[i, j])
            idx += 1
        for w in range(self.n_qubits):
            qml.PauliX(wires=w)
        return idx

    def _U_singles(self, params: qml.numpy.ndarray, idx: int) -> int:
        # occupied-virtual singles
        for (p, a) in self.singles_pairs:
            if idx >= len(params):
                return idx
            qml.SingleExcitation(phi=params[idx], wires=[p, a])
            idx += 1
        return idx

    def _U_MES(self, params: qml.numpy.ndarray, idx: int) -> int:
        # XX+YY brickwork layers
        for l in range(self.depth_mes):
            pairs = self._brick_pairs(offset=l)
            for (i, j) in pairs:
                if idx + 1 >= len(params):
                    return len(params)
                qml.IsingXX(phi=params[idx], wires=[i, j])
                qml.IsingYY(phi=params[idx + 1], wires=[i, j])
                idx += 2
        return idx

    def _U_F_in(self, params: qml.numpy.ndarray, idx: int) -> int:
        # single-qubit mixers (RY)
        for w in range(self.n_qubits):
            if idx >= len(params):
                return idx
            qml.RY(phi=params[idx], wires=w)
            idx += 1
        return idx

    def _U_FP_in(self, params: qml.numpy.ndarray, idx: int) -> int:
        # single-qubit phases (RZ)
        for w in range(self.n_qubits):
            if idx >= len(params):
                return idx
            qml.RZ(phi=params[idx], wires=w)
            idx += 1
        return idx

    def _U_SA_FLR2(self, params: qml.numpy.ndarray, idx: int, depth_r: int) -> int:
        # low-rank ZZ layers over chain edges
        edges = self._chain_edges()
        for _ in range(depth_r):
            for (i, j) in edges:
                if idx >= len(params):
                    return idx
                qml.IsingZZ(phi=params[idx], wires=[i, j])
                idx += 1
        return idx

    def _U_EXJX_core(self, params: qml.numpy.ndarray, idx: int) -> int:
        # echo: ZZ(gamma) -> X all -> ZZ(theta), repeated
        edges = self._chain_edges()
        for _ in range(self.echo_reps):
            for (i, j) in edges:
                if idx >= len(params):
                    return idx
                qml.IsingZZ(phi=params[idx], wires=[i, j])  # gamma
                idx += 1
            for w in range(self.n_qubits):
                qml.PauliX(wires=w)
            for (i, j) in edges:
                if idx >= len(params):
                    return idx
                qml.IsingZZ(phi=params[idx], wires=[i, j])  # theta
                idx += 1
        return idx

    def _U_F_out_dagger(self, params: qml.numpy.ndarray, idx: int) -> int:
        # inverse of F_out: apply RY(-theta)
        for w in range(self.n_qubits):
            if idx >= len(params):
                return idx
            qml.RY(phi=-params[idx], wires=w)
            idx += 1
        return idx

    def _U_FP_out_dagger(self, params: qml.numpy.ndarray, idx: int) -> int:
        # inverse of FP_out: apply RZ(-omega)
        for w in range(self.n_qubits):
            if idx >= len(params):
                return idx
            qml.RZ(phi=-params[idx], wires=w)
            idx += 1
        return idx

    def _U_gem(self, params: qml.numpy.ndarray, idx: int) -> int:
        # geminal double excitations on disjoint (i,j)->(a,b)
        for (i, j, a, b) in self.gem_quads:
            if idx >= len(params):
                return idx
            qml.DoubleExcitation(phi=params[idx], wires=[i, j, a, b])
            idx += 1
        return idx

    def _U_pair_loc_pruned(self, params: qml.numpy.ndarray, idx: int) -> int:
        # pruned localized singles
        for (p, a) in self.pair_loc_pairs:
            if idx >= len(params):
                return idx
            qml.SingleExcitation(phi=params[idx], wires=[p, a])
            idx += 1
        return idx

    def _U_XJX_late(self, params: qml.numpy.ndarray, idx: int) -> int:
        return self._U_XJX(params=params, idx=idx)

    # ------------------------------ public circuit ------------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAFE-MES-SJ-R2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat array of shape (n_params,)
        """
        # reference state
        self._prepare_reference()

        # parameter pointer
        p = 0

        # U_orb(Φ)
        p = self._U_orb(params=params, idx=p)
        # U_XJX^early
        p = self._U_XJX(params=params, idx=p)
        # U_singles(κ_g)
        p = self._U_singles(params=params, idx=p)
        # U_MES(Λ_MES)
        p = self._U_MES(params=params, idx=p)
        # U_F,in(Θ_F,in)
        p = self._U_F_in(params=params, idx=p)
        # U_FP,in(ω_in)
        p = self._U_FP_in(params=params, idx=p)
        # U_SA-FLR2^(1)(ϑ_{r1})
        p = self._U_SA_FLR2(params=params, idx=p, depth_r=self.r1)
        # U_EXJX^core(θ_echo, γ_echo)
        p = self._U_EXJX_core(params=params, idx=p)
        # U_F,out^\dagger(Θ_F,out)
        p = self._U_F_out_dagger(params=params, idx=p)
        # U_FP,out^\dagger(ω_out)
        p = self._U_FP_out_dagger(params=params, idx=p)
        # U_SA-FLR2^(2)(κ_{r2})
        p = self._U_SA_FLR2(params=params, idx=p, depth_r=self.r2)
        # U_gem^(2)(Ξ_2)
        p = self._U_gem(params=params, idx=p)
        # U_pair_loc^pruned(Θ_loc)
        p = self._U_pair_loc_pruned(params=params, idx=p)
        # U_XJX^late
        _ = self._U_XJX_late(params=params, idx=p)
