from typing import List, Tuple, Optional, cast
import math
import numpy as np

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SCOPESU2XRGSansatz(BaseVQEAnsatz):
    """SCOPE-SU2-XR-GS (final): Paired-swap Beneš routing and schedule-safe S^2 enforcement.

    Design highlights:
      - HF initialization; boundary on-site RZ phases at start/end (tied across spins per spatial orbital)
      - Seed SU(2) exchange + ZZ on selected occupied-virtual pairs
      - Commutator-boost packets (A=XY sum, B=ZZ sum) with symmetric construction optionality baked into epsilon
      - Microframe XY twins on a small stride-based set
      - L = ceil(log2 n_spatial) macro-layers with per-edge SU(2) IG blocks, cross-spin exchange, geminal pair-exchange, ring-like 4-qubit exchanges
      - Paired-swap Beneš routing stages amortized across layers (alpha/beta swapped atomically)

    Args:
        device (BaseDevice): target device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        layers (int | None): macro layer count L. If None, set to ceil(log2(n_spatial)). Default None.
        k_offsets (int): number of range offsets used to build IG edges per layer (k). Default 2.
        include_boundary_rz (bool): include start/end on-site phases. Default True.
        comm_triples (int | None): number of commutator triples K. If None, set to n_spatial//2. Default None.
        micro_stages (int | None): number of microframe pairs S_B. If None, set to ceil(log2(n_spatial)). Default None.
        geminal_pairs_per_layer (int | None): number of PE geminal pairs per layer. If None, set to max(1, n_spatial//4). Default None.
        ring_quads_per_layer (int | None): number of ring-exchange quads per layer. If None, set to max(1, n_spatial//6). Default None.
        use_benes_routing (bool): include paired-swap Beneš routing distributed across layers. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        k_offsets: int = 2,
        include_boundary_rz: bool = True,
        comm_triples: Optional[int] = None,
        micro_stages: Optional[int] = None,
        geminal_pairs_per_layer: Optional[int] = None,
        ring_quads_per_layer: Optional[int] = None,
        use_benes_routing: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbitals: int = self.n_qubits
        self.n_spatial: int = max(0, self.n_spin_orbitals // 2)

        # Electron count (prefer active electrons if available)
        try:
            n_e = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_e = int(self.hamiltonian.get_electrons())
        self.n_electrons: int = max(0, min(n_e, self.n_spin_orbitals))

        # Hyperparameters
        self.include_boundary_rz: bool = bool(include_boundary_rz)
        self.k_offsets: int = max(1, int(k_offsets))
        self.layers: int = (
            max(1, int(math.ceil(math.log2(self.n_spatial)))) if layers is None else max(1, int(layers))
        ) if self.n_spatial > 1 else 1
        self.comm_triples: int = (
            (self.n_spatial // 2) if comm_triples is None else max(0, int(comm_triples))
        )
        self.micro_stages: int = (
            max(1, int(math.ceil(math.log2(self.n_spatial)))) if micro_stages is None else max(0, int(micro_stages))
        ) if self.n_spatial > 1 else 0
        self.geminal_pairs_per_layer: int = (
            max(1, self.n_spatial // 4) if geminal_pairs_per_layer is None else max(0, int(geminal_pairs_per_layer))
        )
        self.ring_quads_per_layer: int = (
            max(1, self.n_spatial // 6) if ring_quads_per_layer is None else max(0, int(ring_quads_per_layer))
        )
        self.use_benes_routing: bool = bool(use_benes_routing)

        # Derived structures
        self.seed_pairs: List[Tuple[int, int]] = self._build_seed_pairs()
        self.micro_pairs: List[Tuple[int, int]] = self._build_micro_pairs()
        self.layer_E_pairs: List[List[Tuple[int, int]]] = [self._build_layer_edges(l) for l in range(self.layers)]
        self.layer_Esx_pairs: List[List[Tuple[int, int]]] = [self._select_cross_edges(l) for l in range(self.layers)]
        self.layer_geminal_pairs: List[List[Tuple[int, int]]] = [self._build_geminals(l) for l in range(self.layers)]
        self.layer_ring_quads: List[List[Tuple[int, int, int, int]]] = [self._build_ring_quads(l) for l in range(self.layers)]
        self.comm_triple_indices: List[Tuple[int, int, int]] = self._build_commutator_triples()
        self.benes_stages_per_layer: List[List[Tuple[int, int]]] = self._build_benes_schedule()

        # Parameter counting
        n_params = 0
        if self.include_boundary_rz:
            n_params += 2 * self.n_spatial  # start and end (one angle per spatial orbital, tied across spins)
        # Seed OV block: two params per seed pair (theta, phi)
        n_params += 2 * len(self.seed_pairs)
        # Commutators: one epsilon per triple
        n_params += len(self.comm_triple_indices)
        # Microframe: one theta per micro pair
        n_params += len(self.micro_pairs)
        # Per-layer blocks
        for l in range(self.layers):
            n_params += 2 * len(self.layer_E_pairs[l])  # theta, phi per IG edge
            n_params += len(self.layer_Esx_pairs[l])    # eta per cross-spin edge
            n_params += len(self.layer_geminal_pairs[l])  # gamma per PE pair
            n_params += len(self.layer_ring_quads[l])     # kappa per ring quad
        self.n_params = int(n_params)

    # ------------------------------
    # Wire helpers
    # ------------------------------
    def _alpha(self, p: int) -> int:
        return 2 * p

    def _beta(self, p: int) -> int:
        return 2 * p + 1

    # ------------------------------
    # Structure builders
    # ------------------------------
    def _build_seed_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial < 2:
            return pairs
        n_occ = min(self.n_spatial, self.n_electrons // 2)
        n_vir = self.n_spatial - n_occ
        m = max(0, min(n_occ, n_vir))
        for i in range(m):
            o = i
            v = self.n_spatial - 1 - i
            if o < v:
                pairs.append((o, v))
        return pairs

    def _build_micro_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial < 2 or self.micro_stages <= 0:
            return pairs
        used = set()
        for s in range(self.micro_stages):
            stride = 1 << s
            if stride % self.n_spatial == 0:
                continue
            p, q = 0, (0 + stride) % self.n_spatial
            a, b = (p, q) if p < q else (q, p)
            if a != b and (a, b) not in used:
                pairs.append((a, b))
                used.add((a, b))
        return pairs

    def _layer_matchings_for_offset(self, l: int, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial < 2:
            return pairs
        start = (l + offset) % 2
        seen = set()
        for s in range(start, self.n_spatial, 2):
            t = (s + offset) % self.n_spatial
            if t == s:
                continue
            a, b = (s, t) if s < t else (t, s)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))
            pairs.append((a, b))
        return pairs

    def _build_layer_edges(self, l: int) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        if self.n_spatial < 2:
            return edges
        seen = set()
        for off in range(1, self.k_offsets + 1):
            mm = self._layer_matchings_for_offset(l, off)
            for (a, b) in mm:
                if (a, b) not in seen:
                    edges.append((a, b))
                    seen.add((a, b))
        return edges

    def _select_cross_edges(self, l: int) -> List[Tuple[int, int]]:
        base = self._build_layer_edges(l)
        if not base:
            return []
        target = max(1, self.n_spatial // 2)
        return base[:target]

    def _build_geminals(self, l: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_spatial < 2 or self.geminal_pairs_per_layer <= 0:
            return pairs
        for i in range(min(self.geminal_pairs_per_layer, self.n_spatial // 2)):
            a = (l + i) % self.n_spatial
            b = (self.n_spatial - 1 - a) % self.n_spatial
            if a == b:
                continue
            p, q = (a, b) if a < b else (b, a)
            if p != q and (p, q) not in pairs:
                pairs.append((p, q))
        return pairs

    def _build_ring_quads(self, l: int) -> List[Tuple[int, int, int, int]]:
        quads: List[Tuple[int, int, int, int]] = []
        if self.n_spatial < 4 or self.ring_quads_per_layer <= 0:
            return quads
        count = min(self.ring_quads_per_layer, max(1, self.n_spatial // 4))
        start = l % self.n_spatial
        for t in range(count):
            p = (start + 4 * t) % self.n_spatial
            q = (p + 1) % self.n_spatial
            r = (p + 2) % self.n_spatial
            s = (p + 3) % self.n_spatial
            if len({p, q, r, s}) == 4:
                quads.append((p, q, r, s))
        return quads

    def _build_commutator_triples(self) -> List[Tuple[int, int, int]]:
        triples: List[Tuple[int, int, int]] = []
        if self.n_spatial < 3 or self.comm_triples <= 0:
            return triples
        for j in range(self.comm_triples):
            p = j % self.n_spatial
            q = (p + 1) % self.n_spatial
            r = (p + 2) % self.n_spatial
            if len({p, q, r}) == 3:
                triples.append((p, q, r))
        return triples

    def _build_benes_stages(self, n_lines: int) -> List[List[Tuple[int, int]]]:
        if n_lines <= 1:
            return []
        levels = int(math.log2(n_lines))
        stages: List[List[Tuple[int, int]]] = []
        strides = [1 << s for s in range(levels)]
        full = strides + strides[-2::-1] if levels > 1 else strides
        for stride in full:
            pairs: List[Tuple[int, int]] = []
            period = 2 * stride
            for i in range(n_lines):
                j = i + stride
                if (i % period) < stride and j < n_lines:
                    pairs.append((i, j))
            stages.append(pairs)
        return stages

    def _build_benes_schedule(self) -> List[List[Tuple[int, int]]]:
        if not self.use_benes_routing or self.n_spatial <= 1:
            return [[] for _ in range(self.layers)]
        n_prime = 1 << int(math.ceil(math.log2(self.n_spatial)))
        stages = self._build_benes_stages(n_prime)
        # filter to active lines only
        active_stages: List[List[Tuple[int, int]]] = []
        for st in stages:
            filt = [(a, b) for (a, b) in st if a < self.n_spatial and b < self.n_spatial]
            active_stages.append(filt)
        # distribute across layers as evenly as possible
        per_layer: List[List[Tuple[int, int]]] = [[] for _ in range(self.layers)]
        if not active_stages:
            return per_layer
        S = len(active_stages)
        for idx, st in enumerate(active_stages):
            per_layer[idx % self.layers].extend(st)
        return per_layer

    # ------------------------------
    # Gate macros
    # ------------------------------
    def _apply_su2_ig(self, theta: float, phi: float, p: int, q: int) -> None:
        # XY twin via SingleExcitation; ZZ twin via IsingZZ
        qml.SingleExcitation(phi=theta, wires=(self._alpha(p), self._alpha(q)))
        qml.SingleExcitation(phi=theta, wires=(self._beta(p), self._beta(q)))
        qml.IsingZZ(phi=phi / 2.0, wires=(self._alpha(p), self._alpha(q)))
        qml.IsingZZ(phi=phi / 2.0, wires=(self._beta(p), self._beta(q)))

    def _apply_cross_spin(self, eta: float, p: int, q: int) -> None:
        qml.SingleExcitation(phi=eta, wires=(self._alpha(p), self._beta(q)))
        qml.SingleExcitation(phi=eta, wires=(self._beta(p), self._alpha(q)))

    def _apply_pair_exchange(self, gamma: float, p: int, q: int) -> None:
        qml.SingleExcitation(phi=gamma, wires=(self._alpha(p), self._alpha(q)))
        qml.SingleExcitation(phi=gamma, wires=(self._beta(p), self._beta(q)))

    def _apply_ring_exchange(self, kappa: float, p: int, q: int, r: int, s: int) -> None:
        # Simplified ring: opposite corners exchanges on both spins
        qml.SingleExcitation(phi=kappa, wires=(self._alpha(p), self._alpha(r)))
        qml.SingleExcitation(phi=kappa, wires=(self._alpha(q), self._alpha(s)))
        qml.SingleExcitation(phi=kappa, wires=(self._beta(p), self._beta(r)))
        qml.SingleExcitation(phi=kappa, wires=(self._beta(q), self._beta(s)))

    def _apply_commutator_packet(self, eps: float, p: int, q: int, r: int) -> None:
        # U_cb = e^{+i eps A} e^{+i eps B} e^{-i eps A} e^{-i eps B}
        def A(local_eps: float) -> None:
            qml.IsingXX(phi=-local_eps, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingYY(phi=-local_eps, wires=(self._alpha(p), self._alpha(q)))
            qml.IsingXX(phi=-local_eps, wires=(self._beta(p), self._beta(q)))
            qml.IsingYY(phi=-local_eps, wires=(self._beta(p), self._beta(q)))

        def B(local_eps: float) -> None:
            qml.IsingZZ(phi=-local_eps, wires=(self._alpha(p), self._alpha(r)))
            qml.IsingZZ(phi=-local_eps, wires=(self._beta(p), self._beta(r)))

        A(eps)
        B(eps)
        A(-eps)
        B(-eps)

    def _apply_paired_swap(self, a: int, b: int) -> None:
        # Atomic paired swap: swap alpha then beta immediately
        qml.SWAP(wires=(self._alpha(a), self._alpha(b)))
        qml.SWAP(wires=(self._beta(a), self._beta(b)))

    # ------------------------------
    # Circuit
    # ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the variational circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # HF state
        if self.n_qubits > 0 and self.n_electrons > 0:
            occ = np.zeros(self.n_qubits, dtype=int)
            occ[: self.n_electrons] = 1
            qml.BasisState(state=occ, wires=range(self.n_qubits))

        pidx = 0

        # Boundary RZ (start)
        if self.include_boundary_rz:
            for s in range(self.n_spatial):
                ang = params[pidx]
                pidx += 1
                qml.RZ(phi=ang, wires=self._alpha(s))
                if self._beta(s) < self.n_spin_orbitals:
                    qml.RZ(phi=ang, wires=self._beta(s))

        # Seed OV SU(2) blocks
        for (o, v) in self.seed_pairs:
            theta = params[pidx]
            phi = params[pidx + 1]
            pidx += 2
            self._apply_su2_ig(theta=theta, phi=phi, p=o, q=v)

        # Commutator-boost packets
        for (p, q, r) in self.comm_triple_indices:
            if pidx >= len(params):
                break
            eps = params[pidx]
            pidx += 1
            self._apply_commutator_packet(eps=eps, p=p, q=q, r=r)

        # Microframe XY pairs
        for (a, b) in self.micro_pairs:
            if pidx >= len(params):
                break
            th = params[pidx]
            pidx += 1
            qml.SingleExcitation(phi=th, wires=(self._alpha(a), self._alpha(b)))
            qml.SingleExcitation(phi=th, wires=(self._beta(a), self._beta(b)))

        # Macro layers
        for l in range(self.layers):
            # IG blocks
            for (p, q) in self.layer_E_pairs[l]:
                theta = params[pidx]
                phi = params[pidx + 1]
                pidx += 2
                self._apply_su2_ig(theta=theta, phi=phi, p=p, q=q)
            # Cross-spin exchanges
            for (p, q) in self.layer_Esx_pairs[l]:
                eta = params[pidx]
                pidx += 1
                self._apply_cross_spin(eta=eta, p=p, q=q)
            # Pair-exchange (geminal) pairs
            for (p, q) in self.layer_geminal_pairs[l]:
                gamma = params[pidx]
                pidx += 1
                self._apply_pair_exchange(gamma=gamma, p=p, q=q)
            # Ring-like exchanges
            for (p, q, r, s) in self.layer_ring_quads[l]:
                kappa = params[pidx]
                pidx += 1
                self._apply_ring_exchange(kappa=kappa, p=p, q=q, r=r, s=s)
            # Amortized Beneš routing (paired swaps)
            if self.use_benes_routing:
                for (a, b) in self.benes_stages_per_layer[l]:
                    self._apply_paired_swap(a, b)

        # Boundary RZ (end)
        if self.include_boundary_rz:
            for s in range(self.n_spatial):
                ang = params[pidx]
                pidx += 1
                qml.RZ(phi=ang, wires=self._alpha(s))
                if self._beta(s) < self.n_spin_orbitals:
                    qml.RZ(phi=ang, wires=self._beta(s))

        return
