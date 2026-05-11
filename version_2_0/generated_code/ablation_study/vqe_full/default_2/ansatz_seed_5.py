from typing import List, Tuple, Set, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SBJHEA(BaseVQEAnsatz):
    """Symmetric Backflow-Jastrow Hardware-Efficient Ansatz (SBJ-HEA).

    Implements per-block U_block = U_mix(Φ) · U_JZ(Γ) · U_mix(Φ)† with B independent blocks.
    - U_mix(Φ): particle-number-conserving SingleExcitation gates on a sparse, symmetry-aware
      connectivity graph composed of (i) short-range pairs up to mixer_span and (ii) a small
      set of occupied–virtual hot edges.
    - U_JZ(Γ): Jastrow ZZ phases on a sparse interaction graph G_J with ~c edges per qubit,
      pruned by a relative threshold τ_J.

    The HF state is used as reference. All parameters are real angles, independent of qubit count.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        B (int, optional): number of SBJ-HEA blocks. Default: 2
        mixer_span (int, optional): include distances r = 1..mixer_span in the mixer. Default: 2
        c (int, optional): target number of JZ edges per qubit before deduplication/pruning. Default: 2
        tau_J (float, optional): relative pruning threshold for JZ weights in [0,1]. Default: 0.005
        ov_extra (int, optional): number of occupied–virtual hot edges per occupied orbital. Default: 2
        layout (str, optional): spin layout, "interleaved" or "grouped". Default: "interleaved"
        conserve_spin (bool, optional): restrict mixer to same-spin pairs to preserve S_z. Default: True
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        mixer_span: int = 2,
        c: int = 2,
        tau_J: float = 0.005,
        ov_extra: int = 2,
        layout: str = "interleaved",
        conserve_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes and HF occupation
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_occ = self.hamiltonian.get_active_electrons()
        if not isinstance(n_occ, int) or n_occ <= 0:
            n_occ = self.hamiltonian.get_electrons()
            if not isinstance(n_occ, int) or n_occ <= 0:
                n_occ = min(self.n_qubits // 2, self.n_qubits)
        self.n_occ: int = max(0, min(n_occ, self.n_qubits))

        # Hyperparameters
        self.B: int = max(1, int(B))
        self.mixer_span: int = max(1, int(mixer_span))
        self.c: int = max(1, int(c))
        self.tau_J: float = float(max(0.0, min(1.0, tau_J)))
        self.ov_extra: int = max(0, int(ov_extra))
        self.layout: str = (layout or "interleaved").lower()
        if self.layout not in ("interleaved", "grouped"):
            self.layout = "interleaved"
        self.conserve_spin: bool = bool(conserve_spin)

        # Build mixer and JZ graphs
        self._build_mixer_graph()
        self._build_jz_graph()

        # Parameter counts per block
        self._n_mix_params_per_block: int = len(self.mix_order)
        self._n_jz_params_per_block: int = len(self.jz_edges)
        self.n_params: int = self.B * (self._n_mix_params_per_block + self._n_jz_params_per_block)

    # -------- Utilities: layout and HF --------
    def _prepare_hf(self) -> None:
        if self.n_qubits == 0:
            return
        occ_bits = [1 if i < self.n_occ else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

    def _spin_group(self, p: int) -> int:
        if self.layout == "interleaved":
            return p % 2  # 0: alpha, 1: beta
        half = self.n_qubits // 2
        return 0 if p < half else 1

    def _same_spin(self, i: int, j: int) -> bool:
        return self._spin_group(i) == self._spin_group(j)

    # -------- Mixer graph construction --------
    def _build_mixer_graph(self) -> None:
        N = self.n_qubits
        # Distance-based edges up to mixer_span with optional spin constraint
        dist_edges: Set[Tuple[int, int]] = set()
        for r in range(1, min(self.mixer_span, max(0, N - 1)) + 1):
            for i in range(0, max(0, N - r)):
                j = i + r
                if self.conserve_spin and not self._same_spin(i, j):
                    continue
                e = (i, j)
                dist_edges.add(e)

        # Occupied–virtual hot edges (nearest virtuals per occupied)
        ov_edges: Set[Tuple[int, int]] = set()
        if N >= 2 and self.n_occ > 0 and self.n_occ < N and self.ov_extra > 0:
            for o in range(self.n_occ):
                candidates: List[int] = []
                # prefer virtuals close in index, honoring spin if requested
                for v in range(self.n_occ, N):
                    if self.conserve_spin and not self._same_spin(o, v):
                        continue
                    candidates.append(v)
                # sort by proximity
                candidates.sort(key=lambda v: (abs(v - o), v))
                added = 0
                for v in candidates:
                    e = (o, v) if o < v else (v, o)
                    if e in dist_edges or e in ov_edges:
                        continue
                    ov_edges.add(e)
                    added += 1
                    if added >= self.ov_extra:
                        break

        # Build the exact application order for the mixer
        # 1) distance layers r=1..mixer_span with two parity sublayers
        mix_order: List[Tuple[int, int]] = []
        for r in range(1, min(self.mixer_span, max(0, N - 1)) + 1):
            for parity in (0, 1):
                for i in range(0, max(0, N - r)):
                    j = i + r
                    if (i, j) in dist_edges and (i % 2) == parity:
                        mix_order.append((i, j))
        # 2) OV edges appended in a deterministic order
        mix_order += sorted(list(ov_edges), key=lambda e: (e[0], e[1]))

        self.dist_edges: List[Tuple[int, int]] = sorted(list(dist_edges), key=lambda e: (abs(e[1] - e[0]), e[0], e[1]))
        self.ov_edges: List[Tuple[int, int]] = sorted(list(ov_edges), key=lambda e: (e[0], e[1]))
        self.mix_order: List[Tuple[int, int]] = mix_order

    # -------- Jastrow graph construction --------
    def _pair_weight(self, p: int, q: int) -> float:
        d = abs(q - p)
        if d == 0:
            return 0.0
        base = 1.0 / float(d)
        boost = 1.0
        if self.layout == "interleaved":
            # same spatial orbital pair (alpha-beta)
            if min(p, q) % 2 == 0 and max(p, q) == min(p, q) + 1:
                boost *= 3.0
        else:
            half = max(1, self.n_qubits // 2)
            # cross-spin same spatial index approximation
            if (p < half and q == p + half) or (q < half and p == q + half):
                boost *= 3.0
        # mild same-spin proximity boost
        if self._same_spin(p, q):
            boost *= 1.2
        return base * boost

    def _build_jz_graph(self) -> None:
        N = self.n_qubits
        if N <= 1:
            self.jz_edges = []
            return
        edge_w: Dict[Tuple[int, int], float] = {}
        # For each node, keep top-c neighbors by heuristic weight
        for p in range(N):
            candidates: List[Tuple[float, int]] = []
            for q in range(N):
                if q == p:
                    continue
                w = self._pair_weight(p, q)
                if w > 0.0:
                    candidates.append((w, q))
            candidates.sort(key=lambda t: (-t[0], t[1]))
            for _, q in candidates[: self.c]:
                e = (p, q) if p < q else (q, p)
                edge_w[e] = max(edge_w.get(e, 0.0), self._pair_weight(p, q))

        if not edge_w:
            self.jz_edges = []
            return

        max_w = max(edge_w.values())
        thr = self.tau_J * max_w if max_w > 0 else 0.0
        kept = [(e, w) for e, w in edge_w.items() if w >= thr]
        if not kept:
            kept = sorted(edge_w.items(), key=lambda x: (-x[1], x[0][0], x[0][1]))[: max(1, N - 1)]
        kept.sort(key=lambda ew: (-ew[1], ew[0][0], ew[0][1]))
        self.jz_edges: List[Tuple[int, int]] = [e for e, _ in kept]

    # -------- Primitive gates --------
    def _exchange_gate(self, i: int, j: int, angle: float) -> None:
        # Number-conserving two-qubit mixer via SingleExcitation
        qml.SingleExcitation(phi=angle, wires=[i, j])

    def _apply_u_mix(self, phis: List[float]) -> None:
        # Apply mixer gates in the precomputed deterministic order
        for idx, (i, j) in enumerate(self.mix_order):
            # Use a symmetric scaling to start near identity: hardware/optimizer can scale up
            # Actual initialization of phis is external; here we just apply angles as given
            qml.SingleExcitation(phi=phis[idx], wires=[i, j])

    def _apply_u_jz(self, gammas: List[float]) -> None:
        for k, (p, q) in enumerate(self.jz_edges):
            qml.IsingZZ(phi=2.0 * gammas[k], wires=[p, q])

    # -------- Circuit --------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SBJ-HEA circuit.

        Parameter layout per block b = 0..B-1:
            - First: len(mix_order) mixer angles Φ_b in the fixed order self.mix_order
            - Then: len(jz_edges) Jastrow angles Γ_b in the fixed order self.jz_edges
        The trailing U_mix is applied as the exact adjoint of the leading mixer within the block.
        """
        self._prepare_hf()

        if self.n_params == 0:
            return

        offset = 0
        for _ in range(self.B):
            # Mixer forward
            if self._n_mix_params_per_block > 0:
                phis = [params[offset + j] for j in range(self._n_mix_params_per_block)]
                self._apply_u_mix(phis=phis)
            offset += self._n_mix_params_per_block

            # Jastrow ZZ
            if self._n_jz_params_per_block > 0:
                gammas = [params[offset + k] for k in range(self._n_jz_params_per_block)]
                self._apply_u_jz(gammas=gammas)
            offset += self._n_jz_params_per_block

            # Mixer adjoint (exact inverse of the forward layer)
            if self._n_mix_params_per_block > 0:
                def _mix_forward_again() -> None:
                    self._apply_u_mix(phis=phis)

                qml.adjoint(fn=_mix_forward_again)()
        # No measurements here
