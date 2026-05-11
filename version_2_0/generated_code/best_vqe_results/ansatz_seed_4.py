from typing import cast, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class CBQAOANC(BaseVQEAnsatz):
    """Commuting-Block QAOA with Number-Conserving Mixer (CB-QAOA-NC).

    A shallow QAOA-like ansatz alternating exponentials of (heuristically) commuting
    Hamiltonian-inspired blocks with a number-conserving XY mixer built on sparsified
    occupied–virtual edges. Blocks use shared angles per layer; the mixer has one angle
    per layer. The construction is independent of device size and derives structure
    from electron and orbital counts only via allowed MolecularHamiltonian methods.

    Args:
        device (BaseDevice): target quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): depth p. Defaults to 2.
        blocks (Optional[int], optional): number of commuting blocks M to use (<=4).
            If None, select automatically up to 4 among {Z, ZZ, XY-even, XY-odd}
            based on availability. Defaults to None.
        s (int, optional): mixer sparsity; top-s virtuals per occupied (per spin).
            Defaults to 3.
        small_angle (float, optional): nominal small-angle scale for initializers.
            Defaults to 0.05.

    Notes:
        - Parameter order per layer: [gammas for each active block in order, then beta].
        - Blocks order: ["Z", "ZZ", "XY1", "XY2"], truncated to requested count and
          to non-empty sets.
        - XY blocks are disjoint matchings; ZZ and Z blocks commute exactly.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        blocks: Optional[int] = None,
        s: int = 3,
        small_angle: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes and electron configuration
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        N = self.n_qubits
        n_elec_active = int(self.hamiltonian.get_active_electrons())
        n_elec_full = int(self.hamiltonian.get_electrons())
        n_elec = n_elec_active if n_elec_active > 0 else n_elec_full
        n_spatial = max(1, N // 2)

        n_alpha = min(n_spatial, (n_elec + 1) // 2)
        n_beta = min(n_spatial, n_elec - n_alpha)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.s: int = max(1, int(s))
        self.small_angle: float = float(small_angle)

        # HF reference state |Phi_HF>
        self.hf_state = self._build_hf_state(N=N, n_spatial=n_spatial, n_alpha=n_alpha, n_beta=n_beta)

        # Spin-partitioned occupied/virtual wires
        alpha_occ = list(range(0, max(0, n_alpha)))
        alpha_vir = list(range(max(0, n_alpha), n_spatial))
        beta_occ = list(range(n_spatial, n_spatial + max(0, n_beta)))
        beta_vir = list(range(n_spatial + max(0, n_beta), N))

        # Build Z one-body block weights
        self.z_weights: Dict[int, float] = self._build_z_block_weights(
            N=N, n_spatial=n_spatial, alpha_occ=alpha_occ, beta_occ=beta_occ
        )

        # Build ZZ (diagonal Coulomb-like) block pairs
        self.zz_pairs: List[Tuple[int, int, float]] = self._build_zz_block_pairs(
            N=N, n_spatial=n_spatial
        )

        # Build occ-vir candidate edges and their weights (same-spin)
        candidates_xy: List[Tuple[int, int, float]] = self._build_xy_candidates(
            n_spatial=n_spatial,
            alpha_occ=alpha_occ,
            alpha_vir=alpha_vir,
            beta_occ=beta_occ,
            beta_vir=beta_vir,
        )

        # Construct two disjoint XY matchings (even/odd)
        self.xy1_pairs, remaining_edges = self._greedy_matching(candidates_xy)
        self.xy2_pairs, _ = self._greedy_matching(remaining_edges)

        # Normalize weights within each XY block
        self.xy1_pairs = self._normalize_pair_weights(self.xy1_pairs)
        self.xy2_pairs = self._normalize_pair_weights(self.xy2_pairs)

        # Mixer edges E: top-s per occupied (per spin), with normalized weights
        self.mixer_edges, self.mixer_w = self._build_mixer_edges(
            n_spatial=n_spatial,
            alpha_occ=alpha_occ,
            alpha_vir=alpha_vir,
            beta_occ=beta_occ,
            beta_vir=beta_vir,
            s=self.s,
        )

        # Determine active blocks and ordering
        ordered = [
            ("Z", len(self.z_weights) > 0),
            ("ZZ", len(self.zz_pairs) > 0),
            ("XY1", len(self.xy1_pairs) > 0),
            ("XY2", len(self.xy2_pairs) > 0),
        ]
        auto_blocks = [name for name, ok in ordered if ok]
        if blocks is None:
            self.block_types: List[str] = auto_blocks[:4]
        else:
            b = max(0, min(int(blocks), 4))
            self.block_types = auto_blocks[:b] if b > 0 else []
        # Ensure at least one block exists; if none, include Z as no-op placeholder
        if len(self.block_types) == 0 and len(self.z_weights) > 0:
            self.block_types = ["Z"]
        self.M_active: int = len(self.block_types)

        # Total trainable parameters: per layer M_active block angles + 1 mixer angle
        self.n_params = int(self.layers * (self.M_active + 1))

    def _build_hf_state(self, N: int, n_spatial: int, n_alpha: int, n_beta: int):
        bits = [0] * N
        for i in range(min(n_alpha, n_spatial)):
            bits[i] = 1
        for j in range(min(n_beta, n_spatial)):
            w = n_spatial + j
            if w < N:
                bits[w] = 1
        return qml.numpy.array(bits, dtype=int)

    def _z_pos_weight(self, idx: int, n_spatial: int) -> float:
        # Prefer boundary orbitals slightly (heuristic)
        sp = idx if idx < n_spatial else idx - n_spatial
        edge = min(sp + 1, n_spatial - sp)
        return 1.0 + 0.05 * float(edge == 1)

    def _build_z_block_weights(
        self, N: int, n_spatial: int, alpha_occ: Sequence[int], beta_occ: Sequence[int]
    ) -> Dict[int, float]:
        # One-body Z block: larger magnitude on occupied orbitals, smaller on virtuals
        occ_set = set(alpha_occ) | set(beta_occ)
        w: Dict[int, float] = {}
        for i in range(N):
            base = 1.0 if i in occ_set else 0.5
            w[i] = base * self._z_pos_weight(i, n_spatial)
        # Normalize sum |w| to 1 for stable scales
        ssum = float(sum(abs(v) for v in w.values()))
        if ssum > 0:
            for k in list(w.keys()):
                w[k] = w[k] / ssum
        return w

    def _build_zz_block_pairs(self, N: int, n_spatial: int) -> List[Tuple[int, int, float]]:
        # Coulomb-like diagonal pairs: same-spin near neighbors and on-site alpha-beta pairs
        pairs: List[Tuple[int, int, float]] = []
        sigma = max(1.0, n_spatial / 4.0)
        # same-spin near neighbors in spatial index
        for spin in [0, 1]:
            offset = 0 if spin == 0 else n_spatial
            for p in range(offset, min(offset + n_spatial, N) - 1):
                q = p + 1
                if q < N:
                    dist = 1
                    weight = float(np.exp(-dist / sigma) * 1.0)
                    pairs.append((p, q, weight))
        # alpha-beta on the same spatial orbital
        for s in range(min(n_spatial, N)):
            p = s
            q = s + n_spatial
            if q < N:
                weight = 0.8
                pairs.append((p, q, weight))
        # normalize weights
        ssum = float(sum(c for _, _, c in pairs))
        if ssum > 0:
            pairs = [(p, q, c / ssum) for (p, q, c) in pairs]
        return pairs

    def _pair_weight_xy(self, p: int, q: int, n_spatial: int) -> float:
        sp_p = p if p < n_spatial else p - n_spatial
        sp_q = q if q < n_spatial else q - n_spatial
        dist = abs(sp_p - sp_q)
        sigma = max(1.0, n_spatial / 4.0)
        base = np.exp(-dist / sigma)
        nn_boost = 1.2 if dist == 1 else 1.0
        edge_boost = 1.1 if (sp_p == 0 or sp_q == 0 or sp_p == n_spatial - 1 or sp_q == n_spatial - 1) else 1.0
        return float(base * nn_boost * edge_boost)

    def _build_xy_candidates(
        self,
        n_spatial: int,
        alpha_occ: Sequence[int],
        alpha_vir: Sequence[int],
        beta_occ: Sequence[int],
        beta_vir: Sequence[int],
    ) -> List[Tuple[int, int, float]]:
        cand: List[Tuple[int, int, float]] = []
        for p in alpha_occ:
            for q in alpha_vir:
                cand.append((p, q, self._pair_weight_xy(p, q, n_spatial)))
        for p in beta_occ:
            for q in beta_vir:
                cand.append((p, q, self._pair_weight_xy(p, q, n_spatial)))
        cand.sort(key=lambda t: t[2], reverse=True)
        return cand

    def _greedy_matching(
        self, edges_sorted: List[Tuple[int, int, float]]
    ) -> Tuple[List[Tuple[int, int, float]], List[Tuple[int, int, float]]]:
        used: set = set()
        matching: List[Tuple[int, int, float]] = []
        rest: List[Tuple[int, int, float]] = []
        for p, q, w in edges_sorted:
            if (p not in used) and (q not in used):
                matching.append((p, q, w))
                used.add(p)
                used.add(q)
            else:
                rest.append((p, q, w))
        return matching, rest

    def _normalize_pair_weights(self, pairs: List[Tuple[int, int, float]]) -> List[Tuple[int, int, float]]:
        ssum = float(sum(w for _, _, w in pairs))
        if ssum > 0:
            return [(p, q, w / ssum) for (p, q, w) in pairs]
        return pairs

    def _build_mixer_edges(
        self,
        n_spatial: int,
        alpha_occ: Sequence[int],
        alpha_vir: Sequence[int],
        beta_occ: Sequence[int],
        beta_vir: Sequence[int],
        s: int,
    ) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        edges: List[Tuple[int, int]] = []
        weights: Dict[Tuple[int, int], float] = {}
        def add_top_s(occ: Sequence[int], vir: Sequence[int]):
            for p in occ:
                scored = [(q, self._pair_weight_xy(p, q, n_spatial)) for q in vir]
                scored.sort(key=lambda x: x[1], reverse=True)
                take = scored[: min(s, len(scored))]
                for q, w in take:
                    e = (p, q)
                    edges.append(e)
                    weights[e] = float(w)
        add_top_s(alpha_occ, alpha_vir)
        add_top_s(beta_occ, beta_vir)
        ssum = float(sum(weights.values()))
        if ssum > 0:
            for k in list(weights.keys()):
                weights[k] = weights[k] / ssum
        else:
            # fallback uniform
            if len(edges) > 0:
                uni = 1.0 / float(len(edges))
                for e in edges:
                    weights[e] = uni
        return edges, weights

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the CB-QAOA-NC ansatz circuit.

        Per-layer parameter layout: [gamma_m for m in active blocks order, beta].
        Blocks order stored in self.block_types.
        """
        N = self.n_qubits
        qml.BasisState(state=self.hf_state, wires=list(range(N)))

        idx = 0
        for _ in range(self.layers):
            # Collect layer parameters for blocks
            gammas: Dict[str, float] = {}
            for bname in self.block_types:
                gammas[bname] = params[idx]
                idx += 1
            beta = params[idx]
            idx += 1

            # Apply blocks in fixed order
            for bname in self.block_types:
                g = gammas[bname]
                if bname == "Z":
                    for i, w in self.z_weights.items():
                        # exp(-i g w Z) == RZ(2 g w)
                        qml.RZ(phi=2.0 * g * w, wires=i)
                elif bname == "ZZ":
                    for (p, q, w) in self.zz_pairs:
                        # IsingZZ(phi) = exp(i * phi/2 ZZ); want exp(-i g w ZZ)
                        qml.IsingZZ(phi=-2.0 * g * w, wires=[p, q])
                elif bname == "XY1":
                    for (p, q, w) in self.xy1_pairs:
                        # IsingXY(phi) = exp(i * phi/4 (XX+YY)); want exp(-i g w (XX+YY)/2)
                        qml.IsingXY(phi=-2.0 * g * w, wires=[p, q])
                elif bname == "XY2":
                    for (p, q, w) in self.xy2_pairs:
                        qml.IsingXY(phi=-2.0 * g * w, wires=[p, q])

            # Number-conserving mixer layer
            for (p, q) in self.mixer_edges:
                w = self.mixer_w[(p, q)]
                qml.IsingXY(phi=-2.0 * beta * w, wires=[p, q])
