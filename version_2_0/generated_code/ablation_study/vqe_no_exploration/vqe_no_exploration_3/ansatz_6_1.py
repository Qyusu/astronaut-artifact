from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SeedIPPEX2LogXYAnsatz(BaseVQEAnsatz):
    """Seeded Interleaved Pairing with Range-2 PEX and Log-Stride XY (Seed-IP-PEX2-LogXY)

    This implementation follows the idea: seed XY + seed PEX, interleaved macro-layers
    with stride-doubling XY, NN/NNN pair-exchange (PEX), spin-adapted orbital rotations (Givens),
    low-rank Jastrow compression, and a gated G2k micro-sandwich with conservative fallbacks.

    The ansatz adapts automatically to the number of qubits from the molecular Hamiltonian.

    Args:
        device: backend device (provided by framework)
        hamiltonian: MolecularHamiltonian
        layers (int): number of macro-layers L
        mu_topk (float): fraction to propose top-k spatial orbitals for G2k gating (0<mu<=1)
        k_max (int): hard cap on k in G2k selection
        tau_g2k (float): mean JW separation threshold for G2k gating
        g2k_block_size_max (int): max block size in block-diagonal fallback
        jastrow_rank (int): rank for global low-rank Jastrow compression per layer
        g2k_rank (int): rank for low-rank Jastrow inside G2k basis per layer
        degree_cap (int): per-vertex degree cap for budgeted scheduler
        jastrow_max_range (int): max |i-j| qubit distance considered for Jastrow candidacy
        jastrow_budget_frac (float): fraction of baseline cost allowed by scheduler for Jastrow
        alpha (float): base cost for adding an edge in scheduler
        beta (float): linear cost coefficient for distance in scheduler
        gamma (float): swap penalty coefficient in scheduler
        tie_early_layers (bool): tie parameters across the first `tied_layers` macro-layers for Givens/pairZ
        tied_layers (int): number of early layers to tie
        include_hex (bool): include the U_hex entangler layer
        include_pairz (bool): include U_pairZ (Z phases per spatial orbital)
        include_pex_nnn (bool): include range-2 PEX
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        mu_topk: float = 0.2,
        k_max: int = 16,
        tau_g2k: float = 2.0,
        g2k_block_size_max: int = 6,
        jastrow_rank: int = 4,
        g2k_rank: int = 4,
        degree_cap: int = 3,
        jastrow_max_range: int = 3,
        jastrow_budget_frac: float = 0.6,
        alpha: float = 1.0,
        beta: float = 1.0,
        gamma: float = 0.1,
        tie_early_layers: bool = True,
        tied_layers: int = 1,
        include_hex: bool = True,
        include_pairz: bool = True,
        include_pex_nnn: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_spin_orb: int = self.hamiltonian.get_active_spin_orbitals()
        # Fallbacks if active info not provided
        if self.n_spin_orb is None:
            self.n_spin_orb = self.n_qubits
        # Spatial orbitals count (assume interleaved spin ordering)
        self.n_spatial: int = max(self.n_spin_orb // 2, 0)

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.mu_topk = max(0.05, min(1.0, float(mu_topk)))
        self.k_max = max(2, int(k_max))
        self.tau_g2k = float(tau_g2k)
        self.g2k_block_size_max = max(2, int(g2k_block_size_max))
        self.jastrow_rank = max(1, int(jastrow_rank))
        self.g2k_rank = max(1, int(g2k_rank))
        self.degree_cap = max(1, int(degree_cap))
        self.jastrow_max_range = max(1, int(jastrow_max_range))
        self.jastrow_budget_frac = max(0.1, min(1.0, float(jastrow_budget_frac)))
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.tie_early_layers = bool(tie_early_layers)
        self.tied_layers = max(0, int(tied_layers)) if tie_early_layers else 0
        self.include_hex = bool(include_hex)
        self.include_pairz = bool(include_pairz)
        self.include_pex_nnn = bool(include_pex_nnn)

        # Precompute seed patterns
        self.log_strides: List[int] = []
        s = 1
        while s < self.n_qubits:
            self.log_strides.append(s)
            s *= 2
        # Seed XY uses one parameter per stride stage
        self.seed_xy_pairs: List[List[Tuple[int, int]]]= []
        for stride in self.log_strides:
            pairs: List[Tuple[int, int]] = []
            j = 0
            while j + stride < self.n_qubits:
                pairs.append((j, j + stride))
                j += 2 * stride
            self.seed_xy_pairs.append(pairs)

        # Spatial pairs (i -> wires [2i,2i+1])
        self.nn_spatial_pairs: List[Tuple[int, int]] = []
        self.nnn_spatial_pairs: List[Tuple[int, int]] = []
        for i in range(self.n_spatial - 1):
            self.nn_spatial_pairs.append((i, i + 1))
        for i in range(self.n_spatial - 2):
            self.nnn_spatial_pairs.append((i, i + 2))

        # Budgeted scheduler for Jastrow edges (global, reused for all layers)
        cand_edges: List[Tuple[int, int]] = []
        for i in range(self.n_qubits):
            for j in range(i + 1, min(self.n_qubits, i + 1 + self.jastrow_max_range)):
                cand_edges.append((i, j))
        # Define physical score as inverse of distance
        def score_phys(edge: Tuple[int, int]) -> float:
            i, j = edge
            d = abs(i - j)
            return 1.0 / (1.0 + float(d))
        def separation(edge: Tuple[int, int]) -> int:
            return abs(edge[0] - edge[1])
        # Baseline budget from all candidates
        total_cost = 0.0
        for e in cand_edges:
            S = separation(e)
            total_cost += self.alpha + self.beta * float(S)
        budget = self.jastrow_budget_frac * total_cost
        self.jastrow_edges: List[Tuple[int, int]] = self._budgeted_scheduler(
            candidates=cand_edges,
            score_fn=score_phys,
            sep_fn=lambda e: separation(e),
            budget=budget,
            degree_cap=self.degree_cap,
        )

        # G2k gating decision and block structure (identical across layers by default)
        self.g2k_blocks_spatial: List[List[int]] = self._plan_g2k_blocks()
        # Flatten per-block qubit wires for G2k subspaces
        self.g2k_blocks_qubits: List[List[int]] = []
        for block in self.g2k_blocks_spatial:
            wires: List[int] = []
            for si in block:
                q0 = 2 * si
                q1 = q0 + 1
                if q1 < self.n_qubits:
                    wires.extend([q0, q1])
            if len(wires) >= 2:
                self.g2k_blocks_qubits.append(wires)

        # Parameter index planning
        self._param_counter: int = 0
        def alloc(n: int) -> List[int]:
            idxs = list(range(self._param_counter, self._param_counter + n))
            self._param_counter += n
            return idxs

        # Seed parameters
        self.idx_seed_xy: List[int] = alloc(len(self.log_strides)) if len(self.log_strides) > 0 else []
        self.idx_seed_pex: Optional[int] = alloc(1)[0] if len(self.nn_spatial_pairs) > 0 else None

        # Per-layer parameter indices
        self.idx_givens: List[List[int]] = []  # per layer, length n_spatial-1 (or empty)
        self.idx_pairz: List[List[int]] = []   # per layer, length n_spatial (or empty)
        self.idx_beta_logxy: List[int] = []    # 1 per layer
        self.idx_jastrow_vecs: List[List[int]] = []  # per layer, r * n_qubits
        self.idx_pex_nn: List[Optional[int]] = []
        self.idx_pex_nnn: List[Optional[int]] = []
        self.idx_hex: List[Optional[int]] = []
        self.idx_u3: List[int] = []
        self.idx_g2k_vecs: List[List[int]] = []  # per layer, r_g2k * (sum over blocks of len(block_qubits))
        # shared tying pools
        shared_givens: Optional[List[int]] = None
        shared_pairz: Optional[List[int]] = None
        if self.tie_early_layers and self.tied_layers > 0:
            if self.n_spatial >= 2:
                shared_givens = alloc(self.n_spatial - 1)
            if self.include_pairz and self.n_spatial >= 1:
                shared_pairz = alloc(self.n_spatial)
        for ell in range(self.layers):
            # Givens (spin-adapted orbital rotations between adjacent spatial orbitals)
            if self.n_spatial >= 2:
                if shared_givens is not None and ell < self.tied_layers:
                    self.idx_givens.append(shared_givens)
                else:
                    self.idx_givens.append(alloc(self.n_spatial - 1))
            else:
                self.idx_givens.append([])
            # PairZ
            if self.include_pairz and self.n_spatial >= 1:
                if shared_pairz is not None and ell < self.tied_layers:
                    self.idx_pairz.append(shared_pairz)
                else:
                    self.idx_pairz.append(alloc(self.n_spatial))
            else:
                self.idx_pairz.append([])
            # Log-stride XY amplitude per layer
            self.idx_beta_logxy.append(alloc(1)[0])
            # Low-rank Jastrow (global) vectors per layer
            if self.n_qubits > 1 and self.jastrow_rank > 0:
                self.idx_jastrow_vecs.append(alloc(self.jastrow_rank * self.n_qubits))
            else:
                self.idx_jastrow_vecs.append([])
            # PEX (NN and NNN) tied per layer
            self.idx_pex_nn.append(alloc(1)[0] if len(self.nn_spatial_pairs) > 0 else None)
            self.idx_pex_nnn.append(alloc(1)[0] if (self.include_pex_nnn and len(self.nnn_spatial_pairs) > 0) else None)
            # Hex entangler tied per layer
            self.idx_hex.append(alloc(1)[0] if self.include_hex and self.n_qubits > 1 else None)
            # U3 3-local phased entangler tied per layer
            self.idx_u3.append(alloc(1)[0])
            # G2k low-rank Jastrow parameters per layer (across all blocks)
            total_subq = sum(len(bq) for bq in self.g2k_blocks_qubits)
            if total_subq > 1 and self.g2k_rank > 0:
                self.idx_g2k_vecs.append(alloc(self.g2k_rank * total_subq))
            else:
                self.idx_g2k_vecs.append([])

        self.n_params = self._param_counter  # total trainable parameters

    # -------------------------- helper planning utilities --------------------------
    def _budgeted_scheduler(
        self,
        candidates: List[Tuple[int, int]],
        score_fn,
        sep_fn,
        budget: float,
        degree_cap: int,
    ) -> List[Tuple[int, int]]:
        if len(candidates) == 0:
            return []
        items = []
        for e in candidates:
            S = float(sep_fn(e))
            score = float(score_fn(e))
            score_eff = score - self.gamma * max(0.0, S - 1.0)
            cost = self.alpha + self.beta * S
            density = score_eff / (cost + 1e-12)
            items.append((density, cost, e))
        items.sort(key=lambda x: x[0], reverse=True)
        selected: List[Tuple[int, int]] = []
        spent = 0.0
        deg: Dict[int, int] = {}
        for density, cost, e in items:
            if spent + cost > budget:
                continue
            u, v = e
            du = deg.get(u, 0)
            dv = deg.get(v, 0)
            if du >= degree_cap or dv >= degree_cap:
                continue
            selected.append(e)
            spent += cost
            deg[u] = du + 1
            deg[v] = dv + 1
        return selected

    def _plan_g2k_blocks(self) -> List[List[int]]:
        if self.n_spatial <= 1:
            return []
        k_prop = max(2, min(self.k_max, int(math.ceil(self.mu_topk * float(self.n_spatial)))))
        # Evenly spaced picks across chain (proxy for top-k by 1-RDM)
        step = max(1, self.n_spatial // k_prop)
        picks = list(range(0, self.n_spatial, step))[:k_prop]
        if len(picks) < 2:
            picks = list(range(min(2, self.n_spatial)))
        # Mean JW separation estimate among picked set
        def mean_sep(sp_idxs: List[int]) -> float:
            if len(sp_idxs) < 2:
                return 0.0
            acc = 0.0
            cnt = 0
            for i in range(len(sp_idxs)):
                for j in range(i + 1, len(sp_idxs)):
                    d_sp = abs(sp_idxs[i] - sp_idxs[j])
                    acc += 2.0 * float(d_sp)  # JW distance approx
                    cnt += 1
            return acc / max(1, cnt)
        ms = mean_sep(picks)
        # Gate by threshold; shrink k if needed
        if ms > self.tau_g2k and len(picks) > 2:
            scale = max(self.tau_g2k / (ms + 1e-9), 0.1)
            k_new = max(2, int(math.ceil(len(picks) * scale)))
            step = max(1, self.n_spatial // k_new)
            picks = list(range(0, self.n_spatial, step))[:k_new]
        # If still too delocalized, use block-diagonal fallback
        if mean_sep(picks) > self.tau_g2k:
            blocks: List[List[int]] = []
            b = min(self.g2k_block_size_max, max(2, int(self.tau_g2k)))
            start = 0
            while start < self.n_spatial:
                end = min(self.n_spatial, start + b)
                blocks.append(list(range(start, end)))
                start = end
            return blocks
        # else, single block over the selected set but expand to contiguous hull to preserve locality
        lo = min(picks)
        hi = max(picks)
        block = list(range(lo, min(self.n_spatial, hi + 1)))
        return [block]

    # --------------------------- quantum subroutines ---------------------------
    def _prepare_hf(self) -> None:
        ne = max(0, min(self.n_qubits, int(self.n_elec)))
        for w in range(ne):
            qml.PauliX(wires=w)

    def _apply_single_excitation_pairs(self, phi, pairs: List[Tuple[int, int]]) -> None:
        for (i, j) in pairs:
            if j < self.n_qubits:
                qml.SingleExcitation(phi=phi, wires=[i, j])

    def _apply_log_stride_xy(self, base_phi) -> None:
        for s, pairs in zip(self.log_strides, self.seed_xy_pairs):
            if len(pairs) == 0:
                continue
            # scale by stride to emulate log-stride XY
            phi = base_phi / float(max(1, s))
            self._apply_single_excitation_pairs(phi=phi, pairs=pairs)

    def _zz(self, phi, i: int, j: int) -> None:
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=phi, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_low_rank_jastrow(self, vec_params: List, edges: List[Tuple[int, int]]) -> None:
        # vec_params: flattened list of length r * n_qubits, arranged as [v0, v1, ..., v_{r-1}] each length n_qubits
        r = self.jastrow_rank
        if r <= 0 or len(edges) == 0:
            return
        n = self.n_qubits
        # Build views without copying, index from params directly
        # vec_params is a simple list of scalars (qml.numpy.ndarray entries)
        # compute phi_ij = 2 * sum_r v_r[i]*v_r[j]
        for (i, j) in edges:
            acc = 0.0
            base = 0
            for rr in range(r):
                vi = vec_params[base + i]
                vj = vec_params[base + j]
                acc = acc + vi * vj
                base += n
            phi = 2.0 * acc
            self._zz(phi=phi, i=i, j=j)

    def _apply_orbital_givens_layer(self, angles: List) -> None:
        if self.n_spatial < 2:
            return
        for i in range(self.n_spatial - 1):
            q0 = 2 * i
            q1 = q0 + 1
            q2 = q0 + 2
            q3 = q0 + 3
            if q3 < self.n_qubits:
                qml.OrbitalRotation(phi=angles[i], wires=[q0, q1, q2, q3])

    def _apply_pex_pairs(self, phi, sp_pairs: List[Tuple[int, int]]) -> None:
        for (i, j) in sp_pairs:
            q0 = 2 * i
            q1 = q0 + 1
            q2 = 2 * j
            q3 = q2 + 1
            if max(q0, q1, q2, q3) < self.n_qubits:
                qml.DoubleExcitation(phi=phi, wires=[q0, q1, q2, q3])

    def _apply_hex_layer(self, phi) -> None:
        # two staggered ZZ layers
        for start in [0, 1]:
            for i in range(start, self.n_qubits - 1, 2):
                self._zz(phi=phi, i=i, j=i + 1)

    def _apply_u3_triples(self, phi) -> None:
        if self.n_qubits < 3:
            return
        for i in range(0, self.n_qubits - 2):
            op = qml.ctrl(qml.RZ, control=[i, i + 1])
            op(phi=phi, wires=i + 2)

    def _g2k_block(self, block_spatial: List[int]) -> None:
        # fixed, locality-friendly approximate delocalizer: nearest-neighbor orbital rotations with pi/4
        for k in range(len(block_spatial) - 1):
            i = block_spatial[k]
            j = block_spatial[k + 1]
            q0 = 2 * i
            q1 = q0 + 1
            q2 = 2 * j
            q3 = q2 + 1
            if max(q0, q1, q2, q3) < self.n_qubits:
                qml.OrbitalRotation(phi=math.pi / 4.0, wires=[q0, q1, q2, q3])

    def _apply_g2k_sandwich(self, vec_params_layer: List[int]) -> None:
        # vec_params_layer is a flat list of length (g2k_rank * total_subqubits)
        if len(self.g2k_blocks_spatial) == 0 or len(self.g2k_blocks_qubits) == 0:
            return
        r = self.g2k_rank
        base = 0
        # For each block: apply G2k, LR Jastrow in that subspace, then adjoint
        for b_idx, sp_block in enumerate(self.g2k_blocks_spatial):
            qubits_block = self.g2k_blocks_qubits[b_idx]
            m = len(qubits_block)
            if m <= 1:
                continue
            # Apply G2k
            self._g2k_block(sp_block)
            # Build vectors for this block
            # For rr in 0..r-1, vector length m from vec_params_layer[base:base+m]
            # Evaluate low-rank ZZ over all pairs in qubits_block
            for ii in range(m - 1):
                for jj in range(ii + 1, m):
                    acc = 0.0
                    off = base
                    for rr in range(r):
                        vi = vec_params_layer[off + ii]
                        vj = vec_params_layer[off + jj]
                        acc = acc + vi * vj
                        off += m
                    phi = 2.0 * acc
                    self._zz(phi=phi, i=qubits_block[ii], j=qubits_block[jj])
            # Advance base per rank vectors for this block
            base += r * m
            # Apply inverse G2k
            qml.adjoint(self._g2k_block)(sp_block)

    # ------------------------------ main circuit ------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Seed-IP-PEX2-LogXY ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of shape (n_params,)
        """
        # 1) Prepare reference HF state
        self._prepare_hf()

        # 2) Seed: Log-stride XY with one angle per stride stage
        for stage, pairs in enumerate(self.seed_xy_pairs):
            if len(pairs) == 0:
                continue
            phi = params[self.idx_seed_xy[stage]] if stage < len(self.idx_seed_xy) else 0.0
            self._apply_single_excitation_pairs(phi=phi, pairs=pairs)

        # 3) Seed PEX over NN spatial pairs (tied parameter)
        if self.idx_seed_pex is not None and len(self.nn_spatial_pairs) > 0:
            self._apply_pex_pairs(phi=params[self.idx_seed_pex], sp_pairs=self.nn_spatial_pairs)

        # 4) Interleaved macro-layers
        for ell in range(self.layers):
            # U_G^SA (spin-adapted orbital rotations)
            if len(self.idx_givens[ell]) > 0:
                angles = [params[idx] for idx in self.idx_givens[ell]]
                self._apply_orbital_givens_layer(angles=angles)

            # U_pairZ (per spatial orbital, tied across its two spins)
            if len(self.idx_pairz[ell]) > 0:
                for si, idx in enumerate(self.idx_pairz[ell]):
                    phi = params[idx]
                    q0 = 2 * si
                    q1 = q0 + 1
                    if q0 < self.n_qubits:
                        qml.RZ(phi=phi, wires=q0)
                    if q1 < self.n_qubits:
                        qml.RZ(phi=phi, wires=q1)

            # U_XY^(2) as log-stride XY with per-layer amplitude
            self._apply_log_stride_xy(base_phi=params[self.idx_beta_logxy[ell]])

            # U_J^S (global low-rank Jastrow on selected edges via scheduler)
            if len(self.idx_jastrow_vecs[ell]) > 0 and len(self.jastrow_edges) > 0:
                vec_params = [params[i] for i in self.idx_jastrow_vecs[ell]]
                self._apply_low_rank_jastrow(vec_params=vec_params, edges=self.jastrow_edges)

            # U_PEX^NN (tied per layer)
            if self.idx_pex_nn[ell] is not None and len(self.nn_spatial_pairs) > 0:
                self._apply_pex_pairs(phi=params[self.idx_pex_nn[ell]], sp_pairs=self.nn_spatial_pairs)

            # U_PEX^NNN (range-2)
            if self.include_pex_nnn and self.idx_pex_nnn[ell] is not None and len(self.nnn_spatial_pairs) > 0:
                self._apply_pex_pairs(phi=params[self.idx_pex_nnn[ell]], sp_pairs=self.nnn_spatial_pairs)

            # U_hex entangler (two CZ-derived ZZ layers)
            if self.idx_hex[ell] is not None:
                self._apply_hex_layer(phi=params[self.idx_hex[ell]])

            # G2k micro-sandwich with low-rank Jastrow in G2k basis
            if len(self.idx_g2k_vecs[ell]) > 0 and len(self.g2k_blocks_spatial) > 0:
                vec_params_layer = [params[i] for i in self.idx_g2k_vecs[ell]]
                self._apply_g2k_sandwich(vec_params_layer=vec_params_layer)

            # U3 three-body phased entanglers (tied per layer)
            self._apply_u3_triples(phi=params[self.idx_u3[ell]])
