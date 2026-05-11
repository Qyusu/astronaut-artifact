from typing import cast, List, Tuple, Optional, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class GCIPPEX2EA3ZA2Ansatz(BaseVQEAnsatz):
    """GC-IP-PEX2-EA3Z-A2 (Adaptive, Verified Spin-Scalar, Ancilla-Aware)

    Spin-scalar hardened, ancilla-aware grouped chemistry ansatz with:
      - Seed XY (range-2 in spin-orbital indexing)
      - Seed PEX (pair exchange, singlet-preserving DoubleExcitation)
      - Interleaved macro-layers with spin-tied OrbitalRotation (U_G^SA),
        pairZ from (Z_{pα}+Z_{pβ})/2, grouped low-rank Jastrow on selected edges,
        PEX (NN/NNN), Heisenberg-like spin-scalar exchange via XY on α/β, optional
        dual-basis micro-sandwich (G2k) with low-rank Jastrow in subblocks, and
        a spin-tied 3-body Z phase surrogate applied identically on α and β.

    The circuit adapts to the number of qubits from the Hamiltonian and preserves
    spin symmetry by construction (operations on α and β are identical).

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int): number of macro layers L
        jastrow_rank (int): rank r for global low-rank Jastrow compression
        g2k_rank (int): rank r' for low-rank Jastrow inside G2k subspace
        include_hex (bool): include spin-scalar Heisenberg-like exchange block
        include_pex_nnn (bool): include range-2 (NNN) PEX
        g2k_block_size (int): contiguous spatial block size for dual-basis sandwich
        jastrow_max_range (int): max spatial distance |p-q| for Jastrow candidates
        degree_cap (int): per-vertex degree cap in edge scheduler
        budget_frac (float): fraction of naive budget to select Jastrow edges
        alpha_cost (float): base cost in scheduler density
        beta_cost (float): distance cost coefficient in scheduler density
        gamma_swap (float): soft penalty for long distance
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        jastrow_rank: int = 4,
        g2k_rank: int = 2,
        include_hex: bool = True,
        include_pex_nnn: bool = True,
        g2k_block_size: int = 6,
        jastrow_max_range: int = 3,
        degree_cap: int = 3,
        budget_frac: float = 0.6,
        alpha_cost: float = 1.0,
        beta_cost: float = 1.0,
        gamma_swap: float = 0.1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes inferred strictly via allowed accessors
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orb = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(spin_orb, int) or spin_orb <= 0:
            spin_orb = self.hamiltonian.get_spin_orbitals()
            if not isinstance(spin_orb, int) or spin_orb <= 0:
                spin_orb = self.n_qubits
        self.n_spin_orb: int = min(spin_orb, self.n_qubits)
        self.n_spatial: int = max(0, self.n_spin_orb // 2)
        self.n_elec: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.jastrow_rank = max(1, int(jastrow_rank))
        self.g2k_rank = max(1, int(g2k_rank))
        self.include_hex = bool(include_hex)
        self.include_pex_nnn = bool(include_pex_nnn)
        self.g2k_block_size = max(2, int(g2k_block_size))
        self.jastrow_max_range = max(1, int(jastrow_max_range))
        self.degree_cap = max(1, int(degree_cap))
        self.budget_frac = max(0.1, min(1.0, float(budget_frac)))
        self.alpha_cost = float(alpha_cost)
        self.beta_cost = float(beta_cost)
        self.gamma_swap = float(gamma_swap)

        # Seed XY: range-2 pairs in the spin-orbital line, applied identically on α and β
        self.range2_pairs: List[Tuple[int, int]] = []
        for w in range(0, self.n_qubits - 2):
            self.range2_pairs.append((w, w + 2))

        # Spatial connectivity (NN and NNN pairs)
        self.nn_spatial_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(max(0, self.n_spatial - 1))]
        self.nnn_spatial_pairs: List[Tuple[int, int]] = [(p, p + 2) for p in range(max(0, self.n_spatial - 2))]

        # Grouped Jastrow edge selection over spatial orbitals via a budgeted greedy density
        cand_edges_sp: List[Tuple[int, int]] = []
        for p in range(self.n_spatial):
            qmax = min(self.n_spatial, p + 1 + self.jastrow_max_range)
            for q in range(p + 1, qmax):
                cand_edges_sp.append((p, q))
        def sep_sp(e: Tuple[int, int]) -> int:
            return abs(e[0] - e[1])
        def score_sp(e: Tuple[int, int]) -> float:
            d = float(sep_sp(e))
            return 1.0 / (1.0 + d)
        total_cost = 0.0
        for e in cand_edges_sp:
            S = float(sep_sp(e))
            total_cost += self.alpha_cost + self.beta_cost * S
        budget = self.budget_frac * total_cost if total_cost > 0.0 else 0.0
        self.jastrow_edges_sp: List[Tuple[int, int]] = self._budgeted_scheduler_sp(
            candidates=cand_edges_sp,
            score_fn=score_sp,
            sep_fn=sep_sp,
            budget=budget,
            degree_cap=self.degree_cap,
        )

        # Dual-basis micro-sandwich: contiguous spatial blocks
        self.g2k_blocks_sp: List[List[int]] = []
        if self.n_spatial > 1:
            start = 0
            while start < self.n_spatial:
                end = min(self.n_spatial, start + self.g2k_block_size)
                if end - start >= 2:
                    self.g2k_blocks_sp.append(list(range(start, end)))
                start = end

        # Parameter indexing plan
        self._pc: int = 0
        def alloc(n: int) -> List[int]:
            idxs = list(range(self._pc, self._pc + n))
            self._pc += n
            return idxs

        # Seed parameters
        self.idx_seed_xy: Optional[int] = alloc(1)[0] if len(self.range2_pairs) > 0 else None
        self.idx_seed_pex: Optional[int] = alloc(1)[0] if len(self.nn_spatial_pairs) > 0 else None

        # Per-layer indices
        self.idx_givens: List[List[int]] = []            # length n_spatial-1
        self.idx_pairz: List[List[int]] = []             # length n_spatial
        self.idx_beta_xy: List[int] = []                 # 1 per layer
        self.idx_jastrow_vecs: List[List[int]] = []      # r * n_spatial
        self.idx_pex_nn: List[Optional[int]] = []        # 1 per layer (if any)
        self.idx_pex_nnn: List[Optional[int]] = []       # 1 per layer (if any)
        self.idx_hex: List[Optional[int]] = []           # 1 per layer (if enabled)
        self.idx_g2k_vecs: List[List[int]] = []          # r' * sum_block_sizes
        self.idx_u3: List[int] = []                      # 1 per layer

        total_block_sp = sum(len(b) for b in self.g2k_blocks_sp)
        for _ in range(self.layers):
            self.idx_givens.append(alloc(max(0, self.n_spatial - 1)) if self.n_spatial >= 2 else [])
            self.idx_pairz.append(alloc(self.n_spatial) if self.n_spatial >= 1 else [])
            self.idx_beta_xy.append(alloc(1)[0])
            if len(self.jastrow_edges_sp) > 0 and self.n_spatial > 1:
                self.idx_jastrow_vecs.append(alloc(self.jastrow_rank * self.n_spatial))
            else:
                self.idx_jastrow_vecs.append([])
            self.idx_pex_nn.append(alloc(1)[0] if len(self.nn_spatial_pairs) > 0 else None)
            self.idx_pex_nnn.append(alloc(1)[0] if (self.include_pex_nnn and len(self.nnn_spatial_pairs) > 0) else None)
            self.idx_hex.append(alloc(1)[0] if self.include_hex and self.n_spatial > 1 else None)
            if total_block_sp > 0:
                self.idx_g2k_vecs.append(alloc(self.g2k_rank * total_block_sp))
            else:
                self.idx_g2k_vecs.append([])
            self.idx_u3.append(alloc(1)[0])

        self.n_params = self._pc

    # ---------------- Helper: schedulers and mappers ----------------
    def _budgeted_scheduler_sp(
        self,
        candidates: List[Tuple[int, int]],
        score_fn,
        sep_fn,
        budget: float,
        degree_cap: int,
    ) -> List[Tuple[int, int]]:
        if len(candidates) == 0 or budget <= 0.0:
            return candidates
        items = []
        for e in candidates:
            S = float(sep_fn(e))
            score = float(score_fn(e))
            score_eff = score - self.gamma_swap * max(0.0, S - 1.0)
            cost = self.alpha_cost + self.beta_cost * S
            density = score_eff / (cost + 1e-12)
            items.append((density, cost, e))
        items.sort(key=lambda x: x[0], reverse=True)
        selected: List[Tuple[int, int]] = []
        spent = 0.0
        deg: Dict[int, int] = {}
        for _, cost, e in items:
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
        if len(selected) == 0:
            return candidates  # fallback to all if budget too small
        return selected

    # ---------------- Low-level gate builders (spin-scalar safe) ----------------
    def _prepare_hf(self) -> None:
        ne = max(0, min(self.n_qubits, int(self.n_elec)))
        for w in range(ne):
            qml.PauliX(wires=w)

    def _zz(self, phi, i: int, j: int) -> None:
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=phi, wires=j)
        qml.CNOT(wires=[i, j])

    def _apply_combined_spin_zz(self, p: int, q: int, phi) -> None:
        # exp(-i phi ((Zpα+Zpβ)/2)((Zqα+Zqβ)/2)) = ∏ four ZZ with angle=phi/4
        if p < 0 or q < 0:
            return
        qa0 = 2 * p
        qb0 = qa0 + 1
        qa1 = 2 * q
        qb1 = qa1 + 1
        if max(qa0, qb0, qa1, qb1) >= self.n_qubits:
            return
        ang = phi / 4.0
        self._zz(phi=ang, i=qa0, j=qa1)
        self._zz(phi=ang, i=qa0, j=qb1)
        self._zz(phi=ang, i=qb0, j=qa1)
        self._zz(phi=ang, i=qb0, j=qb1)

    def _apply_range2_xy(self, phi) -> None:
        for (i, j) in self.range2_pairs:
            if j < self.n_qubits:
                qml.SingleExcitation(phi=phi, wires=[i, j])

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

    def _apply_pairz_layer(self, angles: List) -> None:
        for p, phi in enumerate(angles):
            q0 = 2 * p
            q1 = q0 + 1
            if q0 < self.n_qubits:
                qml.RZ(phi=phi, wires=q0)
            if q1 < self.n_qubits:
                qml.RZ(phi=phi, wires=q1)

    def _apply_pex_pairs(self, phi, sp_pairs: List[Tuple[int, int]]) -> None:
        for (p, q) in sp_pairs:
            w = [2 * p, 2 * p + 1, 2 * q, 2 * q + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(phi=phi, wires=w)

    def _apply_hex_pairs(self, phi, sp_pairs: List[Tuple[int, int]]) -> None:
        # Heisenberg-like spin-scalar: identical XY on α and β channels
        for (p, q) in sp_pairs:
            wa = (2 * p, 2 * q)
            wb = (2 * p + 1, 2 * q + 1)
            if max(wa) < self.n_qubits:
                qml.SingleExcitation(phi=phi, wires=list(wa))
            if max(wb) < self.n_qubits:
                qml.SingleExcitation(phi=phi, wires=list(wb))

    def _apply_low_rank_jastrow_global(self, vec_params: List, edges_sp: List[Tuple[int, int]]) -> None:
        r = self.jastrow_rank
        if r <= 0 or len(edges_sp) == 0 or self.n_spatial <= 1:
            return
        n = self.n_spatial
        for (p, q) in edges_sp:
            acc = 0.0
            base = 0
            for rr in range(r):
                vp = vec_params[base + p]
                vq = vec_params[base + q]
                acc = acc + vp * vq
                base += n
            phi = acc  # scale 1.0 by default
            self._apply_combined_spin_zz(p=p, q=q, phi=phi)

    def _g2k_block(self, block_sp: List[int]) -> None:
        # Local, spin-tied delocalizer via adjacent OrbitalRotation with fixed angle
        for k in range(len(block_sp) - 1):
            i = block_sp[k]
            j = block_sp[k + 1]
            q0 = 2 * i
            q1 = q0 + 1
            q2 = 2 * j
            q3 = q2 + 1
            if max(q0, q1, q2, q3) < self.n_qubits:
                qml.OrbitalRotation(phi=math.pi / 4.0, wires=[q0, q1, q2, q3])

    def _apply_g2k_sandwich(self, vec_params_layer: List[int]) -> None:
        if len(self.g2k_blocks_sp) == 0:
            return
        r = self.g2k_rank
        base = 0
        for block in self.g2k_blocks_sp:
            m = len(block)
            if m < 2:
                continue
            self._g2k_block(block)
            # low-rank Jastrow in block (spatial indices in 'block')
            for a in range(m - 1):
                for b in range(a + 1, m):
                    acc = 0.0
                    off = base
                    for rr in range(r):
                        va = vec_params_layer[off + a]
                        vb = vec_params_layer[off + b]
                        acc = acc + va * vb
                        off += m
                    phi = acc
                    self._apply_combined_spin_zz(p=block[a], q=block[b], phi=phi)
            base += r * m
            qml.adjoint(self._g2k_block)(block)

    def _apply_u3_triplets(self, phi) -> None:
        # spin-tied 3-body Z surrogate via double-controlled RZ on α and β channels
        if self.n_spatial < 3:
            return
        for i in range(self.n_spatial - 2):
            ta = 2 * (i + 2)
            ca1 = 2 * i
            ca2 = 2 * (i + 1)
            if ta < self.n_qubits and ca2 < self.n_qubits:
                qml.ctrl(qml.RZ, control=[ca1, ca2])(phi=phi, wires=ta)
            tb = 2 * (i + 2) + 1
            cb1 = 2 * i + 1
            cb2 = 2 * (i + 1) + 1
            if tb < self.n_qubits and cb2 < self.n_qubits:
                qml.ctrl(qml.RZ, control=[cb1, cb2])(phi=phi, wires=tb)

    # ---------------- Main circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the GC-IP-PEX2-EA3Z-A2 circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params
        """
        # Hartree-Fock reference
        self._prepare_hf()

        # Seed XY (range-2) spin-tied
        if self.idx_seed_xy is not None:
            self._apply_range2_xy(phi=params[self.idx_seed_xy])

        # Seed PEX (NN spatial pairs), spin scalar via DoubleExcitation
        if self.idx_seed_pex is not None and len(self.nn_spatial_pairs) > 0:
            self._apply_pex_pairs(phi=params[self.idx_seed_pex], sp_pairs=self.nn_spatial_pairs)

        # Interleaved macro-layers
        for ell in range(self.layers):
            # Spin-adapted orbital Givens
            if len(self.idx_givens[ell]) > 0:
                angles = [params[i] for i in self.idx_givens[ell]]
                self._apply_orbital_givens_layer(angles=angles)

            # pairZ from (Zα+Zβ)/2 per spatial orbital
            if len(self.idx_pairz[ell]) > 0:
                pz_angles = [params[i] for i in self.idx_pairz[ell]]
                self._apply_pairz_layer(angles=pz_angles)

            # XY^(2) stride-2
            self._apply_range2_xy(phi=params[self.idx_beta_xy[ell]])

            # Grouped Jastrow (low-rank)
            if len(self.idx_jastrow_vecs[ell]) > 0 and len(self.jastrow_edges_sp) > 0:
                vec_params = [params[i] for i in self.idx_jastrow_vecs[ell]]
                self._apply_low_rank_jastrow_global(vec_params=vec_params, edges_sp=self.jastrow_edges_sp)

            # PEX NN and NNN
            if self.idx_pex_nn[ell] is not None and len(self.nn_spatial_pairs) > 0:
                self._apply_pex_pairs(phi=params[self.idx_pex_nn[ell]], sp_pairs=self.nn_spatial_pairs)
            if self.idx_pex_nnn[ell] is not None and len(self.nnn_spatial_pairs) > 0 and self.include_pex_nnn:
                self._apply_pex_pairs(phi=params[self.idx_pex_nnn[ell]], sp_pairs=self.nnn_spatial_pairs)

            # Heisenberg-like spin-scalar exchange (XY on α/β)
            if self.idx_hex[ell] is not None and self.include_hex and len(self.nn_spatial_pairs) > 0:
                self._apply_hex_pairs(phi=params[self.idx_hex[ell]], sp_pairs=self.nn_spatial_pairs)

            # Dual-basis micro-sandwich with low-rank Jastrow in blocks
            if len(self.idx_g2k_vecs[ell]) > 0 and len(self.g2k_blocks_sp) > 0:
                vec_params_layer = [params[i] for i in self.idx_g2k_vecs[ell]]
                self._apply_g2k_sandwich(vec_params_layer=vec_params_layer)

            # Energy-aware 3-body Z surrogate (spin-tied)
            self._apply_u3_triplets(phi=params[self.idx_u3[ell]])
