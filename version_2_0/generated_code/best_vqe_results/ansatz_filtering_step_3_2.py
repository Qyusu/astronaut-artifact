from typing import cast, Optional, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class R2OVEPAnsatz(BaseVQEAnsatz):
    """Rank-2 Factorized OV Mixer with Energy-Gap Preconditioning (R2-OVEP).

    Layered design combining on-site phases and low-rank, gap-preconditioned occ-vir XY mixing
    for both spins. Optional micro-Jastrow support is implemented but disabled by default.

    The construction uses only counts available from MolecularHamiltonian, with robust
    heuristics to emulate MP2-informed weights and orbital gaps when detailed integrals are
    unavailable. All scaling is O(L N) for fixed rank and matchings.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of layers L. Default 3.
        rank (Optional[int], optional): factorization rank R̂. If None, auto-select (2 or 3). Default None.
        auto_rank (bool, optional): enable auto-rank increase to 3 if spectrum broad. Default True.
        eta (float, optional): gap exponent η in ŝ_{pq}. Default 1.0.
        eps_gap (float, optional): gap stabilizer ε in a.u. Default 0.05.
        K (Optional[int], optional): number of disjoint occ–vir matchings per spin. If None, set to 3 if N_sp<=12 else 2.
        ordering (str, optional): spin-orbital wire ordering: "alpha_beta" or "interleaved". Default "alpha_beta".
        enable_micro_jastrow (bool, optional): enable diagonal micro-Jastrow. Default False.
        micro_jastrow_ratio (float, optional): fraction of top spatial pairs used for Jastrow when enabled. Default 0.4.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        rank: Optional[int] = None,
        auto_rank: bool = True,
        eta: float = 1.0,
        eps_gap: float = 0.05,
        K: Optional[int] = None,
        ordering: str = "alpha_beta",
        enable_micro_jastrow: bool = False,
        micro_jastrow_ratio: float = 0.4,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes inferred only from allowed methods
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        so_from_ham = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = self.n_qubits if so_from_ham <= 0 else min(self.n_qubits, so_from_ham)
        # enforce even spin orbital count
        if self.n_spin_orbitals % 2 == 1 and self.n_qubits % 2 == 0:
            self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        nelec: int = int(self.hamiltonian.get_electrons())
        self.n_alpha: int = (nelec + 1) // 2
        self.n_beta: int = nelec // 2

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.eta: float = float(eta)
        self.eps_gap: float = float(eps_gap)
        self.ordering: str = ordering if ordering in {"alpha_beta", "interleaved"} else "alpha_beta"
        self.enable_micro_jastrow: bool = bool(enable_micro_jastrow)
        self.micro_jastrow_ratio: float = float(micro_jastrow_ratio)

        # Wire mapping for alpha/beta channels
        def wire_alpha(p: int) -> int:
            return 2 * p if self.ordering == "interleaved" else p

        def wire_beta(p: int) -> int:
            return 2 * p + 1 if self.ordering == "interleaved" else p + self.n_spatial_orbitals

        self.wire_alpha = wire_alpha
        self.wire_beta = wire_beta

        # Build HF reference bitstring |Phi_HF>
        self.hf_bitstring: List[int] = [0] * self.n_qubits
        for p in range(min(self.n_alpha, self.n_spatial_orbitals)):
            wa = self.wire_alpha(p)
            if 0 <= wa < self.n_qubits:
                self.hf_bitstring[wa] = 1
        for p in range(min(self.n_beta, self.n_spatial_orbitals)):
            wb = self.wire_beta(p)
            if 0 <= wb < self.n_qubits:
                self.hf_bitstring[wb] = 1

        # Occupied/virtual counts per spin channel
        self.occ_a: int = min(self.n_alpha, self.n_spatial_orbitals)
        self.occ_b: int = min(self.n_beta, self.n_spatial_orbitals)
        # Parameter vector sizes for u and v shared across spins
        self.u_len: int = max(self.occ_a, self.occ_b)
        self.v_offset: int = min(self.occ_a, self.occ_b)
        self.v_len: int = max(0, self.n_spatial_orbitals - self.v_offset)

        # Determine K (matchings per spin)
        if K is None:
            self.K: int = 3 if self.n_spatial_orbitals <= 12 else 2
        else:
            self.K = max(1, int(K))

        # Build matchings and preconditioning weights for both spins
        self.matchings_alpha: List[List[Tuple[int, int, float]]] = self._build_matchings_for_spin(self.occ_a)
        self.matchings_beta: List[List[Tuple[int, int, float]]] = self._build_matchings_for_spin(self.occ_b)

        # Auto-rank heuristic from score spectrum (uses alpha channel as proxy)
        if rank is None and auto_rank:
            # Collect all base scores used to form matchings (before normalization)
            base_scores: List[float] = []
            N = self.n_spatial_orbitals
            for p in range(self.occ_a):
                for q in range(self.occ_a, N):
                    base_scores.append(self._base_ov_score(p, q))
            if len(base_scores) >= 3:
                base_scores.sort(reverse=True)
                top2 = sum(s * s for s in base_scores[:2])
                total = sum(s * s for s in base_scores)
                ratio = (top2 / total) if total > 0 else 1.0
                self.rank: int = 3 if ratio < 0.85 else 2
            else:
                self.rank = 2
        else:
            self.rank = max(1, int(rank)) if rank is not None else 2

        # Optional micro-Jastrow pairs (spatial pairs, used on both spins). Disabled by default.
        self.jastrow_pairs: List[Tuple[int, int, float]] = []
        if self.enable_micro_jastrow and self.n_spatial_orbitals > 1:
            raw: List[Tuple[int, int, float]] = []
            for i in range(self.n_spatial_orbitals):
                for j in range(i + 1, self.n_spatial_orbitals):
                    # Coulomb-like heuristic: larger for nearby orbitals
                    w = 1.0 / (1.0 + abs(i - j))
                    raw.append((i, j, w))
            raw.sort(key=lambda t: t[2], reverse=True)
            B = max(1, int(self.micro_jastrow_ratio * len(raw)))
            top = raw[:B]
            ssum = sum(w for _, _, w in top)
            if ssum <= 0:
                norm = 1.0 / float(len(top))
                self.jastrow_pairs = [(i, j, norm) for (i, j, _) in top]
            else:
                self.jastrow_pairs = [(i, j, w / ssum) for (i, j, w) in top]

        # Compute total parameter count
        per_layer = self.n_spin_orbitals + self.rank * (1 + self.u_len + self.v_len) + (1 if self.enable_micro_jastrow else 0)
        self.n_params = self.layers * per_layer

    # ---------- helpers ----------
    def _base_ov_score(self, p: int, q: int) -> float:
        """Heuristic MP2-like score s = |h_{pq}| / (Δ_{pq}^eta + eps), with
        |h_{pq}| ≈ 1/(1+|p-q|) and Δ_{pq} ≈ max(1, |q-p|)."""
        gap = float(max(1, abs(q - p)))
        h_abs = 1.0 / (1.0 + abs(q - p))
        denom = (gap ** float(self.eta)) + float(self.eps_gap)
        return h_abs / denom

    def _build_matchings_for_spin(self, occ_count: int) -> List[List[Tuple[int, int, float]]]:
        N = self.n_spatial_orbitals
        matchings: List[List[Tuple[int, int, float]]] = [[] for _ in range(self.K)]
        if occ_count <= 0 or occ_count >= N:
            return matchings
        # Build candidate list sorted by base score
        candidates: List[Tuple[int, int, float]] = []
        for p in range(occ_count):
            for q in range(occ_count, N):
                s = self._base_ov_score(p, q)
                candidates.append((p, q, s))
        candidates.sort(key=lambda t: t[2], reverse=True)
        # Greedy disjoint matchings per k
        for k in range(self.K):
            used_p = set()
            used_q = set()
            selected: List[Tuple[int, int, float]] = []
            for (p, q, s) in candidates:
                if p in used_p or q in used_q:
                    continue
                used_p.add(p)
                used_q.add(q)
                selected.append((p, q, s))
                # early stop if perfect matching reached
                if len(selected) >= min(occ_count, N - occ_count):
                    break
            # Normalize s -> s_hat within the matching
            ssum = sum(s for _, _, s in selected)
            if ssum <= 0.0 and len(selected) > 0:
                norm = 1.0 / float(len(selected))
                matchings[k] = [(p, q, norm) for (p, q, _) in selected]
            else:
                matchings[k] = [(p, q, s / ssum) for (p, q, s) in selected]
        return matchings

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the R2-OVEP ansatz.

        Parameter layout per layer ℓ:
          - RZ phases: n_spin_orbitals entries (wire order 0..Nso-1)
          - For r in 1..rank:
              gamma_r^(ℓ): 1 scalar
              u^(ℓ,r): u_len scalars (indexed by occupied spatial index p)
              v^(ℓ,r): v_len scalars (indexed by spatial q via q - v_offset)
          - [optional] micro-Jastrow scale b^(ℓ): 1 scalar if enabled
        """
        # Initialize HF reference
        qml.BasisState(state=qml.numpy.array(self.hf_bitstring, dtype=int), wires=range(self.n_qubits))

        idx = 0
        for _layer in range(self.layers):
            # 1) On-site phases
            for w in range(self.n_spin_orbitals):
                phi_i = params[idx + w]
                qml.RZ(phi=phi_i, wires=w)
            idx += self.n_spin_orbitals

            # 2) Rank-factored occ–vir XY mixing per spin and matching
            for r in range(self.rank):
                gamma_r = params[idx]
                idx += 1
                # u vector
                u_start = idx
                u_end = u_start + self.u_len
                # v vector
                v_start = u_end
                v_end = v_start + self.v_len
                u_vec = params[u_start:u_end]
                v_vec = params[v_start:v_end]
                idx = v_end

                # Alpha channel
                for k in range(self.K):
                    for (p, q, s_hat) in self.matchings_alpha[k]:
                        if p >= self.u_len:
                            continue
                        v_idx = q - self.v_offset
                        if v_idx < 0 or v_idx >= self.v_len:
                            continue
                        theta = gamma_r * u_vec[p] * v_vec[v_idx] * s_hat
                        wa = self.wire_alpha(p)
                        qa = self.wire_alpha(q)
                        if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * theta, wires=[wa, qa])
                # Beta channel
                for k in range(self.K):
                    for (p, q, s_hat) in self.matchings_beta[k]:
                        if p >= self.u_len:
                            continue
                        v_idx = q - self.v_offset
                        if v_idx < 0 or v_idx >= self.v_len:
                            continue
                        theta = gamma_r * u_vec[p] * v_vec[v_idx] * s_hat
                        wb = self.wire_beta(p)
                        qb = self.wire_beta(q)
                        if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                            qml.IsingXY(phi=-2.0 * theta, wires=[wb, qb])

            # 3) Optional micro-Jastrow (tiny density correction) — off by default
            if self.enable_micro_jastrow and len(self.jastrow_pairs) > 0:
                b_scale = params[idx]
                idx += 1
                for (i, j, w_hat) in self.jastrow_pairs:
                    wa = self.wire_alpha(i)
                    qa = self.wire_alpha(j)
                    wb = self.wire_beta(i)
                    qb = self.wire_beta(j)
                    # Use same small-scale on both spin channels
                    phi_zz = b_scale * w_hat  # IsingZZ implements exp(-i phi/2 ZZ)
                    if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wa, qa])
                    if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wb, qb])
        # end circuit
