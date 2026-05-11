from typing import cast, Optional, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class C3LRCAnsatz(BaseVQEAnsatz):
    """Commutator-Crafted Correlation via Low-Rank Channels (C3-LRC).

    A layered commutator-sandwich ansatz that builds effective doubles using low-rank
    channels derived from a heuristic two-electron-informed occ–vir weight matrix W.

    Per layer ℓ:
      - Optional orbital phases RZ(φ_i^(ℓ)) on every spin-orbital i (enabled by default)
      - For each channel K = 1..R:
          U_ZZ(α_K^(ℓ)) over selected spatial pairs S_K (on both spins)
          U_XY(β_K^(ℓ)) over S_K (on both spins)
          U_ZZ(-α_K^(ℓ)) over S_K (on both spins)

    Parameter count per layer = (N_spin_orbitals if use_phases else 0) + 2R.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of layers L. Default 3 for accuracy.
        norm_coverage (float, optional): target spectral coverage ξ for auto-rank. Default 0.98.
        rank (Optional[int], optional): fixed rank R; if None, auto-select. Default None.
        per_channel_edges_factor (float, optional): T_K = min(int(factor*N_sp), |occ|*|vir|). Default 3.0.
        ordering (str, optional): spin-orbital wire ordering, 'alpha_beta' or 'interleaved'. Default 'alpha_beta'.
        use_phases (bool, optional): include per-orbital RZ phases. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        norm_coverage: float = 0.98,
        rank: Optional[int] = None,
        per_channel_edges_factor: float = 3.0,
        ordering: str = "alpha_beta",
        use_phases: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        so_from_ham: int = int(self.hamiltonian.get_spin_orbitals())
        self.n_spin_orbitals: int = self.n_qubits if so_from_ham <= 0 else min(self.n_qubits, so_from_ham)
        if self.n_spin_orbitals % 2 == 1 and self.n_qubits % 2 == 0:
            self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        nelec: int = int(self.hamiltonian.get_electrons())
        self.n_alpha: int = (nelec + 1) // 2
        self.n_beta: int = nelec // 2

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.norm_coverage: float = float(norm_coverage)
        self.per_channel_edges_factor: float = float(per_channel_edges_factor)
        self.ordering: str = ordering if ordering in {"alpha_beta", "interleaved"} else "alpha_beta"
        self.use_phases: bool = bool(use_phases)

        # Wire mapping helpers (spatial -> spin orbital wire index)
        def wire_alpha(p: int) -> int:
            return 2 * p if self.ordering == "interleaved" else p

        def wire_beta(p: int) -> int:
            return 2 * p + 1 if self.ordering == "interleaved" else p + self.n_spatial_orbitals

        self.wire_alpha = wire_alpha
        self.wire_beta = wire_beta

        # Hartree–Fock reference |Phi_HF>
        self.hf_bitstring: List[int] = [0] * self.n_qubits
        for p in range(min(self.n_alpha, self.n_spatial_orbitals)):
            wa = self.wire_alpha(p)
            if 0 <= wa < self.n_qubits:
                self.hf_bitstring[wa] = 1
        for p in range(min(self.n_beta, self.n_spatial_orbitals)):
            wb = self.wire_beta(p)
            if 0 <= wb < self.n_qubits:
                self.hf_bitstring[wb] = 1

        # Occupied/virtual partition in spatial orbitals
        self.occ_max: int = min(max(self.n_alpha, self.n_beta), self.n_spatial_orbitals)
        self.vir_count: int = max(0, self.n_spatial_orbitals - self.occ_max)

        # Build heuristic W (occ x vir) and derive low-rank channels by SVD
        self.channels: List[List[Tuple[int, int, float]]] = []  # per channel K: list of (p, q, c_hat)
        self.rank: int = 0
        if self.occ_max > 0 and self.vir_count > 0:
            W = self._build_occ_vir_weight_matrix(self.occ_max, self.vir_count)
            s, U, Vt = self._svd_sorted(W)
            # Auto rank selection
            if rank is None:
                R_cap = min(8, (self.n_spatial_orbitals + 3) // 4)
                R_cap = max(1, min(R_cap, min(self.occ_max, self.vir_count)))
                if len(s) == 0:
                    R = 1
                else:
                    total = float(qml.numpy.sum(s ** 2))
                    cum = 0.0
                    R = 0
                    for i, sv in enumerate(s):
                        cum += float(sv ** 2)
                        R = i + 1
                        if total <= 0.0 or (cum / total) >= self.norm_coverage:
                            break
                    R = min(R, R_cap)
                self.rank = R
            else:
                self.rank = max(1, min(int(rank), min(self.occ_max, self.vir_count)))
            # Build sparse sets per channel
            self.channels = self._build_sparse_channel_sets(U, s, Vt, self.rank)
        # else: no channels (e.g., trivial systems)

        # Parameter count per layer
        per_layer = (self.n_spin_orbitals if self.use_phases else 0) + 2 * self.rank
        self.n_params = self.layers * per_layer

    # ------------------------------------------------------------------
    # Heuristic builders
    # ------------------------------------------------------------------
    def _build_occ_vir_weight_matrix(self, occ_count: int, vir_count: int):
        """Construct a positive occ×vir weight matrix W using only index locality.
        W[p,q'] ~ 1 / (1 + |(q'-shift) - p|)^2 to emulate stronger nearby couplings.
        Here q' indexes within the virtual block (0..vir_count-1), and the real
        spatial index is q = p_occ_max + q'."""
        import pennylane as qml

        W = qml.numpy.zeros((occ_count, vir_count), dtype=float)
        for p in range(occ_count):
            for jq in range(vir_count):
                q = self.occ_max + jq
                gap = abs(q - p)
                W[p, jq] = 1.0 / ((1.0 + float(gap)) ** 2)
        # Normalize for numerical stability
        s = float(qml.numpy.sum(W))
        if s > 0.0:
            W = W / s
        return W

    def _svd_sorted(self, W):
        """Compute SVD of W and return singular values in descending order with aligned U, Vt."""
        s, U, Vt = None, None, None
        # qml.numpy.linalg.svd returns (U, S, Vh) by numpy convention; PennyLane follows numpy
        U, S, Vh = qml.numpy.linalg.svd(W, full_matrices=False)
        # Already sorted descending for standard SVD
        return S, U, Vh

    def _build_sparse_channel_sets(
        self,
        U,
        s,
        Vt,
        R: int,
    ) -> List[List[Tuple[int, int, float]]]:
        """For each rank component K, form c_{pq} = s[K]*|u_p|*|v_q|, select top T_K pairs,
        and normalize to c_hat. Indices p in [0, occ_max), q in [occ_max, Nsp)."""
        channels: List[List[Tuple[int, int, float]]] = []
        Nsp = self.n_spatial_orbitals
        T_target = min(int(self.per_channel_edges_factor * Nsp), self.occ_max * self.vir_count)
        T_target = max(1, T_target)
        V = qml.numpy.transpose(Vt)
        for k in range(R):
            u = qml.numpy.abs(U[:, k])
            v = qml.numpy.abs(V[:, k])  # indices jq in [0, vir_count)
            sv = float(s[k])
            raw: List[Tuple[int, int, float]] = []
            for p in range(self.occ_max):
                for jq in range(self.vir_count):
                    q = self.occ_max + jq
                    c = sv * float(u[p]) * float(v[jq])
                    if c > 0.0:
                        raw.append((p, q, c))
            raw.sort(key=lambda t: t[2], reverse=True)
            top = raw[:T_target]
            ssum = sum(w for _, _, w in top)
            if ssum <= 0.0 and len(top) > 0:
                norm = 1.0 / float(len(top))
                channels.append([(p, q, norm) for (p, q, _) in top])
            else:
                channels.append([(p, q, w / ssum) for (p, q, w) in top])
        return channels

    # ------------------------------------------------------------------
    # Circuit
    # ------------------------------------------------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """C3-LRC ansatz circuit.

        Parameter layout per layer ℓ:
          - (optional) phases: n_spin_orbitals values, order wires 0..n_spin_orbitals-1
          - For each channel K = 1..rank:
              alpha_K^(ℓ): scalar
              beta_K^(ℓ): scalar
        """
        # Prepare HF reference
        qml.BasisState(state=qml.numpy.array(self.hf_bitstring, dtype=int), wires=range(self.n_qubits))

        idx = 0
        for _ in range(self.layers):
            # Optional on-site phases
            if self.use_phases:
                for w in range(self.n_spin_orbitals):
                    qml.RZ(phi=params[idx + w], wires=w)
                idx += self.n_spin_orbitals

            # For each low-rank channel: ZZ(alpha) -> XY(beta) -> ZZ(-alpha)
            for K in range(self.rank):
                alpha = params[idx]
                beta = params[idx + 1]
                idx += 2

                # First ZZ block with +alpha
                for (p, q, chat) in self.channels[K]:
                    wa = self.wire_alpha(p)
                    qa = self.wire_alpha(q)
                    wb = self.wire_beta(p)
                    qb = self.wire_beta(q)
                    phi_zz = 2.0 * alpha * chat  # exp(-i phi/2 ZZ) -> phi = 2*alpha*chat
                    if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wa, qa])
                    if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wb, qb])

                # XY block with beta on both spins
                for (p, q, chat) in self.channels[K]:
                    wa = self.wire_alpha(p)
                    qa = self.wire_alpha(q)
                    wb = self.wire_beta(p)
                    qb = self.wire_beta(q)
                    phi_xy = -2.0 * beta * chat  # exp(i phi/4 (XX+YY)) -> phi = -2*beta*chat
                    if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wa, qa])
                    if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[wb, qb])

                # Second ZZ block with -alpha
                for (p, q, chat) in self.channels[K]:
                    wa = self.wire_alpha(p)
                    qa = self.wire_alpha(q)
                    wb = self.wire_beta(p)
                    qb = self.wire_beta(q)
                    phi_zz = -2.0 * alpha * chat
                    if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wa, qa])
                    if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wb, qb])
        # end circuit
