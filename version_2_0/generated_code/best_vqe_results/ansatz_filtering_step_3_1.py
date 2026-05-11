from typing import cast, Optional, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SAPOFAnsatz(BaseVQEAnsatz):
    """Spin-Adapted Pairing and Orbital-Flow (SAPOF) Ansatz.

    A layered, symmetry-preserving ansatz combining:
      - on-site orbital phases (RZ per spin orbital),
      - spin-adapted pair hopping (XY on alpha and beta channels),
      - sparsified occ-vir XY mixing per spin,
      - optional lightweight pair-Jastrow (ZZ on all spin combinations per spatial pair).

    Notes
    - The ansatz automatically constructs sparse interaction sets using only Hamiltonian-accessible
      metadata (electron count and orbital counts). If detailed integral/energy information is
      unavailable, it falls back to geometry-agnostic, distance-based heuristics that keep scaling
      O(L N) with defaults aimed at high accuracy for typical closed-shell molecules.
    - All parameters are provided through the `params` argument of `circuit` and must not be
      modified in-place.

    Args:
        device (BaseDevice): quantum device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of SAPOF layers. Default 3.
        s_pair (int, optional): number of virtual partners per occupied spatial orbital for pair hopping. Default 2.
        s_ov (int, optional): number of virtual partners per occupied spin orbital for occ-vir XY. Default 3.
        spin_tie (bool, optional): tie alpha/beta behavior in pair hopping; keep True for closed-shell. Default True.
        epsilon_cut (float, optional): small positive stabilizer for occ-vir scoring (heuristic). Default 0.1.
        ordering (str, optional): spin-orbital wire ordering, one of {"alpha_beta", "interleaved"}. Default "alpha_beta".
        enable_jastrow (Optional[bool], optional): force-enable/disable Jastrow. If None, auto by kappa. Default None.
        pair_jastrow_threshold (float, optional): kappa threshold for enabling Jastrow when auto. Default 2.0.
        t_jastrow_ratio (float, optional): fraction of top-|G| pairs to include in Jastrow when enabled. Default 0.5.
        pair_weights (Optional[List[List[float]]], optional): optional spatial pair weight matrix g_{pq}. Default None.
        ov_weights_alpha (Optional[List[List[float]]], optional): optional occ-vir weights for alpha channel. Default None.
        ov_weights_beta (Optional[List[List[float]]], optional): optional occ-vir weights for beta channel. Default None.

    Example:
        Create the ansatz and use it in a VQE workflow. Parameters are provided by the optimizer.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        s_pair: int = 2,
        s_ov: int = 3,
        spin_tie: bool = True,
        epsilon_cut: float = 0.1,
        ordering: str = "alpha_beta",
        enable_jastrow: Optional[bool] = None,
        pair_jastrow_threshold: float = 2.0,
        t_jastrow_ratio: float = 0.5,
        pair_weights: Optional[List[List[float]]] = None,
        ov_weights_alpha: Optional[List[List[float]]] = None,
        ov_weights_beta: Optional[List[List[float]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        # Prefer the Hamiltonian-reported spin-orbital count when consistent; fallback to n_qubits
        so_from_ham = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orbitals: int = self.n_qubits if so_from_ham <= 0 else min(self.n_qubits, so_from_ham)
        # Enforce even spin-orbital count
        if self.n_spin_orbitals % 2 == 1 and self.n_qubits % 2 == 0:
            self.n_spin_orbitals = self.n_qubits
        self.n_spatial_orbitals: int = max(1, self.n_spin_orbitals // 2)

        # Electrons and occupancy
        nelec: int = self.hamiltonian.get_electrons()
        self.n_alpha: int = (nelec + 1) // 2
        self.n_beta: int = nelec // 2
        self.n_pairs_doubly_occ: int = min(self.n_alpha, self.n_beta)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.s_pair: int = max(1, int(s_pair))
        self.s_ov: int = max(1, int(s_ov))
        self.spin_tie: bool = bool(spin_tie)
        self.epsilon_cut: float = float(epsilon_cut)
        self.ordering: str = ordering if ordering in {"alpha_beta", "interleaved"} else "alpha_beta"
        self.user_enable_jastrow: Optional[bool] = enable_jastrow
        self.pair_jastrow_threshold: float = float(pair_jastrow_threshold)
        self.t_jastrow_ratio: float = float(t_jastrow_ratio)

        # Optional user-supplied weights
        self._pair_weights = pair_weights
        self._ov_w_alpha = ov_weights_alpha
        self._ov_w_beta = ov_weights_beta

        # Wire mapping helpers
        def wire_alpha(p: int) -> int:
            return 2 * p if self.ordering == "interleaved" else p

        def wire_beta(p: int) -> int:
            return 2 * p + 1 if self.ordering == "interleaved" else p + self.n_spatial_orbitals

        self.wire_alpha = wire_alpha
        self.wire_beta = wire_beta

        # Build Hartree-Fock reference occupancy bitstring
        self.hf_bitstring: List[int] = [0] * self.n_qubits
        # Fill alpha
        for p in range(min(self.n_alpha, self.n_spatial_orbitals)):
            wa = self.wire_alpha(p)
            if 0 <= wa < self.n_qubits:
                self.hf_bitstring[wa] = 1
        # Fill beta
        for p in range(min(self.n_beta, self.n_spatial_orbitals)):
            wb = self.wire_beta(p)
            if 0 <= wb < self.n_qubits:
                self.hf_bitstring[wb] = 1

        # Construct sparse interaction sets and normalized weights
        (
            self.G_pairs,  # List[Tuple[int,int,float]] over spatial orbitals (p,q) with g_hat
            self.E_alpha,  # List[Tuple[int,int,float]] over spatial (p,q) for alpha with w_hat
            self.E_beta,   # List[Tuple[int,int,float]] over spatial (p,q) for beta with w_hat
            self.enable_jastrow,  # bool
            self.T_pairs,  # List[Tuple[int,int,float]] subset for Jastrow with g_hat
        ) = self._build_sparse_sets()

        # Parameter count per layer
        per_layer = self.n_spin_orbitals + 2 + (1 if self.enable_jastrow else 0)
        self.n_params = self.layers * per_layer

    def _build_sparse_sets(
        self,
    ) -> Tuple[
        List[Tuple[int, int, float]],
        List[Tuple[int, int, float]],
        List[Tuple[int, int, float]],
        bool,
        List[Tuple[int, int, float]],
    ]:
        N = self.n_spatial_orbitals
        if N <= 1:
            return [], [], [], False, []

        # Occupied spatial orbital indices for alpha/beta
        occ_a = list(range(min(self.n_alpha, N)))
        occ_b = list(range(min(self.n_beta, N)))
        # Doubly occupied set for pair hopping source
        occ_pair_src = list(range(self.n_pairs_doubly_occ))
        # Virtual spatial orbitals
        vir_start = max(min(self.n_alpha, N), min(self.n_beta, N))
        vir = list(range(vir_start, N))

        # Heuristic weights if none provided
        def default_pair_weight(p: int, q: int) -> float:
            # Favor nearby spatial orbitals
            return 1.0 / (1.0 + abs(p - q))

        def default_ov_weight(p: int, q: int) -> float:
            # Favor small index gaps; stabilized by epsilon_cut
            gap = float(max(1, q - p))
            return 1.0 / (gap + self.epsilon_cut)

        # Build pair-hopping set G over (p in occ_pair_src, q in vir or fallback all!=p)
        G_candidates: List[Tuple[int, int, float]] = []
        for p in occ_pair_src:
            targets = vir if len(vir) > 0 else [q for q in range(N) if q != p]
            # Compute weights for this p
            pq_weights: List[Tuple[int, float]] = []
            for q in targets:
                if self._pair_weights is not None and 0 <= p < len(self._pair_weights) and 0 <= q < len(self._pair_weights[p]):
                    w = float(self._pair_weights[p][q])
                else:
                    w = default_pair_weight(p, q)
                pq_weights.append((q, max(0.0, w)))
            # Select top s_pair
            pq_weights.sort(key=lambda t: t[1], reverse=True)
            for q, w in pq_weights[: self.s_pair]:
                if w > 0.0:
                    G_candidates.append((p, q, w))
        # Normalize over G
        sum_g = sum(w for _, _, w in G_candidates)
        if sum_g <= 0.0 and len(G_candidates) > 0:
            # uniform fallback
            uniform = 1.0 / float(len(G_candidates))
            G_pairs = [(p, q, uniform) for (p, q, _) in G_candidates]
        else:
            G_pairs = [(p, q, w / sum_g) for (p, q, w) in G_candidates]

        # Compute kappa for Jastrow decision
        if len(G_candidates) > 0:
            max_g = max(w for _, _, w in G_candidates)
            mean_g = sum(w for _, _, w in G_candidates) / float(len(G_candidates))
            kappa = (max_g / mean_g) if mean_g > 0 else 0.0
        else:
            kappa = 0.0
        if self.user_enable_jastrow is not None:
            enable_jastrow = bool(self.user_enable_jastrow)
        else:
            enable_jastrow = bool(kappa > self.pair_jastrow_threshold)

        # Select T (subset of G by highest raw g)
        if enable_jastrow and len(G_candidates) > 0:
            t_count = max(1, int(self.t_jastrow_ratio * len(G_candidates)))
            # Sort by raw g
            sorted_G = sorted(G_candidates, key=lambda x: x[2], reverse=True)
            top = sorted_G[:t_count]
            # Reuse normalized weights from G_pairs; map (p,q) -> g_hat
            norm_map = {(p, q): gh for (p, q, gh) in G_pairs}
            T_pairs = [(p, q, norm_map.get((p, q), 0.0)) for (p, q, _) in top]
        else:
            T_pairs = []

        # Build occ-vir XY sets for alpha and beta
        def build_ov_set(occ_list: List[int]) -> List[Tuple[int, int, float]]:
            pairs: List[Tuple[int, int, float]] = []
            for p in occ_list:
                # candidates in vir; if none, allow p<q among remaining orbitals
                targets = vir if len(vir) > 0 else [q for q in range(p + 1, N)]
                pq_weights: List[Tuple[int, float]] = []
                for q in targets:
                    if self._ov_w_alpha is not None and occ_list is occ_a:
                        # structured as [p_idx][q_idx_rel] expected; if not provided, fallback
                        rel_q = q - vir_start if q >= vir_start else q
                        if 0 <= p < len(self._ov_w_alpha) and 0 <= rel_q < len(self._ov_w_alpha[p]):
                            w = float(self._ov_w_alpha[p][rel_q])
                        else:
                            w = default_ov_weight(p, q)
                    elif self._ov_w_beta is not None and occ_list is occ_b:
                        rel_q = q - vir_start if q >= vir_start else q
                        if 0 <= p < len(self._ov_w_beta) and 0 <= rel_q < len(self._ov_w_beta[p]):
                            w = float(self._ov_w_beta[p][rel_q])
                        else:
                            w = default_ov_weight(p, q)
                    else:
                        w = default_ov_weight(p, q)
                    pq_weights.append((q, max(0.0, w)))
                pq_weights.sort(key=lambda t: t[1], reverse=True)
                for q, w in pq_weights[: self.s_ov]:
                    if w > 0.0:
                        pairs.append((p, q, w))
            s = sum(w for _, _, w in pairs)
            if s <= 0.0 and len(pairs) > 0:
                uniform = 1.0 / float(len(pairs))
                return [(p, q, uniform) for (p, q, _) in pairs]
            return [(p, q, w / s) for (p, q, w) in pairs]

        E_alpha = build_ov_set(occ_a)
        E_beta = build_ov_set(occ_b)

        return G_pairs, E_alpha, E_beta, enable_jastrow, T_pairs

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAPOF ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
                Layout per layer ℓ:
                  - RZ phases: self.n_spin_orbitals entries (by wire order 0..Nso-1)
                  - gamma_pair^(ℓ): 1 scalar
                  - gamma_ov^(ℓ): 1 scalar
                  - [optional] zeta_pair^(ℓ): 1 scalar if Jastrow enabled
        """
        # Prepare Hartree-Fock reference |Phi_HF>
        qml.BasisState(state=qml.numpy.array(self.hf_bitstring, dtype=int), wires=range(self.n_qubits))

        idx = 0
        per_layer = self.n_spin_orbitals + 2 + (1 if self.enable_jastrow else 0)

        for _ in range(self.layers):
            # 1) On-site orbital phases RZ on each spin orbital (wire)
            for w in range(self.n_spin_orbitals):
                phi_i = params[idx + w]
                qml.RZ(phi=phi_i, wires=w)
            idx += self.n_spin_orbitals

            # Layer scales
            gamma_pair = params[idx]
            idx += 1
            gamma_ov = params[idx]
            idx += 1
            if self.enable_jastrow:
                zeta_pair = params[idx]
                idx += 1
            else:
                zeta_pair = 0.0

            # 2) Spin-adapted pair hopping (apply XY on alpha and beta channels)
            for (p, q, g_hat) in self.G_pairs:
                wa = self.wire_alpha(p)
                qa = self.wire_alpha(q)
                wb = self.wire_beta(p)
                qb = self.wire_beta(q)
                if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                    qml.IsingXY(phi=-2.0 * gamma_pair * g_hat, wires=[wa, qa])
                if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                    qml.IsingXY(phi=-2.0 * gamma_pair * g_hat, wires=[wb, qb])

            # 3) Occ-vir XY mixing per spin
            for (p, q, w_hat) in self.E_alpha:
                wa = self.wire_alpha(p)
                qa = self.wire_alpha(q)
                if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                    qml.IsingXY(phi=-2.0 * gamma_ov * w_hat, wires=[wa, qa])
            for (p, q, w_hat) in self.E_beta:
                wb = self.wire_beta(p)
                qb = self.wire_beta(q)
                if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                    qml.IsingXY(phi=-2.0 * gamma_ov * w_hat, wires=[wb, qb])

            # Optional 4) Pair-Jastrow (ZZ on all spin combinations)
            if self.enable_jastrow and len(self.T_pairs) > 0:
                for (p, q, g_hat) in self.T_pairs:
                    wa = self.wire_alpha(p)
                    wb = self.wire_beta(p)
                    qa = self.wire_alpha(q)
                    qb = self.wire_beta(q)
                    phi_zz = 0.5 * zeta_pair * g_hat  # because IsingZZ implements exp(-i phi/2 ZZ)
                    if 0 <= wa < self.n_qubits and 0 <= qa < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wa, qa])
                    if 0 <= wa < self.n_qubits and 0 <= qb < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wa, qb])
                    if 0 <= wb < self.n_qubits and 0 <= qa < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wb, qa])
                    if 0 <= wb < self.n_qubits and 0 <= qb < self.n_qubits:
                        qml.IsingZZ(phi=phi_zz, wires=[wb, qb])

        # end of circuit
