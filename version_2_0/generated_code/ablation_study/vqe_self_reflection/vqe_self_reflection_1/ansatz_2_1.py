from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ESPBDAXAnsatz(BaseVQEAnsatz):
    """ESPB-DAX: Echoed Symmetry-Preserving Backflow with Sparse Pair-Breaking Doubles and Density-Assisted Exchanges.

    Palindromic echoed block per layer: H(+Θ/2) · F(+Θ) · H(−Θ/2),
    where H and F share the same order of sub-blocks:
      U_loc({phi_p}) · U_J({chi_d}) · U_EX({theta_e}) · U_DAX({kappa_t}) · U_EXP(phi_exp) · U_SPB({lambda_q}).

    Notes:
    - Particle number and S_z are preserved by construction (exchanges and doubles). Local Z phases are spin-tied.
    - Angles are real scalars. Parameters are indexed once per layer; echoed composition scales them by ±1/2 or 1.
    - Default structure auto-scales with number of qubits and electrons from the MolecularHamiltonian.

    Hyperparameters (defaults chosen for robust accuracy vs cost):
    - L: number of echoed blocks. Default 'auto' -> 2 (1 for tiny systems; 3 for large).
    - deg_ex: per-orbital cap of same-spin exchange edges. Default 'auto' -> min(2, max_deg).
    - deg_spb: max SPB quadruples per occupied pair (i,j). Default 'auto' -> 1 (up to max_spb_per_pair).
    - DAX_bins: number of density-assisted exchange bins (shared amplitudes). Default 2.
    - expander_degree: 1 or 2-regular matching for long-range spread. Default 'auto' -> 1 (2 if n_orb>6).
    - epsilon_fac: ERI factorization threshold placeholder for preprocessing. Default 1e-6.
    - c_init: small-angle initialization scale (utility for user-facing init helper). Default 0.1.
    - reg_lambda: L2 regularization weight (exposed for external optimizer usage). Default 1e-3.
    - symmetry_penalty_mu: optional symmetry penalty weight (external objective usage). Default 0.0.
    - max_deg: hard cap for deg_ex when 'auto'. Default 3.
    - max_spb_per_pair: hard cap when selecting SPB per occupied pair. Default 2.
    - pct_spb: percentile proxy for SPB selection (placeholder, not used without integrals). Default 5.
    - alpha_ex: scaling for exchange selection threshold (placeholder). Default 2.0.
    - alpha_spb: scaling for SPB threshold (placeholder). Default 4.0.
    - interleaved_spin: if True, wires ordering is [alpha_p, beta_p, alpha_{p+1}, beta_{p+1}, ...]. Else [all alpha | all beta]. Default True.
    - jastrow_bins: number of ZZ Jastrow bins across spatial distance classes. Default 2.
    - parity_routing_threshold: heuristic parity-string length threshold (placeholder). Default 6.

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian (use only get_* methods)
        L: int or 'auto'
        deg_ex: int or 'auto'
        deg_spb: int or 'auto'
        DAX_bins: int
        expander_degree: int or 'auto'
        epsilon_fac: float
        c_init: float
        reg_lambda: float
        symmetry_penalty_mu: float
        max_deg: int
        max_spb_per_pair: int
        pct_spb: int
        alpha_ex: float
        alpha_spb: float
        interleaved_spin: bool
        jastrow_bins: int
        parity_routing_threshold: int
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Any = "auto",
        deg_ex: Any = "auto",
        deg_spb: Any = "auto",
        DAX_bins: int = 2,
        expander_degree: Any = "auto",
        epsilon_fac: float = 1e-6,
        c_init: float = 0.1,
        reg_lambda: float = 1e-3,
        symmetry_penalty_mu: float = 0.0,
        max_deg: int = 3,
        max_spb_per_pair: int = 2,
        pct_spb: int = 5,
        alpha_ex: float = 2.0,
        alpha_spb: float = 4.0,
        interleaved_spin: bool = True,
        jastrow_bins: int = 2,
        parity_routing_threshold: int = 6,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_orb: int = max(1, self.n_qubits // 2)  # spatial orbitals
        # electrons
        ne_active = int(self.hamiltonian.get_active_electrons())
        self.n_elec: int = ne_active if ne_active > 0 else int(self.hamiltonian.get_electrons())
        self.n_alpha: int = self.n_elec // 2
        self.n_beta: int = self.n_elec - self.n_alpha

        # Hyperparameters
        self.epsilon_fac: float = epsilon_fac
        self.c_init: float = c_init
        self.reg_lambda: float = reg_lambda
        self.symmetry_penalty_mu: float = symmetry_penalty_mu
        self.max_deg: int = max_deg
        self.max_spb_per_pair: int = max_spb_per_pair
        self.pct_spb: int = pct_spb
        self.alpha_ex: float = alpha_ex
        self.alpha_spb: float = alpha_spb
        self.interleaved_spin: bool = interleaved_spin
        self.jastrow_bins: int = max(1, int(jastrow_bins))
        self.DAX_bins: int = max(1, int(DAX_bins))
        self.parity_routing_threshold: int = max(1, int(parity_routing_threshold))

        # Auto selections
        self.L: int = self._auto_select_L(L)
        self.deg_ex: int = self._auto_select_deg_ex(deg_ex)
        self.deg_spb: int = self._auto_select_deg_spb(deg_spb)
        self.expander_degree: int = self._auto_select_expander(expander_degree)

        # Preprocessing hooks (placeholders)
        self.integral_factors: Dict[str, Any] = {}
        self.preprocess_integrals()

        # Structural selections based on heuristics (TFHD-like placeholders)
        (
            self.ex_edges,
            self.jastrow_pairs_by_bin,
            self.dax_pairs_by_bin,
            self.spb_quads,
            self.expander_pairs,
        ) = self.select_edges_quads_triads()

        # Parameter indexing per block
        self._sizes = {
            "phi_loc": self.n_orb,
            "chi_j": self.jastrow_bins,
            "theta_ex": len(self.ex_edges),
            "kappa_dax": self.DAX_bins,
            "phi_exp": 1,
            "lambda_spb": len(self.spb_quads),
        }
        self._order = ["phi_loc", "chi_j", "theta_ex", "kappa_dax", "phi_exp", "lambda_spb"]
        self._offsets: Dict[str, int] = {}
        off = 0
        for key in self._order:
            self._offsets[key] = off
            off += self._sizes[key]
        self.n_params_block: int = off

        # Total parameter count: independent per layer
        self.n_params: int = self.L * self.n_params_block

    # -------------------- public API --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ESPB-DAX ansatz circuit.

        - Prepares a Hartree-Fock reference state consistent with the Hamiltonian.
        - Applies L echoed palindromic blocks per the design.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign; index into it.
        """
        # Prepare HF reference |HF> consistent with spin partition
        self._prepare_hf_state()

        # Apply L echoed layers with palindromic echo
        for layer in range(self.L):
            base = layer * self.n_params_block
            # Extract block view (no copy) via slice indices
            # H(+Θ/2)
            self._apply_block(params, base, scale=0.5)
            # F(+Θ)
            self._apply_block(params, base, scale=1.0)
            # H(−Θ/2)
            self._apply_block(params, base, scale=-0.5)

    # -------------------- helpers & internal methods --------------------
    def _w_alpha(self, p: int) -> int:
        return 2 * p if self.interleaved_spin else p

    def _w_beta(self, p: int) -> int:
        return 2 * p + 1 if self.interleaved_spin else p + self.n_orb

    def _prepare_hf_state(self) -> None:
        # Allocate bitstring
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
        # Fill alpha then beta per mapping
        if self.interleaved_spin:
            for p in range(min(self.n_alpha, self.n_orb)):
                occ[2 * p] = 1
            for p in range(min(self.n_beta, self.n_orb)):
                occ[2 * p + 1] = 1
        else:
            for p in range(min(self.n_alpha, self.n_orb)):
                occ[p] = 1
            for p in range(min(self.n_beta, self.n_orb)):
                occ[self.n_orb + p] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _apply_block(self, params: qml.numpy.ndarray, base: int, scale: float) -> None:
        # Index helpers
        o = self._offsets
        s = self._sizes
        # U_loc: spin-tied local Z phases per spatial orbital
        for p in range(self.n_orb):
            angle = scale * params[base + o["phi_loc"] + p]
            qml.RZ(phi=angle, wires=self._w_alpha(p))
            qml.RZ(phi=angle, wires=self._w_beta(p))

        # U_J: spin-adapted ZZ Jastrow with binned pairs
        for d in range(self.jastrow_bins):
            chi = scale * params[base + o["chi_j"] + d]
            if d >= len(self.jastrow_pairs_by_bin):
                continue
            for (p, q) in self.jastrow_pairs_by_bin[d]:
                # (Z_pα+Z_pβ)(Z_qα+Z_qβ) = sum of four ZZ terms; each term uses theta = chi/2 in IsingZZ
                theta = chi / 2.0
                qml.IsingZZ(phi=theta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=theta, wires=[self._w_alpha(p), self._w_beta(q)])
                qml.IsingZZ(phi=theta, wires=[self._w_beta(p), self._w_alpha(q)])
                qml.IsingZZ(phi=theta, wires=[self._w_beta(p), self._w_beta(q)])

        # U_EX: same-spin exchanges on sparse graph, α/β tied
        for idx, (p, q) in enumerate(self.ex_edges):
            theta = scale * params[base + o["theta_ex"] + idx]
            # XY(θ) ~ SingleExcitation(phi=θ)
            qml.SingleExcitation(phi=theta, wires=[self._w_alpha(p), self._w_alpha(q)])
            qml.SingleExcitation(phi=theta, wires=[self._w_beta(p), self._w_beta(q)])

        # U_DAX: density-assisted exchanges emulated as shared-κ single-exchanges per bin (factorized proxy)
        for b in range(self.DAX_bins):
            if b >= len(self.dax_pairs_by_bin):
                continue
            kappa = scale * params[base + o["kappa_dax"] + b]
            for (p, q) in self.dax_pairs_by_bin[b]:
                qml.SingleExcitation(phi=kappa, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.SingleExcitation(phi=kappa, wires=[self._w_beta(p), self._w_beta(q)])

        # U_EXP: expander matching with one shared parameter per block
        phi_exp = scale * params[base + o["phi_exp"] + 0] if s["phi_exp"] > 0 else 0.0
        if self.expander_pairs:
            for (p, q) in self.expander_pairs:
                qml.SingleExcitation(phi=phi_exp, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.SingleExcitation(phi=phi_exp, wires=[self._w_beta(p), self._w_beta(q)])

        # U_SPB: sparse pair-breaking singlet doubles (implemented via two crossed-spin doubles with ±λ)
        for k, (i, j, a, b) in enumerate(self.spb_quads):
            lam = scale * params[base + o["lambda_spb"] + k]
            # Cross-spin doubles iα jβ -> aα bβ and the swapped-spin counterpart with opposite sign
            qml.DoubleExcitation(phi=lam, wires=[self._w_alpha(i), self._w_beta(j), self._w_alpha(a), self._w_beta(b)])
            qml.DoubleExcitation(phi=-lam, wires=[self._w_beta(i), self._w_alpha(j), self._w_beta(a), self._w_alpha(b)])

    # -------------------- selection and preprocessing (lightweight placeholders) --------------------
    def preprocess_integrals(self) -> None:
        """Placeholder for TFHD/Cholesky preprocessing.
        Stores minimal diagnostics to steer auto selections.
        """
        self.integral_factors = {"tol": self.epsilon_fac, "rank": max(1, self.n_orb // 2)}

    def select_edges_quads_triads(
        self,
    ) -> Tuple[List[Tuple[int, int]], List[List[Tuple[int, int]]], List[List[Tuple[int, int]]], List[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
        """Heuristic selection of graph structures and quadruples independent of integrals.

        Returns:
            ex_edges: list of (p,q) for exchanges
            jastrow_pairs_by_bin: list of bins, each a list of (p,q)
            dax_pairs_by_bin: list of bins with (p,q), sharing κ per bin
            spb_quads: list of (i,j,a,b) spatial-orbital indices
            expander_pairs: matching/M edges for U_EXP
        """
        n = self.n_orb
        # Jastrow bins by |p-q| distance
        all_pairs: List[Tuple[int, int]] = []
        for p in range(n):
            for q in range(p + 1, n):
                all_pairs.append((p, q))
        # distance classes 1..(n-1)
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.jastrow_bins)]
        if n > 1:
            max_d = n - 1
            for (p, q) in all_pairs:
                d = q - p
                # map d in [1,max_d] to bin 0..(B-1)
                b = min(self.jastrow_bins - 1, (d - 1) * self.jastrow_bins // max_d)
                bins[b].append((p, q))
        jastrow_pairs_by_bin = bins

        # Exchanges: capped degree ring-like neighbors
        deg = max(1, min(self.max_deg, self.deg_ex))
        ex_edges: List[Tuple[int, int]] = []
        if n > 1:
            for p in range(n):
                # prefer nearest neighbors forward; avoid duplicates (p<q)
                added = 0
                delta = 1
                while added < deg and delta < n:
                    q = (p + delta) % n
                    pair = (min(p, q), max(p, q))
                    if p != q and pair not in ex_edges:
                        ex_edges.append(pair)
                        added += 1
                    delta += 1

        # DAX bins reuse near/far exchanges (proxy): split ex_edges by distance
        dax_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.DAX_bins)]
        if ex_edges:
            for (p, q) in ex_edges:
                d = (q - p) if q >= p else (n - (p - q))
                b = 0 if self.DAX_bins == 1 else (0 if d <= max(1, n // 3) else 1)
                b = min(b, self.DAX_bins - 1)
                dax_bins[b].append((p, q))
        else:
            dax_bins = [[] for _ in range(self.DAX_bins)]

        # SPB quadruples: pick from occupied pair (i<j) to a<b among virtuals, cap per pair
        spb_quads: List[Tuple[int, int, int, int]] = []
        n_occ = min(self.n_alpha, self.n_beta, n)
        occ = list(range(n_occ))
        virt = list(range(n_occ, n))
        if len(occ) >= 2 and len(virt) >= 2:
            for ii in range(len(occ)):
                for jj in range(ii + 1, len(occ)):
                    i, j = occ[ii], occ[jj]
                    count = 0
                    # choose near virtuals first
                    for a_idx in range(len(virt)):
                        if count >= min(self.max_spb_per_pair, self.deg_spb):
                            break
                        for b_idx in range(a_idx + 1, len(virt)):
                            a, b = virt[a_idx], virt[b_idx]
                            spb_quads.append((i, j, a, b))
                            count += 1
                            if count >= min(self.max_spb_per_pair, self.deg_spb):
                                break

        # Expander matching: 1- or 2-regular long-range pairing
        expander_pairs: List[Tuple[int, int]] = []
        if n > 1:
            step = max(1, n // 2)
            # 1-regular disjoint matching
            for p in range(n // 2):
                q = p + step if p + step < n else (p + step - n)
                if p < q:
                    expander_pairs.append((p, q))
            if self.expander_degree >= 2:
                # add a second shifted matching to increase graph degree
                for p in range(n // 2):
                    q = (p + step + 1) % n
                    pair = (min(p, q), max(p, q))
                    if pair not in expander_pairs and p != q:
                        expander_pairs.append(pair)

        return ex_edges, jastrow_pairs_by_bin, dax_bins, spb_quads, expander_pairs

    # -------------------- auto selectors --------------------
    def _auto_select_L(self, L: Any) -> int:
        if isinstance(L, int) and L >= 1:
            return L
        # lightweight heuristic without MP2/NOONs: small -> 1, medium/large -> 2, very large -> 3
        if self.n_orb <= 2 and self.n_elec <= 2:
            return 1
        if self.n_orb > 12:
            return 3
        return 2

    def _auto_select_deg_ex(self, deg_ex: Any) -> int:
        if isinstance(deg_ex, int) and deg_ex >= 1:
            return deg_ex
        return min(2, self.max_deg)

    def _auto_select_deg_spb(self, deg_spb: Any) -> int:
        if isinstance(deg_spb, int) and deg_spb >= 0:
            return deg_spb
        return 1

    def _auto_select_expander(self, expander_degree: Any) -> int:
        if isinstance(expander_degree, int) and expander_degree >= 1:
            return min(2, expander_degree)
        return 2 if self.n_orb > 6 else 1

    # -------------------- optional utilities (no measurements here) --------------------
    def compile_to_target(self, mapping: str = "jordan_wigner", compile_strategy: str = "auto") -> None:
        """Placeholder for compile options. No-op under PennyLane default transpilation."""
        _ = mapping
        _ = compile_strategy
        return None

    def init_parameters(self, seed: Optional[int] = None) -> qml.numpy.ndarray:
        """Utility initializer (optional): small random angles within [-0.1, 0.1]."""
        if seed is not None:
            qml.numpy.random.seed(seed)
        sigma = min(0.1, float(self.c_init))
        return sigma * (2.0 * qml.numpy.random.rand(self.n_params) - 1.0)

    def s2_diagnostic(self) -> Optional[float]:
        """Placeholder: an external workflow can evaluate <S^2>. Not implemented here."""
        return None

    def prune_small_angles(self, params: qml.numpy.ndarray, threshold: float = 1e-3) -> qml.numpy.ndarray:
        """Zero-out angles with |value| < threshold (utility for user-side pruning)."""
        pruned = params.copy()
        mask = qml.numpy.abs(pruned) < threshold
        pruned = qml.numpy.where(mask, 0.0, pruned)
        return pruned

    def export_pauli_groups_for_measurement(self) -> List[List[Any]]:
        """Placeholder for measurement grouping export."""
        return []
