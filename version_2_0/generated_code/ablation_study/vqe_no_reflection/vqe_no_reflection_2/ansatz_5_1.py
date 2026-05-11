from typing import cast, List, Tuple, Optional, Sequence, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import warnings

# Suppress specific NumPy 2.0 deprecation warning without altering logic
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    message=r".*__array_wrap__ must accept context and return_scalar.*",
)


class IREPDEPDDBHT(BaseVQEAnsatz):
    """IR-EPD-DB-HT: Irrep-Aware Echoed Pair-Double Dual-Backbone with Heterogeneous Mixer and Staggered Twists.

    Layer structure per Idea:
        U_layer = U_relax · U_bb1 · U_mix · U_bb2 (applied in this code order).

    Hyperparameters (with defaults):
        - L: number of layers (default 2)
        - rho_mix: mixer density factor K = round(rho_mix * |occ|) (default 2.0)
        - orbital_energies: optional list of RHF spatial orbital energies (length = n_orbitals)
        - eri_diag: optional 2D array-like (n_orbitals x n_orbitals) for (pq||pq)
        - irrep_labels: optional list of symmetry irrep labels per spatial orbital (length = n_orbitals)

    Notes:
        - The ansatz preserves particle number and spin by applying identical two-qubit operations
          on alpha/beta wires and only diagonal ZZ and XY-type couplings.
        - The Hartree-Fock reference state is prepared automatically.
        - Parameter indexing: per layer we use 6 scalars then |occ| chi-parameters then |E_ov| mixer alphas.
          Scalars in order: gamma_occ, gamma_vir, theta_c_offset, phi_even_offset, phi_odd_offset, zeta.
          The total angles used are: theta_c = pi/4 + theta_c_offset; phi_even = pi/4 + phi_even_offset; phi_odd = pi/4 + phi_odd_offset.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        rho_mix: float = 2.0,
        orbital_energies: Optional[Sequence[float]] = None,
        eri_diag: Optional[Sequence[Sequence[float]]] = None,
        irrep_labels: Optional[Sequence[object]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core system sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin: int = self.n_qubits  # spin orbitals assumed equal to required qubits
        self.n_orbitals: int = n_spin // 2  # number of spatial orbitals

        # Electrons (prefer active electrons if available)
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = int(self.hamiltonian.get_electrons())
        nelec = max(nelec, 0)
        self.n_docc: int = min(self.n_orbitals, nelec // 2)  # RHF-doubly occupied count

        # Spatial orbital partitions
        self.occ: List[int] = list(range(self.n_docc))
        self.vir: List[int] = list(range(self.n_docc, self.n_orbitals))

        # Optional chemical data
        self.orbital_energies: Optional[List[float]] = list(orbital_energies) if orbital_energies is not None else None
        self.eri_diag: Optional[List[List[float]]] = [list(row) for row in eri_diag] if eri_diag is not None else None
        self.irrep_labels: Optional[List[object]] = list(irrep_labels) if irrep_labels is not None else None

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.rho_mix: float = float(rho_mix) if rho_mix is not None else 2.0

        # Precompute structures
        self._occ_pairs: List[Tuple[int, int]] = self._build_disjoint_pairs(self.occ)
        self._vir_pairs: List[Tuple[int, int]] = self._build_disjoint_pairs(self.vir)
        self._weights: Dict[Tuple[int, int], float] = self._build_weights()
        self._q1_for_p, self._q2_for_p = self._build_dual_backbone_matchings()
        self._Eov_edges: List[Tuple[int, int]] = self._build_mixer_edges()

        # Parameter bookkeeping
        self._n_occ: int = len(self.occ)
        self._n_Eov: int = len(self._Eov_edges)
        self._per_layer_params: int = 6 + self._n_occ + self._n_Eov
        self.n_params: int = self.L * self._per_layer_params

    # -------------------- internal helpers --------------------
    def _alpha_wire(self, p: int) -> int:
        return p

    def _beta_wire(self, p: int) -> int:
        return p + self.n_orbitals

    def _same_irrep(self, p: int, q: int) -> bool:
        if self.irrep_labels is None:
            return True
        if p < 0 or q < 0 or p >= self.n_orbitals or q >= self.n_orbitals:
            return True
        return self.irrep_labels[p] == self.irrep_labels[q]

    def _build_disjoint_pairs(self, indices: List[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for i in range(0, len(indices) - 1, 2):
            pairs.append((indices[i], indices[i + 1]))
        return pairs

    def _build_weights(self) -> Dict[Tuple[int, int], float]:
        # MP2-like proxy weights: w_pq = |(pq||pq)| / max(|eps_q - eps_p|, eps)
        eps = 1e-3
        weights: Dict[Tuple[int, int], float] = {}
        for p in self.occ:
            for q in self.vir:
                num = 1.0
                den = 1.0
                if self.eri_diag is not None:
                    try:
                        num = abs(float(self.eri_diag[p][q]))
                    except Exception:
                        num = 1.0
                if self.orbital_energies is not None:
                    try:
                        den = max(abs(float(self.orbital_energies[q]) - float(self.orbital_energies[p])), eps)
                    except Exception:
                        den = 1.0
                w = num / den
                w = float(w) if math.isfinite(w) else 1.0
                weights[(p, q)] = max(w, 0.0)
        return weights

    def _greedy_matching(self, available_q: List[int]) -> Tuple[Dict[int, int], List[int]]:
        # Build a disjoint matching p -> q from occ to available virtuals, preferring in-irrep edges by weight.
        used_q: set = set()
        match: Dict[int, int] = {}
        # Precompute best candidates for each p
        for p in self.occ:
            # First, same irrep
            candidates_same = [q for q in available_q if self._same_irrep(p, q) and (p, q) in self._weights and q not in used_q]
            q_choice = None
            if len(candidates_same) > 0:
                q_choice = max(candidates_same, key=lambda qx: self._weights.get((p, qx), 0.0))
            else:
                # Fallback: ignore irrep
                candidates_all = [q for q in available_q if (p, q) in self._weights and q not in used_q]
                if len(candidates_all) > 0:
                    q_choice = max(candidates_all, key=lambda qx: self._weights.get((p, qx), 0.0))
            if q_choice is not None:
                match[p] = int(q_choice)
                used_q.add(int(q_choice))
        return match, list(used_q)

    def _build_dual_backbone_matchings(self) -> Tuple[List[Optional[int]], List[Optional[int]]]:
        # First matching
        q_avail1 = list(self.vir)
        m1, used_q1 = self._greedy_matching(q_avail1)
        # Second matching on remaining q (disjoint from first)
        q_avail2 = [q for q in self.vir if q not in set(used_q1)]
        m2, used_q2 = self._greedy_matching(q_avail2)

        q1_for_p: List[Optional[int]] = [m1.get(p, None) for p in self.occ]
        q2_for_p: List[Optional[int]] = [m2.get(p, None) for p in self.occ]

        # If some p remain unmatched in m2 and there exist any virtuals, allow reuse as a last resort
        unused_ps = [p for p in self.occ if m2.get(p, None) is None]
        if len(unused_ps) > 0 and len(self.vir) > 0:
            for p in unused_ps:
                # Prefer in-irrep best overall
                same_irrep_qs = [q for q in self.vir if self._same_irrep(p, q)]
                if len(same_irrep_qs) > 0:
                    q_best = max(same_irrep_qs, key=lambda qx: self._weights.get((p, qx), 0.0))
                else:
                    q_best = max(self.vir, key=lambda qx: self._weights.get((p, qx), 0.0))
                q2_for_p[self.occ.index(p)] = int(q_best)

        return q1_for_p, q2_for_p

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        # Select top-K in-irrep edges by weight
        edges_all: List[Tuple[int, int, float]] = []
        for p in self.occ:
            for q in self.vir:
                if self._same_irrep(p, q):
                    edges_all.append((p, q, self._weights.get((p, q), 0.0)))
        # Sort by weight desc
        edges_all.sort(key=lambda x: x[2], reverse=True)
        K = max(1, int(round(self.rho_mix * max(1, len(self.occ)))))
        K = min(K, len(edges_all)) if len(edges_all) > 0 else 0
        selected = edges_all[:K]
        return [(p, q) for (p, q, _w) in selected]

    # -------------------- gate macros --------------------
    def _U_XY_pair(self, w1: int, w2: int, theta: float) -> None:
        # exp[-i (theta/2)(XX+YY)] = IsingXX(theta) · IsingYY(theta)
        qml.IsingXX(phi=theta, wires=(w1, w2))
        qml.IsingYY(phi=theta, wires=(w1, w2))

    def _U_TXY_pair(self, w1: int, w2: int, theta: float, phi: float) -> None:
        # exp[-i (theta/2)(cos(phi) XX + sin(phi) YY)] = IsingXX(theta cos phi) · IsingYY(theta sin phi)
        c = qml.math.cos(phi)
        s = qml.math.sin(phi)
        qml.IsingXX(phi=theta * c, wires=(w1, w2))
        qml.IsingYY(phi=theta * s, wires=(w1, w2))

    def _RZZ(self, w1: int, w2: int, kappa: float) -> None:
        # exp[-i (kappa/2) ZZ] = IsingZZ(kappa)
        qml.IsingZZ(phi=kappa, wires=(w1, w2))

    # -------------------- main circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IR-EPD-DB-HT ansatz.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Per-layer layout:
                [gamma_occ, gamma_vir, theta_c_offset, phi_even_offset, phi_odd_offset, zeta,
                 chi_0..chi_{|occ|-1}, alpha_0..alpha_{|Eov|-1}]
        """
        qnp = qml.numpy

        # Prepare RHF |HF> by flipping doubly occupied alpha/beta wires
        for p in self.occ:
            qml.PauliX(wires=self._alpha_wire(p))
            qml.PauliX(wires=self._beta_wire(p))

        if self.n_orbitals <= 0 or len(self.occ) == 0:
            return

        # Iterate layers
        for l in range(self.L):
            base = l * self._per_layer_params
            gamma_occ = params[base + 0]
            gamma_vir = params[base + 1]
            theta_c = qnp.pi / 4.0 + params[base + 2]
            phi_even = qnp.pi / 4.0 + params[base + 3]
            phi_odd = qnp.pi / 4.0 + params[base + 4]
            zeta = params[base + 5]

            chi_start = base + 6
            alpha_start = chi_start + self._n_occ

            # Intra-space relaxations (disjoint, identical on alpha/beta)
            for (i, j) in self._occ_pairs:
                self._U_XY_pair(self._alpha_wire(i), self._alpha_wire(j), gamma_occ)
                self._U_XY_pair(self._beta_wire(i), self._beta_wire(j), gamma_occ)
            for (u, v) in self._vir_pairs:
                self._U_XY_pair(self._alpha_wire(u), self._alpha_wire(v), gamma_vir)
                self._U_XY_pair(self._beta_wire(u), self._beta_wire(v), gamma_vir)

            # Backbone M^(1) with twisted EPD
            for idx_p, p in enumerate(self.occ):
                q1 = self._q1_for_p[idx_p]
                if q1 is None:
                    continue
                chi_p = params[chi_start + idx_p]
                phi = phi_even if (p % 2 == 0) else phi_odd
                # Echo pre
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), chi_p)
                self._RZZ(self._alpha_wire(q1), self._beta_wire(q1), chi_p)
                # Twisted XY coupler (alpha/beta)
                self._U_TXY_pair(self._alpha_wire(p), self._alpha_wire(q1), theta_c, phi)
                self._U_TXY_pair(self._beta_wire(p), self._beta_wire(q1), theta_c, phi)
                # Echo post (inverse)
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), -chi_p)
                self._RZZ(self._alpha_wire(q1), self._beta_wire(q1), -chi_p)

            # Micro‑Jastrow echo + per-edge heterogeneous mixer
            if len(self._Eov_edges) > 0:
                # Pre-echo
                for (p, q) in self._Eov_edges:
                    self._RZZ(self._alpha_wire(p), self._alpha_wire(q), zeta)
                    self._RZZ(self._beta_wire(p), self._beta_wire(q), zeta)
                # Mixer XY per edge
                for k, (p, q) in enumerate(self._Eov_edges):
                    alpha_pq = params[alpha_start + k]
                    self._U_XY_pair(self._alpha_wire(p), self._alpha_wire(q), alpha_pq)
                    self._U_XY_pair(self._beta_wire(p), self._beta_wire(q), alpha_pq)
                # Post-echo (inverse)
                for (p, q) in self._Eov_edges:
                    self._RZZ(self._alpha_wire(p), self._alpha_wire(q), -zeta)
                    self._RZZ(self._beta_wire(p), self._beta_wire(q), -zeta)

            # Backbone M^(2) with shared parameters
            for idx_p, p in enumerate(self.occ):
                q2 = self._q2_for_p[idx_p]
                if q2 is None:
                    continue
                chi_p = params[chi_start + idx_p]
                phi = phi_even if (p % 2 == 0) else phi_odd
                # Echo pre
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), chi_p)
                self._RZZ(self._alpha_wire(q2), self._beta_wire(q2), chi_p)
                # Twisted XY coupler
                self._U_TXY_pair(self._alpha_wire(p), self._alpha_wire(q2), theta_c, phi)
                self._U_TXY_pair(self._beta_wire(p), self._beta_wire(q2), theta_c, phi)
                # Echo post (inverse)
                self._RZZ(self._alpha_wire(p), self._beta_wire(p), -chi_p)
                self._RZZ(self._alpha_wire(q2), self._beta_wire(q2), -chi_p)
