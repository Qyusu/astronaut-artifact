from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PCESPBAnsatz(BaseVQEAnsatz):
    """PC-ESPB: Parameter-Compressed Echoed SPB-DAX with Distance-Shell Sharing and Adiabatic Angle Ties.

    Palindromic echoed layer per block: H(+Θ/2) · F(+Θ) · H(−Θ/2),
    with H = U_loc · U_J · U_EX(shared) · U_EX(free) · U_DAX · U_EXP · U_SPB and F the same order.

    - Particle number and Sz preserved by construction (same-spin exchanges and singlet-style doubles).
    - Angles are real scalars. Alpha/beta angles are tied.
    - The structure and parameter count adapt to the molecular Hamiltonian size via get_* methods only.

    Hyperparameters (auto defaults aim for high accuracy with low parameter count):
    - L: number of echoed blocks. Default 'auto' -> 2 (3 when n_orb > 12; 1 when tiny: n_orb<=2 and electrons<=2).
    - jastrow_bins: distance shells for ZZ-Jastrow. Default 'auto' -> 2 (3 if n_orb>16).
    - dax_bins: number of density-assisted exchange bins. Default 'auto' -> 1 (2 if n_orb>8).
    - expander_degree: 1 or 2 regular expander. Default 'auto' -> 1 (2 if n_orb>6).
    - k_local: untied exchange edges per system scaling knob (top local edges). Default 1.
    - cap_K: global cap for untied exchange edges. Default 8, auto K_total = min(max(ceil(n_orb/6),1), cap_K).
    - deg_spb: max SPB quadruples per occupied pair. Default 'auto' -> 1.
    - spb_cap: global cap for SPB quadruples. Default min(4, max(1, n_orb//8)).
    - interleaved_spin: wires layout; True -> [α_p, β_p, α_{p+1}, β_{p+1}, ...]. Default True.

    Notes:
    - Preselection/ranking placeholders are deterministic and distance-based when integral data is unavailable.
    - Initialization of trainable params is external; HF state preparation is internal.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Any = "auto",
        jastrow_bins: Any = "auto",
        dax_bins: Any = "auto",
        expander_degree: Any = "auto",
        k_local: int = 1,
        cap_K: int = 8,
        deg_spb: Any = "auto",
        spb_cap: Optional[int] = None,
        interleaved_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_orb: int = max(1, self.n_qubits // 2)
        ne_total = int(self.hamiltonian.get_electrons())
        ne_active = int(self.hamiltonian.get_active_electrons())
        ne = ne_active if ne_active > 0 else ne_total
        self.n_alpha: int = ne // 2
        self.n_beta: int = ne - self.n_alpha

        # Hyperparameters
        self.interleaved_spin: bool = interleaved_spin
        self.L: int = self._auto_L(L)
        self.jastrow_bins: int = self._auto_jbins(jastrow_bins)
        self.dax_bins: int = self._auto_gbins(dax_bins)
        self.expander_degree: int = self._auto_expander(expander_degree)
        self.k_local: int = max(0, int(k_local))
        self.cap_K: int = max(1, int(cap_K))
        self.deg_spb: int = self._auto_deg_spb(deg_spb)
        self.spb_cap: int = (
            int(spb_cap)
            if spb_cap is not None and int(spb_cap) >= 0
            else max(1, min(4, self.n_orb // 8 if self.n_orb >= 8 else 1))
        )

        # Build selections (distance-shells, classes, expanders, etc.)
        (
            self.occ_orbs,
            self.virt_orbs,
            self.jastrow_pairs_by_bin,
            self.ex_free_edges,
            self.ex_shared_groups,
            self.dax_pairs_by_bin,
            self.spb_quads,
            self.expander_pairs,
        ) = self._select_structures()

        # Parameter layout per block
        # Order: phi_loc | chi_j | theta_ex_shared | theta_ex_free | kappa_dax | phi_exp | lambda_spb
        self._sizes: Dict[str, int] = {
            "phi_loc": self.n_orb,
            "chi_j": self.jastrow_bins,
            "theta_ex_shared": len(self.ex_shared_groups),
            "theta_ex_free": len(self.ex_free_edges),
            "kappa_dax": self.dax_bins,
            "phi_exp": 1,
            "lambda_spb": len(self.spb_quads),
        }
        self._order: List[str] = [
            "phi_loc",
            "chi_j",
            "theta_ex_shared",
            "theta_ex_free",
            "kappa_dax",
            "phi_exp",
            "lambda_spb",
        ]
        self._offsets: Dict[str, int] = {}
        off = 0
        for key in self._order:
            self._offsets[key] = off
            off += self._sizes[key]
        self.n_params_block: int = off
        self.n_params: int = self.L * self.n_params_block

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """PC-ESPB ansatz circuit with echoed palindromic blocks.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not reassign.
        """
        self._prepare_hf_state()

        for layer in range(self.L):
            base = layer * self.n_params_block
            # H(+Θ/2)
            self._apply_block(params=params, base=base, scale=0.5)
            # F(+Θ)
            self._apply_block(params=params, base=base, scale=1.0)
            # H(−Θ/2)
            self._apply_block(params=params, base=base, scale=-0.5)

    # -------------------- internal helpers --------------------
    def _w_alpha(self, p: int) -> int:
        return 2 * p if self.interleaved_spin else p

    def _w_beta(self, p: int) -> int:
        return 2 * p + 1 if self.interleaved_spin else p + self.n_orb

    def _prepare_hf_state(self) -> None:
        occ = qml.numpy.zeros(self.n_qubits, dtype=int)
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
        o = self._offsets
        # U_loc: spin-tied local phases
        for p in range(self.n_orb):
            phi = scale * params[base + o["phi_loc"] + p] * 0.5
            qml.RZ(phi=phi, wires=self._w_alpha(p))
            qml.RZ(phi=phi, wires=self._w_beta(p))

        # U_J: ZZ Jastrow by distance shells
        for d in range(self.jastrow_bins):
            chi = scale * params[base + o["chi_j"] + d]
            if d >= len(self.jastrow_pairs_by_bin):
                continue
            for (p, q) in self.jastrow_pairs_by_bin[d]:
                theta = chi / 2.0
                qml.IsingZZ(phi=theta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.IsingZZ(phi=theta, wires=[self._w_alpha(p), self._w_beta(q)])
                qml.IsingZZ(phi=theta, wires=[self._w_beta(p), self._w_alpha(q)])
                qml.IsingZZ(phi=theta, wires=[self._w_beta(p), self._w_beta(q)])

        # U_EX(shared): same-spin exchanges grouped by (class, distance-bin)
        for g_idx, group in enumerate(self.ex_shared_groups):
            theta = scale * params[base + o["theta_ex_shared"] + g_idx]
            for (p, q) in group["edges"]:
                qml.SingleExcitation(phi=theta, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.SingleExcitation(phi=theta, wires=[self._w_beta(p), self._w_beta(q)])

        # U_EX(free): top-ranked (here: nearest ring) untied edges
        for e_idx, (p, q) in enumerate(self.ex_free_edges):
            th = scale * params[base + o["theta_ex_free"] + e_idx]
            qml.SingleExcitation(phi=th, wires=[self._w_alpha(p), self._w_alpha(q)])
            qml.SingleExcitation(phi=th, wires=[self._w_beta(p), self._w_beta(q)])

        # U_DAX: density-assisted exchanges with shared κ per bin (factorized proxy)
        for b in range(self.dax_bins):
            if b >= len(self.dax_pairs_by_bin):
                continue
            kappa = scale * params[base + o["kappa_dax"] + b]
            for (p, q) in self.dax_pairs_by_bin[b]:
                qml.SingleExcitation(phi=kappa, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.SingleExcitation(phi=kappa, wires=[self._w_beta(p), self._w_beta(q)])

        # U_EXP: expander matching with shared φ_exp
        if self._sizes["phi_exp"] > 0:
            phi_exp = scale * params[base + o["phi_exp"]]
            for (p, q) in self.expander_pairs:
                qml.SingleExcitation(phi=phi_exp, wires=[self._w_alpha(p), self._w_alpha(q)])
                qml.SingleExcitation(phi=phi_exp, wires=[self._w_beta(p), self._w_beta(q)])

        # U_SPB: sparse singlet pair-breaking doubles (cross-spin ±λ)
        for s_idx, (i, j, a, b) in enumerate(self.spb_quads):
            lam = scale * params[base + o["lambda_spb"] + s_idx]
            qml.DoubleExcitation(phi=lam, wires=[self._w_alpha(i), self._w_beta(j), self._w_alpha(a), self._w_beta(b)])
            qml.DoubleExcitation(phi=-lam, wires=[self._w_beta(i), self._w_alpha(j), self._w_beta(a), self._w_alpha(b)])

    # -------------------- structure selection (deterministic, distance-based) --------------------
    def _auto_L(self, L: Any) -> int:
        if isinstance(L, int) and L >= 1:
            return L
        if self.n_orb <= 2 and (self.n_alpha + self.n_beta) <= 2:
            return 1
        if self.n_orb > 12:
            return 3
        return 2

    def _auto_jbins(self, jastrow_bins: Any) -> int:
        if isinstance(jastrow_bins, int) and jastrow_bins >= 1:
            return jastrow_bins
        return 3 if self.n_orb > 16 else 2

    def _auto_gbins(self, dax_bins: Any) -> int:
        if isinstance(dax_bins, int) and dax_bins >= 1:
            return dax_bins
        return 2 if self.n_orb > 8 else 1

    def _auto_expander(self, expander_degree: Any) -> int:
        if isinstance(expander_degree, int) and expander_degree >= 1:
            return min(2, expander_degree)
        return 2 if self.n_orb > 6 else 1

    def _auto_deg_spb(self, deg_spb: Any) -> int:
        if isinstance(deg_spb, int) and deg_spb >= 0:
            return deg_spb
        return 1

    def _select_structures(
        self,
    ) -> Tuple[List[int], List[int], List[List[Tuple[int, int]]], List[Tuple[int, int]], List[Dict[str, Any]], List[List[Tuple[int, int]]], List[Tuple[int, int, int, int]], List[Tuple[int, int]]]:
        n = self.n_orb
        # Occupied/virtual partition (closed-shell heuristic)
        n_occ = min(self.n_alpha, self.n_beta, n)
        occ_orbs = list(range(n_occ))
        virt_orbs = list(range(n_occ, n))

        # All unique pairs (p<q) and distance shells for Jastrow
        all_pairs: List[Tuple[int, int]] = []
        for p in range(n):
            for q in range(p + 1, n):
                all_pairs.append((p, q))
        j_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.jastrow_bins)]
        if n > 1:
            max_d = n - 1
            for (p, q) in all_pairs:
                d = q - p
                b = min(self.jastrow_bins - 1, (d - 1) * self.jastrow_bins // max_d)
                j_bins[b].append((p, q))

        # Untied exchange edges: ring neighbors, capped globally
        ring_edges: List[Tuple[int, int]] = []
        if n > 1:
            for p in range(n):
                q = (p + 1) % n
                if p < q:
                    ring_edges.append((p, q))
        K_total = min(max((n + 5) // 6, 1), self.cap_K)
        ex_free_edges = ring_edges[:K_total]

        # Classify pairs into OO, OV, VV and distance-bins for shared groups; exclude ex_free_edges
        def pair_class(p: int, q: int) -> str:
            in_occ_p = p < n_occ
            in_occ_q = q < n_occ
            if in_occ_p and in_occ_q:
                return "OO"
            if (in_occ_p and not in_occ_q) or (not in_occ_p and in_occ_q):
                return "OV"
            return "VV"

        free_set = set(ex_free_edges)
        # Build shared groups
        shared_groups: List[Dict[str, Any]] = []
        for cls in ("OO", "OV", "VV"):
            # collect all pairs in this class by bins
            cls_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.jastrow_bins)]
            for (p, q) in all_pairs:
                if (p, q) in free_set:
                    continue
                if pair_class(p, q) != cls:
                    continue
                if n > 1:
                    max_d = n - 1
                    d = q - p
                    b = min(self.jastrow_bins - 1, (d - 1) * self.jastrow_bins // max_d)
                else:
                    b = 0
                cls_bins[b].append((p, q))
            for b in range(self.jastrow_bins):
                if cls_bins[b]:
                    shared_groups.append({"class": cls, "bin": b, "edges": cls_bins[b]})

        # DAX bins: reuse near/far exchange-like pairs
        dax_bins: List[List[Tuple[int, int]]] = [[] for _ in range(self.dax_bins)]
        if self.dax_bins >= 1:
            # near: ring edges; far: skip-2 edges
            dax_bins[0] = ring_edges.copy()
            if self.dax_bins >= 2 and n > 2:
                far_edges: List[Tuple[int, int]] = []
                for p in range(n):
                    q = (p + 2) % n
                    if p < q:
                        far_edges.append((p, q))
                dax_bins[1] = far_edges[: max(0, len(far_edges) // 2)]

        # SPB quadruples: from occupied pairs to virtual pairs, capped globally and per-pair via deg_spb
        spb_quads: List[Tuple[int, int, int, int]] = []
        if len(occ_orbs) >= 2 and len(virt_orbs) >= 2:
            for ii in range(len(occ_orbs)):
                for jj in range(ii + 1, len(occ_orbs)):
                    i, j = occ_orbs[ii], occ_orbs[jj]
                    added = 0
                    for a_idx in range(len(virt_orbs)):
                        if len(spb_quads) >= self.spb_cap:
                            break
                        for b_idx in range(a_idx + 1, len(virt_orbs)):
                            if len(spb_quads) >= self.spb_cap:
                                break
                            if added >= self.deg_spb:
                                break
                            a, b = virt_orbs[a_idx], virt_orbs[b_idx]
                            spb_quads.append((i, j, a, b))
                            added += 1
                if len(spb_quads) >= self.spb_cap:
                    break

        # Expander pairs: 1-regular (plus optional second matching)
        expander_pairs: List[Tuple[int, int]] = []
        if n > 1:
            step = max(1, n // 2)
            for p in range(n // 2):
                q = (p + step) % n
                if p < q:
                    expander_pairs.append((p, q))
            if self.expander_degree >= 2:
                for p in range(n // 2):
                    q = (p + step + 1) % n
                    pair = (min(p, q), max(p, q))
                    if pair not in expander_pairs and pair[0] != pair[1]:
                        expander_pairs.append(pair)

        return occ_orbs, virt_orbs, j_bins, ex_free_edges, shared_groups, dax_bins, spb_quads, expander_pairs

    # -------------------- optional utilities --------------------
    def init_parameters(self, seed: Optional[int] = 1234) -> qml.numpy.ndarray:
        """Heuristic initializer: small angles with block-wise scaling.
        Returns an array of shape (n_params,) suitable to start optimization.
        """
        if seed is not None:
            qml.numpy.random.seed(int(seed))
        w = qml.numpy.zeros(self.n_params)
        for layer in range(self.L):
            base = layer * self.n_params_block
            # local phases ~ 0.02
            if self._sizes["phi_loc"]:
                w[base + self._offsets["phi_loc"] : base + self._offsets["phi_loc"] + self._sizes["phi_loc"]] = 0.02
            # jastrow ~ 0.03 (near) / 0.02 (far)
            for d in range(self.jastrow_bins):
                val = 0.03 if d == 0 else 0.02
                w[base + self._offsets["chi_j"] + d] = val
            # exchange shared ~ 0.04 for near bins, 0.02 otherwise
            for g_idx, group in enumerate(self.ex_shared_groups):
                val = 0.04 if group.get("bin", 0) == 0 else 0.02
                w[base + self._offsets["theta_ex_shared"] + g_idx] = val
            # exchange free ~ small random in [-0.05,0.05]
            for e_idx in range(self._sizes["theta_ex_free"]):
                w[base + self._offsets["theta_ex_free"] + e_idx] = 0.05 * (2.0 * qml.numpy.random.rand() - 1.0)
            # DAX ~ 0.02
            for b in range(self.dax_bins):
                w[base + self._offsets["kappa_dax"] + b] = 0.02
            # expander small ~0.015
            if self._sizes["phi_exp"]:
                w[base + self._offsets["phi_exp"]] = 0.015
            # SPB ~ -0.02 (stabilizing sign)
            for s_idx in range(self._sizes["lambda_spb"]):
                w[base + self._offsets["lambda_spb"] + s_idx] = -0.02
        return w
