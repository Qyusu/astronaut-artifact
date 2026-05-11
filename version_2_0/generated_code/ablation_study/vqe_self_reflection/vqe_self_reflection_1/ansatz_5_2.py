from typing import cast, Dict, List, Optional, Tuple

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PC_SEED_EXP_GEM_RDelta_ME(BaseVQEAnsatz):
    """PC‑SEED‑EXP‑GEM‑RΔ‑ME (final refined)

    Seeded expander with echoed H/F blocks, banded/background XY, shared EX shells
    with a few top-K free edges, geminal–Jastrow micro‑echo, and Δ‑binned SPB rings.

    Defaults favor high trainability with compact shared parameters and small angles.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        # Seeded expander (fixed angles)
        seed_s1: float = 0.12,
        seed_s2: float = 0.06,
        # Background/expander structure
        w_band: int = 2,  # background XY band width for U_EXP (distance <= w_band)
        ex_shells: int = 2,  # number of shared EX shells for distances > w_band
        topk_ex_free: int = 1,  # number of long-range EX edges with free angles
        # Jastrow ZZ shells
        jastrow_shells: int = 2,
        # Geminal controls
        k_gem: Optional[int] = None,  # number of neighbor pair-geminal edges
        # SPB Δ-ring controls
        spb_per_occ: int = 2,
        delta_threshold: int = 2,
        # Optional template ring block (XY ring, shared per layer)
        use_tpl: bool = False,
        tpl_layers: int = 0,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        if n_spin_orb != self.n_qubits:
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)
        nelec: int = self.hamiltonian.get_electrons()
        self.n_alpha: int = (nelec + 1) // 2
        self.n_beta: int = nelec // 2
        self.occ_spatial: int = int(min(self.n_spatial, self.n_alpha))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.seed_s1: float = float(seed_s1)
        self.seed_s2: float = float(seed_s2)
        self.w_band: int = max(0, int(w_band))
        self.ex_shells: int = max(0, int(ex_shells))
        self.topk_ex_free: int = max(0, int(topk_ex_free))
        self.jastrow_shells: int = max(0, int(jastrow_shells))
        self.spb_per_occ: int = max(0, int(spb_per_occ))
        self.delta_threshold: int = max(0, int(delta_threshold))
        self.use_tpl: bool = bool(use_tpl)
        self.tpl_layers: int = max(0, int(tpl_layers)) if self.use_tpl else 0

        # Wire helpers (interleaved spin ordering)
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Structure sets
        self.edges_by_distance: Dict[int, List[Tuple[int, int]]] = self._build_edges_by_distance()
        self.exp_edges_spatial: List[Tuple[int, int]] = self._build_exp_edges()
        (
            self.ex_edges_shells,
            self.ex_edges_free,
        ) = self._build_ex_shells_and_free()
        self.gem_edges_spatial: List[Tuple[int, int]] = self._build_gem_edges(k_gem)
        self.jastrow_pairs_by_d: Dict[int, List[Tuple[int, int]]] = self._build_jastrow_pairs()
        self.spb_pairs_low, self.spb_pairs_high = self._build_spb_pairs()

        # Parameter bookkeeping
        # Optional template block params: one shared angle per template layer
        self._tpl_len = self.tpl_layers if self.use_tpl else 0

        # Per-layer parameter group lengths
        loc_len = self.n_spatial  # U_loc: per spatial orbital, tied across spins
        jastrow_len = self.jastrow_shells  # U_BG/J shells
        exp_len = 1  # shared expander angle
        ex_shared_len = self.ex_shells  # shared by shells
        ex_free_len = len(self.ex_edges_free)  # top-K free EX angles
        gem_len = len(self.gem_edges_spatial)  # per selected geminal edge
        spb_len = 2  # lowΔ, highΔ

        self._per_layer_slices = {
            "loc_len": loc_len,
            "jastrow_len": jastrow_len,
            "exp_len": exp_len,
            "ex_shared_len": ex_shared_len,
            "ex_free_len": ex_free_len,
            "gem_len": gem_len,
            "spb_len": spb_len,
        }
        per_layer_len = (
            loc_len
            + jastrow_len
            + exp_len
            + ex_shared_len
            + ex_free_len
            + gem_len
            + spb_len
        )
        self._per_layer_len = per_layer_len

        # Total number of trainable parameters
        self.n_params = self._tpl_len + self.layers * per_layer_len

    # ---------- structure builders ----------
    def _build_edges_by_distance(self) -> Dict[int, List[Tuple[int, int]]]:
        edges: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.n_spatial):
            lst: List[Tuple[int, int]] = []
            for p in range(self.n_spatial - d):
                q = p + d
                lst.append((p, q))
            edges[d] = lst
        return edges

    def _build_exp_edges(self) -> List[Tuple[int, int]]:
        # Background banded edges with distances <= w_band
        edges: List[Tuple[int, int]] = []
        if self.w_band <= 0:
            return edges
        for d in range(1, min(self.w_band, self.n_spatial - 1) + 1):
            edges.extend(self.edges_by_distance.get(d, []))
        return edges

    def _build_ex_shells_and_free(self) -> Tuple[List[List[Tuple[int, int]]], List[Tuple[int, int]]]:
        # Candidate edges beyond the band
        candidates: List[Tuple[int, int, int]] = []  # (p,q,d)
        for d in range(self.w_band + 1, self.n_spatial):
            for (p, q) in self.edges_by_distance.get(d, []):
                candidates.append((p, q, d))
        # Sort by distance ascending for shells
        candidates.sort(key=lambda t: (t[2], t[0], t[1]))
        edges_all = [(p, q) for (p, q, _d) in candidates]

        # Partition into ex_shells groups of roughly equal size
        shells: List[List[Tuple[int, int]]] = [[] for _ in range(self.ex_shells)] if self.ex_shells > 0 else []
        if self.ex_shells > 0 and edges_all:
            for idx, e in enumerate(edges_all):
                shells[idx % self.ex_shells].append(e)

        # Top-K free edges: prefer largest distances
        free: List[Tuple[int, int]] = []
        if self.topk_ex_free > 0 and candidates:
            candidates_desc = sorted(candidates, key=lambda t: (-t[2], t[0], t[1]))
            seen = set()
            for (p, q, _d) in candidates_desc:
                if (p, q) not in seen:
                    free.append((p, q))
                    seen.add((p, q))
                    if len(free) >= self.topk_ex_free:
                        break
        return shells, free

    def _build_gem_edges(self, k_gem: Optional[int]) -> List[Tuple[int, int]]:
        # Choose neighbor geminal pairs
        if k_gem is None:
            K = min(1, max(0, self.n_spatial - 1))
        else:
            K = int(max(0, min(k_gem, max(0, self.n_spatial - 1))))
        edges: List[Tuple[int, int]] = []
        for p in range(self.n_spatial - 1):
            if len(edges) >= K:
                break
            edges.append((p, p + 1))
        return edges

    def _build_jastrow_pairs(self) -> Dict[int, List[Tuple[int, int]]]:
        pairs: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.jastrow_shells + 1):
            lst: List[Tuple[int, int]] = []
            for p in range(self.n_spatial - d):
                q = p + d
                lst.append((p, q))
            pairs[d] = lst
        return pairs

    def _build_spb_pairs(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        occ = list(range(self.occ_spatial))
        virt = list(range(self.occ_spatial, self.n_spatial))
        low: List[Tuple[int, int]] = []
        high: List[Tuple[int, int]] = []
        for i in occ:
            cnt = 0
            for a in virt:
                delta = abs(a - i)
                if delta <= self.delta_threshold:
                    low.append((i, a))
                else:
                    high.append((i, a))
                cnt += 1
                if cnt >= self.spb_per_occ:
                    break
        return low, high

    # ---------- quantum subroutines ----------
    def _prepare_hf(self) -> None:
        # Prepare Hartree-Fock occupation for interleaved spin ordering
        state = np.zeros(self.n_qubits, dtype=int)
        for p in range(min(self.n_spatial, self.n_alpha)):
            a = self.alpha(p)
            if a < self.n_qubits:
                state[a] = 1
        for p in range(min(self.n_spatial, self.n_beta)):
            b = self.beta(p)
            if b < self.n_qubits:
                state[b] = 1
        qml.BasisState(state=qml.numpy.array(state, dtype=int), wires=list(range(self.n_qubits)))

    def _apply_seed(self) -> None:
        # Two disjoint same-spin matchings with fixed shared angles
        phi1 = -2.0 * self.seed_s1
        phi2 = -2.0 * self.seed_s2
        # Matching 1: (0,1), (2,3), ... in spatial index
        for i in range(0, self.n_spatial - 1, 2):
            qml.IsingXY(phi=phi1, wires=[self.alpha(i), self.alpha(i + 1)])
            qml.IsingXY(phi=phi1, wires=[self.beta(i), self.beta(i + 1)])
        # Matching 2: (1,2), (3,4), ...
        for i in range(1, self.n_spatial - 1, 2):
            qml.IsingXY(phi=phi2, wires=[self.alpha(i), self.alpha(i + 1)])
            qml.IsingXY(phi=phi2, wires=[self.beta(i), self.beta(i + 1)])

    def _apply_U_tpl(self, phi_tpl: float) -> None:
        # Optional template XY band (ring/chain) with shared angle
        if not self.use_tpl or self.tpl_layers <= 0:
            return
        phi_xy = -2.0 * phi_tpl
        for (p, q) in self.exp_edges_spatial:
            qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])

    def _apply_U_loc(self, thetas: qml.numpy.ndarray) -> None:
        # Local Z-phase rotations per spatial orbital, tied across spins
        for p in range(self.n_spatial):
            th = thetas[p]
            qml.RZ(phi=th, wires=self.alpha(p))
            qml.RZ(phi=th, wires=self.beta(p))

    def _apply_U_BG(self, chis: List[float], scale: float) -> None:
        # Background Jastrow: four ZZ terms for each pair (p,q)
        if self.jastrow_shells <= 0:
            return
        for d in range(1, self.jastrow_shells + 1):
            chi = chis[d - 1]
            phi = -0.5 * chi * scale  # IsingZZ(phi) = exp(i phi/2 Z.Z) -> phi=-chi/2 for exp(-i chi/4 Z.Z)
            for (p, q) in self.jastrow_pairs_by_d.get(d, []):
                qml.IsingZZ(phi=phi, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self.alpha(p), self.beta(q)])
                qml.IsingZZ(phi=phi, wires=[self.beta(p), self.alpha(q)])
                qml.IsingZZ(phi=phi, wires=[self.beta(p), self.beta(q)])

    def _apply_U_EXP(self, phi_exp: float) -> None:
        if not self.exp_edges_spatial:
            return
        phi_xy = -2.0 * phi_exp
        for (p, q) in self.exp_edges_spatial:
            qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])

    def _apply_U_EX_shared(self, thetas_shared: qml.numpy.ndarray, free_edges: List[Tuple[int, int]]) -> None:
        if self.ex_shells <= 0:
            return
        free_set = set(free_edges)
        for s in range(self.ex_shells):
            phi_xy = -2.0 * thetas_shared[s]
            for (p, q) in self.ex_edges_shells[s]:
                if (p, q) in free_set:
                    continue
                qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])

    def _apply_U_EX_free(self, thetas_free: qml.numpy.ndarray) -> None:
        for idx, (p, q) in enumerate(self.ex_edges_free):
            phi_xy = -2.0 * thetas_free[idx]
            qml.IsingXY(phi=phi_xy, wires=[self.alpha(p), self.alpha(q)])
            qml.IsingXY(phi=phi_xy, wires=[self.beta(p), self.beta(q)])

    def _apply_U_gem(self, varthetas: qml.numpy.ndarray, sign: float, half: bool) -> None:
        if not self.gem_edges_spatial:
            return
        scl = 0.5 if half else 1.0
        for idx, (p, q) in enumerate(self.gem_edges_spatial):
            phi = sign * scl * varthetas[idx]
            qml.DoubleExcitation(phi=phi, wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)])

    def _apply_U_SPB(self, lam_low: float, lam_high: float) -> None:
        # Same-spin single excitations tied across spins, Δ-binned
        for (i, a) in self.spb_pairs_low:
            qml.SingleExcitation(phi=lam_low, wires=[self.alpha(i), self.alpha(a)])
            qml.SingleExcitation(phi=lam_low, wires=[self.beta(i), self.beta(a)])
        for (i, a) in self.spb_pairs_high:
            qml.SingleExcitation(phi=lam_high, wires=[self.alpha(i), self.alpha(a)])
            qml.SingleExcitation(phi=lam_high, wires=[self.beta(i), self.beta(a)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PC‑SEED‑EXP‑GEM‑RΔ‑ME ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note: Do not reassign 'params'. Access by index.
        """
        # Prepare HF reference
        self._prepare_hf()

        # Seeded expander (fixed angles)
        self._apply_seed()

        # Optional template ring blocks before echoed layers
        off = 0
        for _ in range(self._tpl_len):
            phi_tpl = params[off]
            self._apply_U_tpl(phi_tpl=phi_tpl)
            off += 1

        # Echoed H/F layers
        per = self._per_layer_len
        for layer in range(self.layers):
            base = off + layer * per
            idx = base

            # U_loc locals
            loc_len = self._per_layer_slices["loc_len"]
            p_loc = params[idx : idx + loc_len]
            idx += loc_len

            # Jastrow shells
            jastrow_len = self._per_layer_slices["jastrow_len"]
            p_chi = params[idx : idx + jastrow_len]
            idx += jastrow_len

            # Expander shared
            phi_exp = params[idx]
            idx += 1

            # EX shared shells
            ex_shared_len = self._per_layer_slices["ex_shared_len"]
            p_ex_shared = params[idx : idx + ex_shared_len]
            idx += ex_shared_len

            # EX free
            ex_free_len = self._per_layer_slices["ex_free_len"]
            p_ex_free = params[idx : idx + ex_free_len]
            idx += ex_free_len

            # Geminal params
            gem_len = self._per_layer_slices["gem_len"]
            p_gem = params[idx : idx + gem_len]
            idx += gem_len

            # SPB Δ bins
            lam_low = params[idx]
            lam_high = params[idx + 1]
            idx += 2

            # H(+Θ/2)
            self._apply_U_loc(p_loc)
            if self.jastrow_shells > 0:
                self._apply_U_BG(chis=[p_chi[d] for d in range(jastrow_len)], scale=0.5)

            # F(+Θ)
            self._apply_U_EXP(phi_exp)
            if self.ex_shells > 0:
                self._apply_U_EX_shared(thetas_shared=p_ex_shared, free_edges=self.ex_edges_free)
            if len(self.ex_edges_free) > 0:
                self._apply_U_EX_free(thetas_free=p_ex_free)

            # MGJ micro-echo: geminal and background Jastrow
            if len(self.gem_edges_spatial) > 0 and gem_len > 0:
                # +ϑ/2
                self._apply_U_gem(varthetas=p_gem, sign=+1.0, half=True)
                # +χ/2
                if self.jastrow_shells > 0:
                    self._apply_U_BG(chis=[p_chi[d] for d in range(jastrow_len)], scale=0.5)
                # -ϑ
                self._apply_U_gem(varthetas=p_gem, sign=-1.0, half=False)
                # +χ/2
                if self.jastrow_shells > 0:
                    self._apply_U_BG(chis=[p_chi[d] for d in range(jastrow_len)], scale=0.5)
                # +ϑ/2
                self._apply_U_gem(varthetas=p_gem, sign=+1.0, half=True)

            # SPB Δ-ring
            self._apply_U_SPB(lam_low=lam_low, lam_high=lam_high)

            # H(-Θ/2)
            if self.jastrow_shells > 0:
                self._apply_U_BG(chis=[p_chi[d] for d in range(jastrow_len)], scale=0.5)

        return None
