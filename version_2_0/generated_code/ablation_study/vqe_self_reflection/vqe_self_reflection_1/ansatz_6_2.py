from typing import cast, List, Tuple, Dict, Optional, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class PCNCSchmidt2EXPGEMRingME(BaseVQEAnsatz):
    """PC-NC-Schmidt-2EXP-GEM-Ring-ME ansatz (final refinement).

    Number-conserving, spin-balanced palindromic-echo design with entanglement-guided
    tying (offline) and geometry-aware defaults. Topology and tying are fixed at init time.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use only allowed getters)
        n_layers (int, optional): number of repeated layers L. Default 2.
        enable_local (bool, optional): include local Z phases. Default True.
        share_loc_across_layers (bool, optional): share local Z angles across layers. Default True.
        schmidt_bandwidth (int|None, optional): intra-set Schmidt XY distance bands. Default auto (2).
        bg_bandwidth (int|None, optional): background XY distance bands. Default auto (1).
        ex_distance_bins (int, optional): EX shared distance bins per class {OO,OV,VV}. Default 2.
        gem_distance_bins (int, optional): geminal shared distance bins. Default 2.
        jastrow_bandwidth (int|None, optional): Jastrow ZZ distance shells. Default auto (2).
        spb_per_pair (bool, optional): if True, use per-pair SPB angles; else single shared. Default False.
        seed_preparation (bool, optional): apply small non-trainable seed XY on rings. Default True.
        anneal_lambda (float, optional): global scale for ZZ (Jastrow) blocks (annealing support). Default 1.0.
        entanglement_matrix (np.ndarray|None, optional): optional (n_orb,n_orb) MI matrix to guide free edges. Default None.
        mp2_proxy (dict|None, optional): optional dict {(p,q): amp} for MP2-like proxy. Default None.
        mi_fraction (float, optional): fraction of per-orbital cumulative MI for free-edge coverage. Default 0.75.
        k_max (int, optional): cap of free edges per orbital. Default 2.
        free_ex_cap (int|None, optional): global cap for free EX edges. Default auto (3*n_orb//2).
        free_gem_cap (int|None, optional): global cap for free geminal edges. Default auto (n_orb).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 2,
        enable_local: bool = True,
        share_loc_across_layers: bool = True,
        schmidt_bandwidth: Optional[int] = None,
        bg_bandwidth: Optional[int] = None,
        ex_distance_bins: int = 2,
        gem_distance_bins: int = 2,
        jastrow_bandwidth: Optional[int] = None,
        spb_per_pair: bool = False,
        seed_preparation: bool = True,
        anneal_lambda: float = 1.0,
        entanglement_matrix: Optional[np.ndarray] = None,
        mp2_proxy: Optional[Dict[Tuple[int, int], float]] = None,
        mi_fraction: float = 0.75,
        k_max: int = 2,
        free_ex_cap: Optional[int] = None,
        free_gem_cap: Optional[int] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem dimensions via allowed getters
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        try:
            _ne_act = self.hamiltonian.get_active_electrons()
        except Exception:
            _ne_act = None
        try:
            _ne_total = self.hamiltonian.get_electrons()
        except Exception:
            _ne_total = None
        ne_guess = int(_ne_act) if (_ne_act is not None and int(_ne_act) > 0) else (int(_ne_total) if _ne_total is not None else self.n_qubits // 2)
        self.n_electrons: int = int(max(0, min(self.n_qubits, ne_guess)))

        # Spatial orbitals assumed paired spin orbitals (alpha=2p, beta=2p+1)
        self.n_orb: int = max(1, self.n_qubits // 2)
        self.alpha_wires: List[int] = [2 * p for p in range(self.n_orb) if 2 * p < self.n_qubits]
        self.beta_wires: List[int] = [2 * p + 1 for p in range(self.n_orb) if 2 * p + 1 < self.n_qubits]
        self.n_occ: int = max(0, min(self.n_orb, self.n_electrons // 2))

        # Hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.enable_local: bool = bool(enable_local)
        self.share_loc_across_layers: bool = bool(share_loc_across_layers)
        self.ex_distance_bins: int = max(1, int(ex_distance_bins))
        self.gem_distance_bins: int = max(1, int(gem_distance_bins))
        self.spb_per_pair: bool = bool(spb_per_pair)
        self.seed_preparation: bool = bool(seed_preparation)
        self.anneal_lambda: float = float(anneal_lambda)
        self.entanglement_matrix: Optional[np.ndarray] = entanglement_matrix
        self.mp2_proxy: Optional[Dict[Tuple[int, int], float]] = mp2_proxy
        self.mi_fraction: float = float(mi_fraction)
        self.k_max: int = int(max(0, k_max))

        # Auto caps for bands
        self.schmidt_bandwidth: int = 2 if schmidt_bandwidth is None else int(max(0, min(self.n_orb - 1, schmidt_bandwidth)))
        self.bg_bandwidth: int = 1 if bg_bandwidth is None else int(max(0, min(self.n_orb - 1, bg_bandwidth)))
        self.jastrow_bandwidth: int = 2 if jastrow_bandwidth is None else int(max(0, min(self.n_orb - 1, jastrow_bandwidth)))

        # Global caps for free selections
        self.free_ex_cap: int = (3 * self.n_orb) // 2 if free_ex_cap is None else int(max(0, free_ex_cap))
        self.free_gem_cap: int = (1 * self.n_orb) if free_gem_cap is None else int(max(0, free_gem_cap))

        # Build topology and tying patterns
        self._build_partitions()
        self._build_topology()
        self._select_free_edges()

        # Parameter accounting
        self._compute_param_layout()

    # ----------------- Partition and topology -----------------
    def _build_partitions(self) -> None:
        # A/B partition (balanced). If MI provided, simple heuristic; else even/odd.
        A: Set[int] = set()
        B: Set[int] = set()
        if self.entanglement_matrix is not None and self.entanglement_matrix.shape == (self.n_orb, self.n_orb):
            scores = np.sum(np.abs(self.entanglement_matrix), axis=1)
            order = list(np.argsort(-scores))
            for k, p in enumerate(order):
                (A if k % 2 == 0 else B).add(int(p))
        else:
            for p in range(self.n_orb):
                (A if (p % 2 == 0) else B).add(p)
        self.set_A: Set[int] = A
        self.set_B: Set[int] = B

    def _pairs_nonoverlap_same_set(self, S: Set[int], d: int) -> List[Tuple[int, int]]:
        used: Set[int] = set()
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_orb):
            q = p + d
            if q >= self.n_orb:
                break
            if p in S and q in S and p not in used and q not in used:
                pairs.append((p, q))
                used.add(p)
                used.add(q)
        return pairs

    def _pairs_nonoverlap_all(self, d: int) -> List[Tuple[int, int]]:
        used: Set[int] = set()
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_orb):
            q = p + d
            if q >= self.n_orb:
                break
            if p not in used and q not in used:
                pairs.append((p, q))
                used.add(p)
                used.add(q)
        return pairs

    def _pairs_ab_neighbors(self) -> List[Tuple[int, int]]:
        used: Set[int] = set()
        pairs: List[Tuple[int, int]] = []
        for p in range(self.n_orb - 1):
            q = p + 1
            cond = (p in self.set_A and q in self.set_B) or (p in self.set_B and q in self.set_A)
            if cond and (p not in used) and (q not in used):
                pairs.append((p, q))
                used.add(p)
                used.add(q)
        return pairs

    def _ring_pairs_spin(self, spin_wires: List[int], offset: int) -> List[Tuple[int, int]]:
        if len(spin_wires) < 2:
            return []
        n = len(spin_wires)
        pairs: List[Tuple[int, int]] = []
        used: Set[int] = set()
        for i in range(n):
            j = (i + 1) % n
            if ((i + offset) % 2) != 0:
                continue
            if i in used or j in used:
                continue
            used.add(i)
            used.add(j)
            pairs.append((spin_wires[i], spin_wires[j]))
        return pairs

    def _classify_pair(self, p: int, q: int) -> str:
        occ = self.n_occ
        a = (p < occ)
        b = (q < occ)
        if a and b:
            return "OO"
        if (a and not b) or (b and not a):
            return "OV"
        return "VV"

    def _build_topology(self) -> None:
        # Schmidt intra-set matchings per distance
        self.schmidt_intra: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.schmidt_bandwidth + 1):
            pairs = self._pairs_nonoverlap_same_set(self.set_A, d) + self._pairs_nonoverlap_same_set(self.set_B, d)
            self.schmidt_intra[d] = pairs

        # AB neighbor pairs (one beta per layer)
        self.schmidt_ab_pairs: List[Tuple[int, int]] = self._pairs_ab_neighbors()

        # Background XY bands per distance on all orbitals
        self.bg_pairs: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.bg_bandwidth + 1):
            self.bg_pairs[d] = self._pairs_nonoverlap_all(d)

        # EXP rings for both spins
        self.exp_alpha_0 = self._ring_pairs_spin(self.alpha_wires, offset=0)
        self.exp_alpha_1 = self._ring_pairs_spin(self.alpha_wires, offset=1)
        self.exp_beta_0 = self._ring_pairs_spin(self.beta_wires, offset=0)
        self.exp_beta_1 = self._ring_pairs_spin(self.beta_wires, offset=1)

        # EX shared buckets by class and distance
        self.ex_shared_buckets: List[Tuple[str, int, List[Tuple[int, int]]]] = []
        for c in ("OO", "OV", "VV"):
            for d in range(1, self.ex_distance_bins + 1):
                bucket: List[Tuple[int, int]] = []
                for p in range(self.n_orb - d):
                    q = p + d
                    if self._classify_pair(p, q) == c:
                        bucket.append((p, q))
                if len(bucket) > 0:
                    self.ex_shared_buckets.append((c, d, bucket))

        # Jastrow shells and geminal shared pairs by distance
        self.jastrow_shells: Dict[int, List[Tuple[int, int]]] = {}
        self.gem_shared_pairs: Dict[int, List[Tuple[int, int]]] = {}
        for d in range(1, self.jastrow_bandwidth + 1):
            shell: List[Tuple[int, int]] = []
            for p in range(self.n_orb - d):
                shell.append((p, p + d))
            if len(shell) > 0:
                self.jastrow_shells[d] = shell
        for d in range(1, self.gem_distance_bins + 1):
            ps: List[Tuple[int, int]] = []
            for p in range(self.n_orb - d):
                ps.append((p, p + d))
            if len(ps) > 0:
                self.gem_shared_pairs[d] = ps

        # SPB ring pairs (stride 2)
        self.spb_ring_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(0, self.n_orb - 1, 2)]

    def _select_free_edges(self) -> None:
        # Candidate EX pairs (union over shared buckets)
        candidates: Set[Tuple[int, int]] = set()
        for _, _, bucket in self.ex_shared_buckets:
            for pr in bucket:
                candidates.add(pr)
        cand_list = list(sorted(candidates))

        # Scoring by MI and MP2 proxy
        def score_pair(p: int, q: int) -> float:
            s = 0.0
            if self.entanglement_matrix is not None and self.entanglement_matrix.shape == (self.n_orb, self.n_orb):
                s += float(abs(self.entanglement_matrix[p, q]))
            if self.mp2_proxy is not None:
                val = self.mp2_proxy.get((min(p, q), max(p, q)), 0.0)
                s += 0.25 * float(abs(val))
            # distance bias
            s += 1.0 / (1 + abs(q - p))
            return s

        # Per-orbital greedy up to mi_fraction and k_max
        selected: Set[Tuple[int, int]] = set()
        if self.entanglement_matrix is not None and self.entanglement_matrix.shape == (self.n_orb, self.n_orb):
            for i in range(self.n_orb):
                rel = [(j, score_pair(min(i, j), max(i, j))) for j in range(self.n_orb) if j != i]
                rel.sort(key=lambda x: -x[1])
                total_mi = float(np.sum(np.abs(self.entanglement_matrix[i, :])) + 1e-12)
                covered = 0.0
                k = 0
                for j, _ in rel:
                    p, q = (i, j) if i < j else (j, i)
                    if (p, q) not in candidates:
                        continue
                    selected.add((p, q))
                    covered += float(abs(self.entanglement_matrix[i, j]))
                    k += 1
                    if (covered / total_mi) >= self.mi_fraction or k >= self.k_max:
                        break
        else:
            # Geometry/occupancy fallback: prefer OV small distances
            for d in range(1, min(3, self.ex_distance_bins) + 1):
                for p in range(self.n_orb - d):
                    q = p + d
                    c = self._classify_pair(p, q)
                    if c == "OV":
                        selected.add((p, q))
            # add OO small distances
            for d in range(1, 2):
                for p in range(self.n_orb - d):
                    q = p + d
                    c = self._classify_pair(p, q)
                    if c == "OO":
                        selected.add((p, q))

        # Apply caps
        ex_free_list = list(sorted(selected, key=lambda pq: -score_pair(pq[0], pq[1])))[: self.free_ex_cap]
        self.ex_free_pairs_spatial: List[Tuple[int, int]] = ex_free_list

        # Geminal free pairs (subset of EX free)
        self.gem_free_pairs_spatial: List[Tuple[int, int]] = ex_free_list[: self.free_gem_cap]

    # ----------------- Parameter layout -----------------
    def _compute_param_layout(self) -> None:
        n_loc = self.n_qubits if self.enable_local else 0
        per_layer = 0

        # Schmidt intra (alphas per distance)
        self.n_sch_intra = len([d for d in range(1, self.schmidt_bandwidth + 1) if len(self.schmidt_intra.get(d, [])) > 0])
        per_layer += self.n_sch_intra
        # Schmidt AB beta
        self.n_sch_ab = 1 if len(self.schmidt_ab_pairs) > 0 else 0
        per_layer += self.n_sch_ab
        # Background bands
        self.n_bg = len([d for d in range(1, self.bg_bandwidth + 1) if len(self.bg_pairs.get(d, [])) > 0])
        per_layer += self.n_bg
        # EXP rings
        self.n_exp = 2
        per_layer += self.n_exp
        # EX shared buckets
        self.n_ex_shared = len(self.ex_shared_buckets)
        per_layer += self.n_ex_shared
        # EX free
        self.n_ex_free = len(self.ex_free_pairs_spatial)
        per_layer += self.n_ex_free
        # Geminal shared by distance
        self.gem_shared_distances: List[int] = [d for d in range(1, self.gem_distance_bins + 1) if len(self.gem_shared_pairs.get(d, [])) > 0]
        self.n_gem_shared = len(self.gem_shared_distances)
        per_layer += self.n_gem_shared
        # Geminal free
        self.n_gem_free = len(self.gem_free_pairs_spatial)
        per_layer += self.n_gem_free
        # Jastrow shells
        self.jastrow_distances: List[int] = [d for d in range(1, self.jastrow_bandwidth + 1) if len(self.jastrow_shells.get(d, [])) > 0]
        self.n_jastrow = len(self.jastrow_distances)
        per_layer += self.n_jastrow
        # SPB ring
        self.n_spb = len(self.spb_ring_pairs) if self.spb_per_pair else (1 if len(self.spb_ring_pairs) > 0 else 0)
        per_layer += self.n_spb

        # Total
        total = (n_loc if self.share_loc_across_layers else n_loc * self.n_layers) + per_layer * self.n_layers
        self.n_params: int = int(total)

        # Store layout meta
        self._layout = {
            "n_loc": n_loc,
            "per_layer": per_layer,
        }

    # ----------------- Preparation -----------------
    def _prepare_hf(self) -> None:
        if self.n_qubits == 0:
            return
        occ = np.zeros(self.n_qubits, dtype=int)
        k = int(min(max(0, self.n_electrons), self.n_qubits))
        if k > 0:
            occ[:k] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_qubits)))

    def _seed_state(self) -> None:
        if not self.seed_preparation or self.n_orb < 2:
            return
        s1 = 0.02
        s2 = 0.02
        for (i, j) in self._ring_pairs_spin(self.alpha_wires, offset=0):
            qml.SingleExcitation(phi=s1, wires=[i, j])
        for (i, j) in self._ring_pairs_spin(self.beta_wires, offset=1):
            qml.SingleExcitation(phi=s2, wires=[i, j])

    # ----------------- Block applications -----------------
    def _apply_local(self, angles: np.ndarray) -> None:
        if not self.enable_local:
            return
        for w in range(self.n_qubits):
            qml.RZ(phi=angles[w], wires=w)

    def _apply_schmidt_intra(self, alphas: List[float], scale: float) -> None:
        # Map distances with available pairs to provided alphas
        idx = 0
        for d in range(1, self.schmidt_bandwidth + 1):
            pairs = self.schmidt_intra.get(d, [])
            if len(pairs) == 0:
                continue
            angle = alphas[idx] * scale
            idx += 1
            for (p, q) in pairs:
                ai, aj = 2 * p, 2 * q
                bi, bj = 2 * p + 1, 2 * q + 1
                if aj < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[ai, aj])
                if bj < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[bi, bj])

    def _apply_schmidt_ab(self, beta_angle: Optional[float], scale: float) -> None:
        if beta_angle is None:
            return
        angle = beta_angle * scale
        for (p, q) in self.schmidt_ab_pairs:
            ai, aj = 2 * p, 2 * q
            bi, bj = 2 * p + 1, 2 * q + 1
            if aj < self.n_qubits:
                qml.SingleExcitation(phi=angle, wires=[ai, aj])
            if bj < self.n_qubits:
                qml.SingleExcitation(phi=angle, wires=[bi, bj])

    def _apply_bg(self, gammas: List[float], scale: float) -> None:
        idx = 0
        for d in range(1, self.bg_bandwidth + 1):
            pairs = self.bg_pairs.get(d, [])
            if len(pairs) == 0:
                continue
            angle = gammas[idx] * scale
            idx += 1
            for (p, q) in pairs:
                ai, aj = 2 * p, 2 * q
                bi, bj = 2 * p + 1, 2 * q + 1
                if aj < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[ai, aj])
                if bj < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[bi, bj])

    def _apply_exp_rings(self, phi1: float, phi2: float) -> None:
        for (i, j) in self.exp_alpha_0:
            qml.SingleExcitation(phi=phi1, wires=[i, j])
        for (i, j) in self.exp_beta_0:
            qml.SingleExcitation(phi=phi1, wires=[i, j])
        for (i, j) in self.exp_alpha_1:
            qml.SingleExcitation(phi=phi2, wires=[i, j])
        for (i, j) in self.exp_beta_1:
            qml.SingleExcitation(phi=phi2, wires=[i, j])

    def _apply_ex_shared(self, thetas: List[float]) -> None:
        idx = 0
        for (_, _, bucket) in self.ex_shared_buckets:
            angle = thetas[idx]
            idx += 1
            for (p, q) in bucket:
                ai, aj = 2 * p, 2 * q
                bi, bj = 2 * p + 1, 2 * q + 1
                if aj < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[ai, aj])
                if bj < self.n_qubits:
                    qml.SingleExcitation(phi=angle, wires=[bi, bj])

    def _apply_ex_free(self, thetas: List[float]) -> None:
        for k, (p, q) in enumerate(self.ex_free_pairs_spatial):
            ai, aj = 2 * p, 2 * q
            bi, bj = 2 * p + 1, 2 * q + 1
            angle = thetas[k]
            if aj < self.n_qubits:
                qml.SingleExcitation(phi=angle, wires=[ai, aj])
            if bj < self.n_qubits:
                qml.SingleExcitation(phi=angle, wires=[bi, bj])

    def _apply_geminal_shared(self, thetas: List[float], scale: float) -> None:
        for i, d in enumerate(self.gem_shared_distances):
            angle = thetas[i] * scale
            for (p, q) in self.gem_shared_pairs.get(d, []):
                a_i, b_i, a_j, b_j = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
                if b_j < self.n_qubits:
                    qml.DoubleExcitation(phi=angle, wires=[a_i, b_i, a_j, b_j])

    def _apply_geminal_free(self, thetas: List[float], scale: float) -> None:
        for k, (p, q) in enumerate(self.gem_free_pairs_spatial):
            a_i, b_i, a_j, b_j = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
            if b_j < self.n_qubits:
                qml.DoubleExcitation(phi=thetas[k] * scale, wires=[a_i, b_i, a_j, b_j])

    def _apply_jastrow(self, chis: List[float], scale: float) -> None:
        # (Zpα+Zpβ)(Zqα+Zqβ)/4 via four ZZ terms; apply half in each echo location
        for i, d in enumerate(self.jastrow_distances):
            chi = chis[i] * scale
            for (p, q) in self.jastrow_shells.get(d, []):
                za, zb = 2 * p, 2 * p + 1
                wa, wb = 2 * q, 2 * q + 1
                if wa < self.n_qubits:
                    qml.IsingZZ(phi=chi / 2.0, wires=[za, wa])
                if wb < self.n_qubits:
                    qml.IsingZZ(phi=chi / 2.0, wires=[za, wb])
                if wa < self.n_qubits:
                    qml.IsingZZ(phi=chi / 2.0, wires=[zb, wa])
                if wb < self.n_qubits:
                    qml.IsingZZ(phi=chi / 2.0, wires=[zb, wb])

    def _apply_spb_ring(self, lambdas: List[float]) -> None:
        if not self.spb_ring_pairs:
            return
        if self.spb_per_pair:
            for k, (p, q) in enumerate(self.spb_ring_pairs):
                a_i, b_i, a_j, b_j = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
                if b_j < self.n_qubits:
                    qml.DoubleExcitation(phi=lambdas[k], wires=[a_i, b_i, a_j, b_j])
        else:
            lam = lambdas[0]
            for (p, q) in self.spb_ring_pairs:
                a_i, b_i, a_j, b_j = 2 * p, 2 * p + 1, 2 * q, 2 * q + 1
                if b_j < self.n_qubits:
                    qml.DoubleExcitation(phi=lam, wires=[a_i, b_i, a_j, b_j])

    # ----------------- Circuit -----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # HF reference
        self._prepare_hf()
        # Optional small non-trainable seed
        self._seed_state()

        idx = 0
        # Shared local Z across layers
        if self.enable_local and self.share_loc_across_layers:
            loc = params[idx : idx + self.n_qubits]
            idx += self.n_qubits
            self._apply_local(qml.numpy.array(loc))

        for _ in range(self.n_layers):
            # Per-layer local Z if not shared
            if self.enable_local and not self.share_loc_across_layers:
                loc = params[idx : idx + self.n_qubits]
                idx += self.n_qubits
                self._apply_local(qml.numpy.array(loc))

            # H(+1/2): Schmidt intra, AB, BG
            alphas = params[idx : idx + self.n_sch_intra]
            idx += self.n_sch_intra
            beta = params[idx] if self.n_sch_ab > 0 else None
            idx += self.n_sch_ab
            gammas = params[idx : idx + self.n_bg]
            idx += self.n_bg
            self._apply_schmidt_intra(list(alphas), scale=0.5)
            self._apply_schmidt_ab(beta, scale=0.5)
            self._apply_bg(list(gammas), scale=0.5)

            # F(+1): EXP1/2, EX shared/free, MGJ echo, SPB
            phi1 = params[idx]
            phi2 = params[idx + 1]
            idx += 2
            self._apply_exp_rings(phi1=phi1, phi2=phi2)

            if self.n_ex_shared > 0:
                ex_shared = params[idx : idx + self.n_ex_shared]
                idx += self.n_ex_shared
                self._apply_ex_shared(list(ex_shared))
            if self.n_ex_free > 0:
                ex_free = params[idx : idx + self.n_ex_free]
                idx += self.n_ex_free
                self._apply_ex_free(list(ex_free))

            # MGJ echo: shared and free geminals with Jastrow halves
            if self.n_gem_shared > 0:
                gem_sh = params[idx : idx + self.n_gem_shared]
            else:
                gem_sh = qml.numpy.array([])
            idx += self.n_gem_shared
            if self.n_gem_free > 0:
                gem_fr = params[idx : idx + self.n_gem_free]
            else:
                gem_fr = qml.numpy.array([])
            idx += self.n_gem_free
            if self.n_jastrow > 0:
                chis = params[idx : idx + self.n_jastrow]
            else:
                chis = qml.numpy.array([])
            idx += self.n_jastrow

            if self.n_gem_shared > 0:
                self._apply_geminal_shared(list(gem_sh), scale=0.5)
            if self.n_gem_free > 0:
                self._apply_geminal_free(list(gem_fr), scale=0.5)
            if self.n_jastrow > 0:
                self._apply_jastrow(list(chis), scale=self.anneal_lambda / 2.0)
            if self.n_gem_shared > 0:
                self._apply_geminal_shared(list(gem_sh), scale=-1.0)
            if self.n_gem_free > 0:
                self._apply_geminal_free(list(gem_fr), scale=-1.0)
            if self.n_jastrow > 0:
                self._apply_jastrow(list(chis), scale=self.anneal_lambda / 2.0)
            if self.n_gem_shared > 0:
                self._apply_geminal_shared(list(gem_sh), scale=0.5)
            if self.n_gem_free > 0:
                self._apply_geminal_free(list(gem_fr), scale=0.5)

            # SPB ring
            if self.n_spb > 0:
                spb = params[idx : idx + self.n_spb]
                idx += self.n_spb
                self._apply_spb_ring(list(spb))

            # H(-1/2): Schmidt intra, AB, BG
            self._apply_schmidt_intra(list(alphas), scale=-0.5)
            self._apply_schmidt_ab(beta, scale=-0.5)
            self._apply_bg(list(gammas), scale=-0.5)

        return
