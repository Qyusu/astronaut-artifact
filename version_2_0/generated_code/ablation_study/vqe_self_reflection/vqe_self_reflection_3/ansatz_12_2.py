from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNAXYSplitPairRingD2XYTiedPairTreeUonSparseJastrowOVDyadScreenedTail(BaseVQEAnsatz):
    """HF-Strict EchoNN AXY-split + Untied PairRing; d=2 XY (two-color tied) + Pair-Tree; then
    U_on, Sparse Jastrow, Minimal OV-Dyad, Screened Tail (final refined)

    Number-conserving off-diagonal core with small diagonal follow-on. The ansatz adapts to any
    number of qubits n and prepares |HF> as BasisState with the first nelec spin-orbitals occupied.

    Args:
        device: target quantum device wrapper
        hamiltonian: MolecularHamiltonian instance
        enable_layer2 (bool, optional): enable small screened tail layer. Default: False.
        L (int, optional): macro repetitions for the AXY+pair blocks (kept at 1 here to respect
            strict ordering; retained as a hook). Default: 1.
        L_tree (int, optional): number of levels in the pair-tree booster (shared per level).
            Default: 1 (single-level booster).
        jastrow_bins (int, optional): number of distance bins for ZZ Jastrow. Default: 2.
        D_max (int, optional): maximum chord distance for Jastrow edges. Default: 4.
        ov_bins (int, optional): number of OV-dyad bins (shared angles). Default: 2.
        delta_xy (Optional[int], optional): cap for Layer-2 promoted XY edges. If None, set to
            min(3, max(1, int(qml.numpy.ceil(qml.numpy.log2(max(2, self.n_qubits)))))). Default: None.
        delta_pair (int, optional): cap for Layer-2 promoted pair edges. Default: 2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        enable_layer2: bool = False,
        L: int = 1,
        L_tree: int = 1,
        jastrow_bins: int = 2,
        D_max: int = 4,
        ov_bins: int = 2,
        delta_xy: Optional[int] = None,
        delta_pair: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())

        # Hyperparameters
        self.enable_layer2: bool = bool(enable_layer2)
        self.L: int = max(1, int(L))
        self.L_tree: int = max(0, int(L_tree))
        self.jastrow_bins: int = max(0, int(jastrow_bins))
        self.D_max: int = max(1, int(D_max))
        self.ov_bins: int = max(0, int(ov_bins))
        self.delta_pair: int = max(0, int(delta_pair))

        # electrons for HF reference
        nelec = 0
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                nelec = int(self.hamiltonian.get_electrons())
            except Exception:
                nelec = 0
        nelec = max(0, min(nelec, self.n_qubits))
        self.nelec: int = nelec

        # layer-2 XY cap default
        if delta_xy is None:
            if self.n_qubits <= 1:
                self.delta_xy = 0
            else:
                self.delta_xy = int(qml.numpy.minimum(3, qml.numpy.maximum(1, qml.numpy.ceil(qml.numpy.log2(max(2, self.n_qubits))))))
        else:
            self.delta_xy = max(0, int(delta_xy))

        # Precompute topology
        self._build_topology()

        # Count parameters in strict sequence
        n_params = 0
        # Layer-1: Echoed AXY on NN (per-edge θxx, θyy) + one shared echo α1
        n_params += 2 * len(self.nn_edges)
        self.has_echo = len(self.nn_edges) > 0
        n_params += 1 if self.has_echo else 0
        # Pair ring (untied per NN edge)
        n_params += len(self.pair_ring_edges)
        # d=2 XY color-tied (two shared angles if any d=2 edge exists)
        if len(self.d2_edges_A) + len(self.d2_edges_B) > 0:
            n_params += 2
        # Pair-tree booster (single shared for level-1 if edges exist)
        if len(self.pair_tree_edges) > 0:
            n_params += 1
        # U_on: onsite diagonal (one per qubit)
        n_params += self.n_qubits
        # Sparse Jastrow: one shared per non-empty bin
        for edges in self.jastrow_bin_edges:
            if len(edges) > 0:
                n_params += 1
        # OV-dyad: one shared per non-empty bin
        for edges in self.ov_dyad_edges:
            if len(edges) > 0:
                n_params += 1
        # Optional Layer-2 screened tail: XY (few edges, untied), pair (few edges, untied), Jastrow (single shared)
        if self.enable_layer2:
            n_params += len(self.layer2_xy_edges)
            n_params += len(self.layer2_pair_edges)
            n_params += 1 if len(self.layer2_jastrow_edges) > 0 else 0

        self.n_params: int = max(1, n_params)

        # Provide a default initialization vector (not used inside circuit; offered to the optimizer)
        self.default_params = self._build_default_init()

    # ------------------------- topology helpers -------------------------
    @staticmethod
    def _chain_wires(i: int, j: int) -> List[int]:
        a, b = (i, j) if i <= j else (j, i)
        return list(range(a, b + 1))

    def _build_topology(self) -> None:
        n = self.n_qubits
        # NN edges with two-coloring (by starting index parity)
        nn_edges: List[Tuple[int, int]] = []
        color0: List[Tuple[int, int]] = []  # even-start
        color1: List[Tuple[int, int]] = []  # odd-start
        for i in range(max(0, n - 1)):
            e = (i, i + 1)
            nn_edges.append(e)
            (color0 if (i % 2 == 0) else color1).append(e)
        self.nn_edges = nn_edges
        self.nn_color_edges: Dict[int, List[Tuple[int, int]]] = {0: color0, 1: color1}

        # Pair ring: use NN backbone again (distinct layer, untied)
        self.pair_ring_edges: List[Tuple[int, int]] = list(nn_edges)

        # Distance-2 edges, two-color tied by starting index parity
        d2_A: List[Tuple[int, int]] = []
        d2_B: List[Tuple[int, int]] = []
        if n >= 3:
            for i in range(n - 2):
                if i % 2 == 0:
                    d2_A.append((i, i + 2))
                else:
                    d2_B.append((i, i + 2))
        self.d2_edges_A = d2_A
        self.d2_edges_B = d2_B

        # Pair-tree booster (single level): from occupied to next virtual
        occ = list(range(self.nelec))
        virt = list(range(self.nelec, n))
        pair_tree_edges: List[Tuple[int, int]] = []
        if len(occ) > 0 and len(virt) > 0:
            m = min(len(occ), len(virt))
            for k in range(m):
                i = occ[k]
                a = virt[(k + 1) % len(virt)]
                pair_tree_edges.append((i, a))
        self.pair_tree_edges = pair_tree_edges

        # Jastrow bins by distance up to D_max
        max_d = max(1, min(self.D_max, max(0, n - 1)))
        distances = list(range(1, max_d + 1)) if n >= 2 else []
        # split into jastrow_bins nearly-equal groups
        self.jastrow_bin_edges: List[List[Tuple[int, int]]] = []
        if self.jastrow_bins > 0 and len(distances) > 0:
            chunk = (len(distances) + self.jastrow_bins - 1) // self.jastrow_bins
            for b in range(self.jastrow_bins):
                start = b * chunk
                stop = min(len(distances), (b + 1) * chunk)
                d_list = distances[start:stop]
                edges: List[Tuple[int, int]] = []
                for d in d_list:
                    for i in range(n - d):
                        edges.append((i, i + d))
                self.jastrow_bin_edges.append(edges)
        else:
            self.jastrow_bin_edges = []

        # OV-dyad bins: shift partners in virtual space
        self.ov_dyad_edges: List[List[Tuple[int, int]]] = []
        if len(occ) > 0 and len(virt) > 0 and self.ov_bins > 0:
            for shift in range(self.ov_bins):
                edges: List[Tuple[int, int]] = []
                for idx, i in enumerate(occ):
                    a = virt[(idx + shift) % len(virt)]
                    edges.append((i, a))
                self.ov_dyad_edges.append(edges)
        else:
            for _ in range(self.ov_bins):
                self.ov_dyad_edges.append([])

        # Screened tail selection
        if self.enable_layer2:
            # choose a few XY edges (prefer d=2, then NN) capped by delta_xy
            xy_candidates = self.d2_edges_A + self.d2_edges_B + self.nn_edges
            self.layer2_xy_edges = xy_candidates[: self.delta_xy]
            # choose a few pair edges from pair ring
            self.layer2_pair_edges = self.pair_ring_edges[: self.delta_pair]
            # simple Jastrow tail: include distances 1 and 2
            j_edges: List[Tuple[int, int]] = []
            for d in (1, 2):
                if d < n:
                    for i in range(n - d):
                        j_edges.append((i, i + d))
            self.layer2_jastrow_edges = j_edges
        else:
            self.layer2_xy_edges = []
            self.layer2_pair_edges = []
            self.layer2_jastrow_edges = []

    # ------------------------- default initialization -------------------------
    def _build_default_init(self) -> qml.numpy.ndarray:
        # Heuristic, HF-aware small angles with slight anisotropy and tiny jitter
        vals: List[float] = []
        n = self.n_qubits
        # small helper for deterministic jitter per index
        def jitter(k: int, scale: float = 1e-3) -> float:
            return scale * qml.numpy.sin(0.5 + 1.618 * (k + 1))

        k = 0
        # AXY split per NN edge (θxx ~ +, θyy ~ -)
        for e in self.nn_edges:
            vals.append(0.042 + jitter(k, 0.0015)); k += 1  # θxx
            vals.append(-0.032 + jitter(k, 0.0015)); k += 1  # θyy
        if self.has_echo:
            vals.append(0.025)  # shared α1
        # Pair ring (untied per NN edge)
        for _ in self.pair_ring_edges:
            vals.append(0.020 + jitter(k, 0.001)); k += 1
        # d=2 XY color-tied (two shared if exist)
        if len(self.d2_edges_A) + len(self.d2_edges_B) > 0:
            vals.append(0.020)  # θ_A
            vals.append(0.015)  # θ_B
        # Pair-tree booster shared
        if len(self.pair_tree_edges) > 0:
            vals.append(0.028)
        # U_on onsite (small diagonal fix)
        for _ in range(n):
            vals.append(0.014)
        # Jastrow bins (near distances slightly larger)
        for bi, edges in enumerate(self.jastrow_bin_edges):
            if len(edges) == 0:
                continue
            base = 0.012 if bi == 0 else 0.009
            vals.append(base)
        # OV-dyad bins
        for bi, edges in enumerate(self.ov_dyad_edges):
            if len(edges) == 0:
                continue
            vals.append(0.021 if bi == 0 else 0.016)
        # Layer-2 tail
        if self.enable_layer2:
            for _ in self.layer2_xy_edges:
                vals.append(0.010)
            for _ in self.layer2_pair_edges:
                vals.append(0.012)
            if len(self.layer2_jastrow_edges) > 0:
                vals.append(0.008)
        # ensure correct length (pad/truncate defensively)
        arr = qml.numpy.array(vals, dtype=float)
        if arr.size < self.n_params:
            pad = qml.numpy.zeros(self.n_params - arr.size, dtype=float)
            arr = qml.numpy.concatenate([arr, pad], axis=0)
        elif arr.size > self.n_params:
            arr = arr[: self.n_params]
        return arr

    # ------------------------- HF preparation -------------------------
    def _prepare_hf(self) -> None:
        if self.n_qubits <= 0:
            return
        state = [1 if i < self.nelec else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=state, wires=list(range(self.n_qubits)))

    # ------------------------- circuit -------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define your ansatz here.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
                Note:
                    The 'params' argument is directly updated by the optimization library.
                    Do not reassign or modify 'params' itself.
                    When using the parameters, access them by their index (e.g., params[0], params[1], ...).
        """
        self._prepare_hf()

        p = params
        idx = 0

        # Layer-1: Echoed AXY on NN (per-edge θxx, θyy) with single shared echo α1
        alpha = 0.0
        # pre-read alpha to mirror the conjugation (ZZ, AXY, -ZZ)
        if self.has_echo:
            # alpha is placed after the first pass of edges in default init, but we can read now and reuse
            # Read it at the end of reading per-edge if you want strict order; here we cache and reuse
            pass
        # We will first process all per-edge angles, then read alpha, then apply echo sandwiches per color.
        # However, to keep indexing simple and consistent with init, we read per-edge, then alpha, then subsequent blocks.
        # Apply per color to preserve parallelism structure
        # First, collect per-edge θ in the same order they are consumed
        thetas_xx: Dict[Tuple[int, int], float] = {}
        thetas_yy: Dict[Tuple[int, int], float] = {}
        for color in (0, 1):
            for (i, j) in self.nn_color_edges[color]:
                theta_xx = p[idx]; idx += 1
                theta_yy = p[idx]; idx += 1
                thetas_xx[(i, j)] = theta_xx
                thetas_yy[(i, j)] = theta_yy
        if self.has_echo:
            alpha = p[idx]; idx += 1
        # Now apply echo sandwiches by color
        for color in (0, 1):
            for (i, j) in self.nn_color_edges[color]:
                if alpha != 0.0:
                    qml.IsingZZ(phi=alpha, wires=[i, j])
                # anisotropic XY via single-excitation plus/minus composition (number-conserving)
                qml.SingleExcitationPlus(phi=thetas_xx[(i, j)], wires=[i, j])
                qml.SingleExcitationMinus(phi=thetas_yy[(i, j)], wires=[i, j])
                if alpha != 0.0:
                    qml.IsingZZ(phi=-alpha, wires=[i, j])

        # Pair ring (untied per NN edge) via number-conserving single excitation on NN
        for (i, j) in self.pair_ring_edges:
            phi_pair = p[idx]; idx += 1
            qml.SingleExcitation(phi=phi_pair, wires=[i, j])

        # d=2 XY color-tied (two shared angles if any d=2 edges)
        if len(self.d2_edges_A) + len(self.d2_edges_B) > 0:
            theta_A = p[idx]; idx += 1
            theta_B = p[idx]; idx += 1
            for (i, j) in self.d2_edges_A:
                qml.FermionicSingleExcitation(weight=theta_A, wires=self._chain_wires(i, j))
            for (i, j) in self.d2_edges_B:
                qml.FermionicSingleExcitation(weight=theta_B, wires=self._chain_wires(i, j))

        # Pair-tree booster (single shared) across OV-like edges
        if len(self.pair_tree_edges) > 0:
            zeta = p[idx]; idx += 1
            for (i, a) in self.pair_tree_edges:
                qml.FermionicSingleExcitation(weight=zeta, wires=self._chain_wires(i, a))

        # U_on: onsite phases (diagonal)
        for w in range(self.n_qubits):
            eta = p[idx]; idx += 1
            qml.RZ(phi=eta, wires=w)

        # Sparse Jastrow ZZ by distance bins
        for edges in self.jastrow_bin_edges:
            if len(edges) == 0:
                continue
            phi_bin = p[idx]; idx += 1
            for (i, j) in edges:
                qml.IsingZZ(phi=phi_bin, wires=[i, j])

        # Minimal OV-dyad (shared per bin)
        for edges in self.ov_dyad_edges:
            if len(edges) == 0:
                continue
            th_bin = p[idx]; idx += 1
            for (i, a) in edges:
                qml.FermionicSingleExcitation(weight=th_bin, wires=self._chain_wires(i, a))

        # Optional Layer-2 screened tail
        if self.enable_layer2:
            for (i, j) in self.layer2_xy_edges:
                th2 = p[idx]; idx += 1
                qml.FermionicSingleExcitation(weight=th2, wires=self._chain_wires(i, j))
            for (i, j) in self.layer2_pair_edges:
                ph2 = p[idx]; idx += 1
                # use SingleExcitation for NN pair edges, FermionicSingleExcitation otherwise
                if abs(i - j) == 1:
                    qml.SingleExcitation(phi=ph2, wires=[min(i, j), max(i, j)])
                else:
                    qml.FermionicSingleExcitation(weight=ph2, wires=self._chain_wires(i, j))
            if len(self.layer2_jastrow_edges) > 0:
                phi2 = p[idx]; idx += 1
                for (i, j) in self.layer2_jastrow_edges:
                    qml.IsingZZ(phi=phi2, wires=[i, j])

        # end of circuit (no measurements)
