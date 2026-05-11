from typing import List, Tuple, Optional, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HFStrictEchoNNAXYSplitPairRingTreeBoosterD2XYRefinedV2(BaseVQEAnsatz):
    """HF-Strict EchoNN AXY-split + Untied PairRing + Tree-Pair Booster + d=2 XY Ring; then
    U_on, Sparse Jastrow, Minimal OV-Dyad, Screened Tail (Refined v2)

    This implementation follows the high-level design using number-preserving fermionic
    excitations and sparse diagonal blocks, while adapting automatically to any number of qubits.

    Args:
        device: target device wrapper
        hamiltonian: MolecularHamiltonian
        enable_layer2 (bool, optional): enable the small screened tail layer-2 block. Default False.
        L_tree (int, optional): number of tree-booster levels (shared angles per level). Default 1.
        jastrow_bins (int, optional): number of distance-binned Jastrow parameters. Default 2.
        D_max (int, optional): maximum chord distance for Jastrow edges. Default 4.
        ov_bins (int, optional): number of OV-dyad shared-angle bins (<=2 recommended). Default 2.
        include_d2_xy (bool, optional): include distance-2 XY layer. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        enable_layer2: bool = False,
        L_tree: int = 1,
        jastrow_bins: int = 2,
        D_max: int = 4,
        ov_bins: int = 2,
        include_d2_xy: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Hyperparameters (with safe defaults)
        self.enable_layer2: bool = bool(enable_layer2)
        self.L_tree: int = max(0, int(L_tree))
        self.jastrow_bins: int = max(0, int(jastrow_bins))
        self.D_max: int = max(1, int(D_max))
        self.ov_bins: int = max(0, int(ov_bins))
        self.include_d2_xy: bool = bool(include_d2_xy)

        # Build structure-dependent edge sets once (compile-time planning)
        self._build_topology()

        # Count total parameters
        n_params = 0
        # Layer-1 NN XY (one untied parameter per NN edge)
        n_params += len(self.nn_edges)
        # shared echo angle (one for both color classes)
        self.has_echo: bool = len(self.nn_edges) > 0
        n_params += 1 if self.has_echo else 0
        # Pair ring (untied per OV pair)
        n_params += len(self.pair_ring_edges)
        # Pair tree (shared per level if level has edges)
        for edges in self.pair_tree_levels:
            if len(edges) > 0:
                n_params += 1
        # d=2 XY layer (untied per edge)
        n_params += len(self.d2_edges)
        # On-site diagonal (one per qubit)
        n_params += self.n_qubits
        # Sparse Jastrow (one shared per non-empty bin)
        for edges in self.jastrow_bin_edges:
            if len(edges) > 0:
                n_params += 1
        # Minimal OV-dyad (one shared per non-empty dyad bin)
        for edges in self.ov_dyad_edges:
            if len(edges) > 0:
                n_params += 1
        # Optional Layer-2 screened tail: XY (few edges), pair (few edges), Jastrow (single shared)
        if self.enable_layer2:
            n_params += len(self.layer2_xy_edges)
            n_params += len(self.layer2_pair_edges)
            n_params += 1 if len(self.layer2_jastrow_edges) > 0 else 0

        self.n_params: int = max(1, n_params)

    # -------------------------
    # Internal helpers
    # -------------------------
    def _build_topology(self) -> None:
        """Precompute all edge sets and bins used by the ansatz. Uses only Hamiltonian getters."""
        n = self.n_qubits

        # Electron count for HF reference preparation.
        # Prefer active electrons if available (may equal total electrons in many cases).
        nelec = 0
        try:
            nelec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            nelec = 0
        if nelec <= 0:
            try:
                nelec = int(self.hamiltonian.get_electrons())
            except Exception:
                nelec = 0
        nelec = max(0, min(nelec, n))

        self.nelec: int = nelec

        # 1) NN edges with two-coloring
        nn_edges: List[Tuple[int, int]] = []
        color0: List[Tuple[int, int]] = []  # edges starting at even indices
        color1: List[Tuple[int, int]] = []  # edges starting at odd indices
        for i in range(n - 1):
            e = (i, i + 1)
            nn_edges.append(e)
            if i % 2 == 0:
                color0.append(e)
            else:
                color1.append(e)
        self.nn_edges: List[Tuple[int, int]] = nn_edges
        self.nn_color_edges: Dict[int, List[Tuple[int, int]]] = {0: color0, 1: color1}

        # 2) Pair ring edges between occupied and virtual sets (untied per edge)
        occ = list(range(nelec))
        virt = list(range(nelec, n))
        m = min(len(occ), len(virt))
        pair_ring: List[Tuple[int, int]] = []
        for k in range(m):
            pair_ring.append((occ[k], virt[k % len(virt)]))
        self.pair_ring_edges: List[Tuple[int, int]] = pair_ring

        # 3) Pair tree levels (shared per level)
        self.pair_tree_levels: List[List[Tuple[int, int]]] = []
        if m > 0:
            for level in range(self.L_tree):
                stride = 2 ** level
                level_edges: List[Tuple[int, int]] = []
                for k in range(0, m, stride):
                    i = occ[k % len(occ)]
                    a = virt[(k + stride) % len(virt)]
                    level_edges.append((i, a))
                self.pair_tree_levels.append(level_edges)
        else:
            # still reserve the levels list (possibly empty)
            for _ in range(self.L_tree):
                self.pair_tree_levels.append([])

        # 4) d=2 XY ring edges (untied per edge)
        d2_edges: List[Tuple[int, int]] = []
        if self.include_d2_xy and n >= 3:
            for i in range(n - 2):
                d2_edges.append((i, i + 2))
        self.d2_edges: List[Tuple[int, int]] = d2_edges

        # 5) Sparse Jastrow edges grouped by distance bins up to D_max
        #    Distances: 1..min(D_max, n-1)
        max_d = max(1, min(self.D_max, max(0, n - 1)))
        distances = list(range(1, max_d + 1)) if n >= 2 else []
        # Partition distances into jastrow_bins nearly-equal groups
        bins: List[List[int]] = []
        if self.jastrow_bins > 0 and len(distances) > 0:
            # simple chunking
            chunk = (len(distances) + self.jastrow_bins - 1) // self.jastrow_bins
            for b in range(self.jastrow_bins):
                start = b * chunk
                stop = min(len(distances), (b + 1) * chunk)
                if start < stop:
                    bins.append(distances[start:stop])
                else:
                    bins.append([])
        else:
            bins = []
        # build edges per bin
        self.jastrow_bin_edges: List[List[Tuple[int, int]]] = []
        for dist_list in bins:
            edges: List[Tuple[int, int]] = []
            for d in dist_list:
                for i in range(n - d):
                    edges.append((i, i + d))
            self.jastrow_bin_edges.append(edges)

        # 6) Minimal OV-dyad edges: up to ov_bins shifts; shared angle per bin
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

        # 7) Optional Layer-2 screened tail (small)
        if self.enable_layer2:
            # select a few NN edges (prefer odd color) and a couple OV pairs
            layer2_xy: List[Tuple[int, int]] = []
            preferred = self.nn_color_edges.get(1, []) + self.nn_color_edges.get(0, [])
            # cap promotions by {3}
            for e in preferred[:3]:
                layer2_xy.append(e)
            self.layer2_xy_edges = layer2_xy

            layer2_pair: List[Tuple[int, int]] = []
            # cap promotions by {2}
            for e in self.pair_ring_edges[:2]:
                layer2_pair.append(e)
            self.layer2_pair_edges = layer2_pair

            # light Jastrow tail: distances up to 2
            j_edges: List[Tuple[int, int]] = []
            for d in [1, 2]:
                if d < n:
                    for i in range(n - d):
                        j_edges.append((i, i + d))
            self.layer2_jastrow_edges = j_edges
        else:
            self.layer2_xy_edges = []
            self.layer2_pair_edges = []
            self.layer2_jastrow_edges = []

    @staticmethod
    def _chain_wires(i: int, j: int) -> List[int]:
        """Contiguous wire interval [min(i,j), max(i,j)] for fermionic excitation templates."""
        a, b = (i, j) if i <= j else (j, i)
        return list(range(a, b + 1))

    def _prepare_hf(self) -> None:
        """Prepare the Hartree-Fock reference |HF> as a computational basis state.
        Occupy the first nelec spin orbitals following the default ordering.
        """
        if self.n_qubits <= 0:
            return
        # Basis bitstring [1]*nelec + [0]*(n-nelec)
        state = [1 if w < self.nelec else 0 for w in range(self.n_qubits)]
        qml.BasisState(state=state, wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length (n_params,).
                Do not reassign 'params'. Access by index only.
        """
        # 0) Reference state
        self._prepare_hf()

        p = params
        idx = 0

        # ---------------- Layer-1: NN XY (two-color) with shared echo ----------------
        # Untied per-edge angles via FermionicSingleExcitation (number-preserving)
        for color in (0, 1):
            edges = self.nn_color_edges[color]
            for (i, j) in edges:
                if idx < len(p):
                    theta = p[idx]
                    idx += 1
                else:
                    theta = 0.0
                qml.FermionicSingleExcitation(weight=theta, wires=self._chain_wires(i, j))
            # small echo ZZ applied per edge with one shared alpha across both colors
            if self.has_echo and len(self.nn_edges) > 0:
                # use the same shared alpha for both colors
                # consume only once (on first color); reuse value on second color
                if color == 0:
                    if idx < len(p):
                        alpha = p[idx]
                        idx += 1
                    else:
                        alpha = 0.0
                    self._echo_alpha_cached = alpha
                else:
                    alpha = getattr(self, "_echo_alpha_cached", 0.0)
                if alpha != 0.0:
                    for (i, j) in edges:
                        qml.IsingZZ(phi=alpha, wires=[i, j])

        # ---------------- Pair ring: OV edges (untied per edge) ----------------
        for (i, a) in self.pair_ring_edges:
            if idx < len(p):
                phi = p[idx]
                idx += 1
            else:
                phi = 0.0
            qml.FermionicSingleExcitation(weight=phi, wires=self._chain_wires(i, a))

        # ---------------- Pair tree booster: shared per level ----------------
        for level_edges in self.pair_tree_levels:
            if len(level_edges) == 0:
                continue
            if idx < len(p):
                zeta = p[idx]
                idx += 1
            else:
                zeta = 0.0
            for (i, a) in level_edges:
                qml.FermionicSingleExcitation(weight=zeta, wires=self._chain_wires(i, a))

        # ---------------- d=2 XY ring: untied per edge ----------------
        for (i, j) in self.d2_edges:
            if idx < len(p):
                th = p[idx]
                idx += 1
            else:
                th = 0.0
            qml.FermionicSingleExcitation(weight=th, wires=self._chain_wires(i, j))

        # ---------------- Diagonal block: U_on (onsite RZ) ----------------
        for w in range(self.n_qubits):
            if idx < len(p):
                eta = p[idx]
                idx += 1
            else:
                eta = 0.0
            qml.RZ(phi=eta, wires=w)

        # ---------------- Sparse Jastrow (distance-binned ZZ) ----------------
        for edges in self.jastrow_bin_edges:
            if len(edges) == 0:
                continue
            if idx < len(p):
                phi_bin = p[idx]
                idx += 1
            else:
                phi_bin = 0.0
            for (i, j) in edges:
                qml.IsingZZ(phi=phi_bin, wires=[i, j])

        # ---------------- Minimal OV-dyad (<=2 bins, shared per bin) ----------------
        for edges in self.ov_dyad_edges:
            if len(edges) == 0:
                continue
            if idx < len(p):
                th_bin = p[idx]
                idx += 1
            else:
                th_bin = 0.0
            for (i, a) in edges:
                qml.FermionicSingleExcitation(weight=th_bin, wires=self._chain_wires(i, a))

        # ---------------- Optional Layer-2 screened tail ----------------
        if self.enable_layer2:
            # light XY tail (few edges)
            for (i, j) in self.layer2_xy_edges:
                if idx < len(p):
                    th2 = p[idx]
                    idx += 1
                else:
                    th2 = 0.0
                qml.FermionicSingleExcitation(weight=th2, wires=self._chain_wires(i, j))
            # light pair tail (few OV pairs)
            for (i, a) in self.layer2_pair_edges:
                if idx < len(p):
                    ph2 = p[idx]
                    idx += 1
                else:
                    ph2 = 0.0
                qml.FermionicSingleExcitation(weight=ph2, wires=self._chain_wires(i, a))
            # light Jastrow tail (single shared)
            if len(self.layer2_jastrow_edges) > 0:
                if idx < len(p):
                    phi2 = p[idx]
                    idx += 1
                else:
                    phi2 = 0.0
                for (i, j) in self.layer2_jastrow_edges:
                    qml.IsingZZ(phi=phi2, wires=[i, j])

        # End of circuit (no measurements here)
