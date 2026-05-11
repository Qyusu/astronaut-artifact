from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from itertools import combinations
import numpy as np


class HExprSLR2UFPV2(BaseVQEAnsatz):
    """H-EXPR SLR2-UFP v2 ansatz (low-depth modes)

    A hardware-aware, low-depth variant capturing the design blocks described in the idea:
    FLO-style orbital mixings, early/late XJX Jastrow phases (distance-binned ZZ),
    selected single/double excitations (SA-FLR2 proxies), Fourier-pairing (U_FP) with
    optional shared in/out phases, EXJXdb block, and geminal-style iSWAP layers.

    This ansatz is independent of the number of qubits (builds programmatically from the
    Hamiltonian's active-space size) and prepares a Hartree-Fock reference state.

    Notes:
    - All trainable parameters are received via the `params` argument of `circuit`.
      Do not reassign or modify `params` inside the circuit.
    - Default hyperparameters are chosen for a high-accuracy sweet spot while keeping
      the depth moderate (low-depth mode enabled).

    Args:
        device (BaseDevice): Quantum device wrapper
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (use get_* methods only)
        n_orb_layers (int, optional): Number of FLO/Givens orbital rotation layers. Default 1.
        k_ZZ (int, optional): Jastrow distance bins (max separation included). Default 3.
        r_J (int, optional): Low-rank multi-qubit Z gadget count. Default 4.
        group_size (int, optional): Size of Z-strings for phase gadgets. Default 4.
        r_exjx (int, optional): Number of EXJX double-excitation channels. Default 2.
        max_singles (Optional[int], optional): Cap on singles channels. If None, set adaptively.
        max_doubles_1 (Optional[int], optional): Cap on first-pass doubles. If None, set adaptively.
        max_doubles_2 (Optional[int], optional): Cap on second-pass doubles. If None, set adaptively.
        share_f_phases (bool, optional): Share Theta_F,in and Theta_F,out if True. Default False.
        use_ring (bool, optional): Use ring boundary for matchings (wrap edges). Default True.
        use_tree_gadgets (bool, optional): Use multi-qubit phase gadgets for low-rank J. Default True.
        use_iswap_geminals (bool, optional): Use iSWAP entanglers for geminal blocks. Default True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_orb_layers: int = 1,
        k_ZZ: int = 3,
        r_J: int = 4,
        group_size: int = 4,
        r_exjx: int = 2,
        max_singles: Optional[int] = None,
        max_doubles_1: Optional[int] = None,
        max_doubles_2: Optional[int] = None,
        share_f_phases: bool = False,
        use_ring: bool = True,
        use_tree_gadgets: bool = True,
        use_iswap_geminals: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Resolve device wire labels robustly and limit ansatz wires to available device wires
        dev_wires_labels = self._resolve_device_wires()
        ham_nq = self.hamiltonian.get_n_qubits()
        dev_nq = len(dev_wires_labels) if dev_wires_labels is not None else ham_nq
        self.n_qubits: int = min(ham_nq, dev_nq)
        self.wires: List = list(dev_wires_labels[: self.n_qubits]) if dev_wires_labels is not None else list(range(self.n_qubits))

        # electrons: prefer active-electrons; fallback to total electrons; else half-filling
        ne_active = self.hamiltonian.get_active_electrons()
        ne_total = self.hamiltonian.get_electrons()
        if isinstance(ne_active, int) and ne_active > 0:
            self.n_electrons = min(ne_active, self.n_qubits)
        elif isinstance(ne_total, int) and ne_total > 0:
            self.n_electrons = min(ne_total, self.n_qubits)
        else:
            self.n_electrons = self.n_qubits // 2

        # Hyperparameters
        self.n_orb_layers = max(0, int(n_orb_layers))
        self.k_ZZ = max(0, int(k_ZZ))
        self.r_J = max(0, int(r_J))
        self.group_size = max(2, int(group_size))
        self.r_exjx = max(0, int(r_exjx))
        self.share_f_phases = bool(share_f_phases)
        self.use_ring = bool(use_ring)
        self.use_tree_gadgets = bool(use_tree_gadgets)
        self.use_iswap_geminals = bool(use_iswap_geminals)

        # Deterministic structure (independent of chemistry details but adaptive to sizes)
        self._build_matchings()
        self._build_distance_edges()
        self._build_gadget_groups()
        self._build_excitations(max_singles=max_singles, max_doubles_1=max_doubles_1, max_doubles_2=max_doubles_2)
        self._build_u_fp_stages()

        # Parameter bookkeeping: allocate a flat parameter vector with slices per block
        self.param_slices: Dict[str, slice] = {}
        self.n_params: int = 0
        self._allocate_params()

    # ---------------------------- helpers ----------------------------
    def _resolve_device_wires(self) -> Optional[List]:
        # Try common attributes on the wrapper
        for attr in ("wires", "_wires"):
            if hasattr(self.device, attr):
                w = getattr(self.device, attr)
                try:
                    if isinstance(w, qml.wires.Wires):
                        return w.tolist()
                    return list(w)
                except Exception:
                    pass
        # Try underlying PennyLane device on common attributes
        for attr in ("device", "_device", "qml_device", "_qml_device", "dev", "_dev"):
            if hasattr(self.device, attr):
                inner = getattr(self.device, attr)
                if hasattr(inner, "wires"):
                    w = getattr(inner, "wires")
                    try:
                        if isinstance(w, qml.wires.Wires):
                            return w.tolist()
                        return list(w)
                    except Exception:
                        if hasattr(inner, "num_wires"):
                            try:
                                return list(range(int(getattr(inner, "num_wires"))))
                            except Exception:
                                pass
        # Fallback: if the wrapper exposes num_wires
        if hasattr(self.device, "num_wires"):
            try:
                return list(range(int(getattr(self.device, "num_wires"))))
            except Exception:
                pass
        return None

    def _w(self, idx: int):
        # Safe mapping from logical index to actual device wire label
        try:
            return self.wires[idx]
        except Exception:
            if idx in self.wires:
                return idx
            return self.wires[idx % len(self.wires)]

    # ---------------------------- structure builders ----------------------------
    def _build_matchings(self) -> None:
        # Perfect matchings M0 (even-odd) and M1 (odd-even with optional wrap)
        pairs_even: List[Tuple[int, int]] = []
        for i in range(0, self.n_qubits - 1, 2):
            pairs_even.append((i, i + 1))
        pairs_odd: List[Tuple[int, int]] = []
        for i in range(1, self.n_qubits - 1, 2):
            pairs_odd.append((i, i + 1))
        if self.use_ring and self.n_qubits % 2 == 0 and self.n_qubits > 2:
            pairs_odd.insert(0, (self.n_qubits - 1, 0))
        self.matching_even = pairs_even
        self.matching_odd = pairs_odd

    def _build_distance_edges(self) -> None:
        # Distance-binned edges for Jastrow (linear chain, no wrap)
        self.distance_edges: Dict[int, List[Tuple[int, int]]] = {}
        max_bin = min(self.k_ZZ, max(0, self.n_qubits - 1))
        for d in range(1, max_bin + 1):
            edges = [(i, i + d) for i in range(0, self.n_qubits - d)]
            self.distance_edges[d] = edges
        # Nearest-neighbour edges for local pruned block
        self.nn_edges: List[Tuple[int, int]] = self.distance_edges.get(1, [])

    def _build_gadget_groups(self) -> None:
        # Low-rank multi-qubit Z strings (phase gadgets), contiguous groups of size group_size
        groups: List[List[int]] = []
        if self.r_J > 0 and self.n_qubits > 1:
            g = max(2, min(self.group_size, self.n_qubits))
            start = 0
            while len(groups) < self.r_J:
                group = [((start + t) % self.n_qubits) for t in range(g)]
                groups.append(sorted(set(group)))
                start = (start + g // 2) % self.n_qubits
        self.gadget_groups = groups

    def _build_excitations(
        self, max_singles: Optional[int], max_doubles_1: Optional[int], max_doubles_2: Optional[int]
    ) -> None:
        # Singles: holes [0..ne-1], particles [ne..nq-1], choose by minimal |p-h|
        holes = list(range(min(self.n_electrons, self.n_qubits)))
        parts = list(range(self.n_electrons, self.n_qubits))
        singles_all: List[Tuple[int, int]] = []
        for h in holes:
            for p in parts:
                singles_all.append((h, p))
        singles_all.sort(key=lambda hp: abs(hp[1] - hp[0]))
        cap_singles = max(0, min(len(singles_all), max_singles if isinstance(max_singles, int) else 2 * self.n_qubits))
        self.singles_list = singles_all[:cap_singles]

        # Doubles: choose pairs with minimal total separation
        hole_pairs = list(combinations(holes, 2))
        part_pairs = list(combinations(parts, 2))
        doubles_all: List[Tuple[int, int, int, int]] = []
        for (h1, h2) in hole_pairs:
            for (p1, p2) in part_pairs:
                score = abs(p1 - h1) + abs(p2 - h2)
                doubles_all.append((h1, h2, p1, p2, score))
        doubles_all.sort(key=lambda x: x[4])
        doubles_pairs = [(h1, h2, p1, p2) for (h1, h2, p1, p2, _) in doubles_all]

        cap_d1 = max(0, min(len(doubles_pairs), max_doubles_1 if isinstance(max_doubles_1, int) else 6))
        cap_d2 = max(0, min(len(doubles_pairs), max_doubles_2 if isinstance(max_doubles_2, int) else 6))
        self.doubles_list_1 = doubles_pairs[:cap_d1]
        self.doubles_list_2 = doubles_pairs[:cap_d2]
        # EXJX channels (top r_exjx)
        self.exjx_doubles = doubles_pairs[: max(0, min(self.r_exjx, len(doubles_pairs)))]

    def _build_u_fp_stages(self) -> None:
        # Log-depth stages with spacing 2**s (but we only store stage indices; angles shared per stage)
        stages = []
        if self.n_qubits > 1:
            s = 0
            while (1 << s) < self.n_qubits:
                spacing = 1 << s
                pairs: List[Tuple[int, int]] = []
                for i in range(0, self.n_qubits - spacing, 2 * spacing):
                    pairs.extend([(i + t, i + t + spacing) for t in range(spacing)])
                stages.append(pairs)
                s += 1
        self.ufp_stages: List[List[Tuple[int, int]]] = stages

    # ---------------------------- parameter allocation ----------------------------
    def _alloc(self, count: int, name: str) -> None:
        start = self.n_params
        end = start + max(0, int(count))
        self.param_slices[name] = slice(start, end)
        self.n_params = end

    def _allocate_params(self) -> None:
        # Order follows the design formula (approximate mapping)
        # U_orb
        orb_pairs_per_layer = len(self.matching_even) + len(self.matching_odd)
        self._alloc(self.n_orb_layers * orb_pairs_per_layer, "orb")
        # early XJX (distance-binned)
        self._alloc(len(self.distance_edges.keys()), "xjx_early")
        # singles
        self._alloc(len(self.singles_list), "singles")
        # U_MES (two perfect matchings)
        self._alloc(len(self.matching_even) + len(self.matching_odd), "mes")
        # U_F,in phases (per qubit)
        self._alloc(self.n_qubits, "theta_f_in")
        # SA-FLR2 (1) doubles
        self._alloc(len(self.doubles_list_1), "doubles1")
        # U_FP (one angle per stage)
        self._alloc(len(self.ufp_stages), "ufp")
        # EXJXdb: doubles + J bins
        self._alloc(len(self.exjx_doubles), "exjx_theta")
        self._alloc(len(self.distance_edges.keys()), "exjx_gamma")
        # Geminal G1
        self._alloc(len(self.matching_even), "xi1")
        # U_F,out phases (per qubit, unless shared)
        if self.share_f_phases:
            self.param_slices["theta_f_out"] = self.param_slices["theta_f_in"]
        else:
            self._alloc(self.n_qubits, "theta_f_out")
        # SA-FLR2 (2) doubles
        self._alloc(len(self.doubles_list_2), "doubles2")
        # Geminal G2
        self._alloc(len(self.matching_even), "xi2")
        # late XJX (distance-binned)
        self._alloc(len(self.distance_edges.keys()), "xjx_late")
        # pruned local pair phases (nearest neighbours)
        self._alloc(len(self.nn_edges), "loc")

    # ---------------------------- gate primitives ----------------------------
    @staticmethod
    def _givens_cnot(theta: float, i, j) -> None:
        # Particle-number-preserving mixing proxy using CNOT ladder
        qml.CNOT(wires=[j, i])
        qml.RY(theta, wires=i)
        qml.CNOT(wires=[j, i])

    @staticmethod
    def _phase_gadget(group: List, phi: float) -> None:
        # Implements exp(-i phi Z_1 Z_2 ... Z_k)
        if len(group) < 2:
            qml.RZ(2.0 * phi, wires=group[0])
            return
        targets = list(group)
        last = targets[-1]
        for t in targets[:-1]:
            qml.CNOT(wires=[t, last])
        qml.RZ(2.0 * phi, wires=last)
        for t in reversed(targets[:-1]):
            qml.CNOT(wires=[t, last])

    def _apply_distance_binned_jastrow(self, gamma_bins: List[float]) -> None:
        # Controlled-phase per distance bin across all corresponding edges
        for d_idx, d in enumerate(sorted(self.distance_edges.keys())):
            gamma = gamma_bins[d_idx]
            for (a, b) in self.distance_edges[d]:
                qml.CPhase(gamma, wires=[self._w(a), self._w(b)])
        # Optional low-rank gadgetized multi-qubit Z strings
        if self.use_tree_gadgets and len(self.gadget_groups) > 0:
            # Share a small fraction of the total phase budget across gadgets using last bin scale
            phi_ref = gamma_bins[-1] if len(gamma_bins) > 0 else 0.0
            for g in self.gadget_groups:
                mapped = [self._w(t) for t in g]
                self._phase_gadget(mapped, phi_ref / max(1, len(self.gadget_groups)))

    def _apply_matchings(self, thetas: List[float], layers: int = 1) -> None:
        idx = 0
        for _ in range(layers):
            for (a, b) in self.matching_even:
                self._givens_cnot(theta=thetas[idx], i=self._w(a), j=self._w(b))
                idx += 1
            for (a, b) in self.matching_odd:
                self._givens_cnot(theta=thetas[idx], i=self._w(a), j=self._w(b))
                idx += 1

    def _apply_mes(self, thetas: List[float]) -> None:
        idx = 0
        for (a, b) in self.matching_even:
            self._givens_cnot(theta=thetas[idx], i=self._w(a), j=self._w(b))
            idx += 1
        for (a, b) in self.matching_odd:
            self._givens_cnot(theta=thetas[idx], i=self._w(a), j=self._w(b))
            idx += 1

    def _apply_ufp(self, omegas: List[float], inverse: bool = False) -> None:
        stages = list(reversed(self.ufp_stages)) if inverse else self.ufp_stages
        angles = list(reversed(omegas)) if inverse else omegas
        for s, pairs in enumerate(stages):
            ang = angles[s] if s < len(angles) else 0.0
            for (a, b) in pairs:
                # Diagonal pairing phase proxy
                qml.CPhase(ang, wires=[self._w(a), self._w(b)])

    # ---------------------------- circuit definition ----------------------------
    def circuit(self, params) -> None:
        """Define the H-EXPR SLR2-UFP v2 ansatz circuit.

        Args:
            params (array-like): flat parameter vector with length self.n_params.
                Do not reassign or modify `params`. Access by index only.
        """
        # Hartree-Fock reference state (JW ordering proxy: first ne qubits set to |1>)
        occ = np.zeros((self.n_qubits,), dtype=int)
        occ[: int(self.n_electrons)] = 1
        qml.BasisState(state=occ, wires=self.wires)

        # Slice helpers
        def sl(name: str) -> slice:
            return self.param_slices[name]

        # U_orb (FLO-like Givens)
        if self.n_orb_layers > 0 and (sl("orb").stop - sl("orb").start) > 0:
            thetas_orb = [params[i] for i in range(sl("orb").start, sl("orb").stop)]
            self._apply_matchings(thetas=thetas_orb, layers=self.n_orb_layers)

        # U_XJX early (distance-binned + optional low-rank gadgets)
        if (sl("xjx_early").stop - sl("xjx_early").start) > 0:
            gam_early = [params[i] for i in range(sl("xjx_early").start, sl("xjx_early").stop)]
            self._apply_distance_binned_jastrow(gamma_bins=gam_early)

        # U_singles (selected)
        if (sl("singles").stop - sl("singles").start) > 0 and len(self.singles_list) > 0:
            for idx, (h, p) in enumerate(self.singles_list):
                angle = params[sl("singles").start + idx]
                qml.SingleExcitation(angle, wires=[self._w(h), self._w(p)])

        # U_MES (two perfect matchings)
        if (sl("mes").stop - sl("mes").start) > 0:
            thetas_mes = [params[i] for i in range(sl("mes").start, sl("mes").stop)]
            self._apply_mes(thetas=thetas_mes)

        # U_F,in phases
        if (sl("theta_f_in").stop - sl("theta_f_in").start) > 0:
            for q in range(self.n_qubits):
                phi = params[sl("theta_f_in").start + q]
                qml.RZ(phi, wires=self._w(q))

        # SA-FLR2 (1) doubles
        if (sl("doubles1").stop - sl("doubles1").start) > 0 and len(self.doubles_list_1) > 0:
            for idx, (h1, h2, p1, p2) in enumerate(self.doubles_list_1):
                ang = params[sl("doubles1").start + idx]
                qml.DoubleExcitation(ang, wires=[self._w(h1), self._w(h2), self._w(p1), self._w(p2)])

        # U_FP
        if (sl("ufp").stop - sl("ufp").start) > 0:
            omegas = [params[i] for i in range(sl("ufp").start, sl("ufp").stop)]
            self._apply_ufp(omegas=omegas, inverse=False)

        # U_EXJXdb (S2): Jastrow + selected doubles
        if (sl("exjx_gamma").stop - sl("exjx_gamma").start) > 0:
            gam_exjx = [params[i] for i in range(sl("exjx_gamma").start, sl("exjx_gamma").stop)]
            self._apply_distance_binned_jastrow(gamma_bins=gam_exjx)
        if (sl("exjx_theta").stop - sl("exjx_theta").start) > 0 and len(self.exjx_doubles) > 0:
            for idx, (h1, h2, p1, p2) in enumerate(self.exjx_doubles):
                ang = params[sl("exjx_theta").start + idx]
                qml.DoubleExcitation(ang, wires=[self._w(h1), self._w(h2), self._w(p1), self._w(p2)])

        # Geminal block G1 (iSWAP-based entanglers + per-pair phases)
        if (sl("xi1").stop - sl("xi1").start) > 0 and len(self.matching_even) > 0:
            for idx, (a, b) in enumerate(self.matching_even):
                if self.use_iswap_geminals:
                    qml.ISWAP(wires=[self._w(a), self._w(b)])
                xi = params[sl("xi1").start + idx]
                qml.PhaseShift(xi, wires=self._w(a))
                qml.PhaseShift(-xi, wires=self._w(b))

        # U_F,out^dag phases (shared or own)
        if self.share_f_phases:
            for q in range(self.n_qubits):
                phi = -params[sl("theta_f_in").start + q]
                qml.RZ(phi, wires=self._w(q))
        else:
            if (sl("theta_f_out").stop - sl("theta_f_out").start) > 0:
                for q in range(self.n_qubits):
                    phi = params[sl("theta_f_out").start + q]
                    qml.RZ(phi, wires=self._w(q))

        # SA-FLR2 (2) doubles
        if (sl("doubles2").stop - sl("doubles2").start) > 0 and len(self.doubles_list_2) > 0:
            for idx, (h1, h2, p1, p2) in enumerate(self.doubles_list_2):
                ang = params[sl("doubles2").start + idx]
                qml.DoubleExcitation(ang, wires=[self._w(h1), self._w(h2), self._w(p1), self._w(p2)])

        # U_FP^dagger
        if (sl("ufp").stop - sl("ufp").start) > 0:
            omegas = [params[i] for i in range(sl("ufp").start, sl("ufp").stop)]
            self._apply_ufp(omegas=omegas, inverse=True)

        # Geminal block G2
        if (sl("xi2").stop - sl("xi2").start) > 0 and len(self.matching_even) > 0:
            for idx, (a, b) in enumerate(self.matching_even):
                if self.use_iswap_geminals:
                    qml.ISWAP(wires=[self._w(a), self._w(b)])
                xi = params[sl("xi2").start + idx]
                qml.PhaseShift(xi, wires=self._w(a))
                qml.PhaseShift(-xi, wires=self._w(b))

        # U_XJX late
        if (sl("xjx_late").stop - sl("xjx_late").start) > 0:
            gam_late = [params[i] for i in range(sl("xjx_late").start, sl("xjx_late").stop)]
            self._apply_distance_binned_jastrow(gamma_bins=gam_late)

        # Local pruned pair phases (nearest neighbours)
        if (sl("loc").stop - sl("loc").start) > 0 and len(self.nn_edges) > 0:
            for idx, (a, b) in enumerate(self.nn_edges):
                phi = params[sl("loc").start + idx]
                qml.CPhase(phi, wires=[self._w(a), self._w(b)])
