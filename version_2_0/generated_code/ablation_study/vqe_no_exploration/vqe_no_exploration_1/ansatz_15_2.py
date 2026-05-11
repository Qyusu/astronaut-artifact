from typing import cast, Dict, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from itertools import combinations
import numpy as np


class CExprSLR2UFP(BaseVQEAnsatz):
    """C-EXPR SLR2-UFP ansatz (device-aware, measurement-aware, ablation-tested plan)

    Implements the circuit structure described in the idea using PennyLane ops.
    Programmatically builds from active-space size; prepares HF, then applies blocks:

    |Psi> = U_pair_loc^pruned U_gem^(G2) U_SA-FLR2^(2) U_F,out^\u2020 U_EXJX^{S2}
            U_gem^(G1) U_FP^\u2020 U_SA-FLR2^(1) U_FP U_F,in U_MES^{shared}
            U_singles U_XJX(early) U_orb |HF>

    All trainable parameters are provided via `params` in the circuit call.

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (use get_* methods only)
        n_orb_layers (int): number of orbital Givens layers (default=1)
        k_ZZ (int): distance bins for XJX Jastrow (default=3)
        r_J (int): number of low-rank Z-gadget groups (default=4)
        group_size (int): size of Z-strings per gadget (default=4)
        r_exjx (int): number of EXJX double-excitation channels (default=2)
        max_singles (Optional[int]): cap for singles (default adaptive: 2*N)
        max_doubles_1 (Optional[int]): cap for SA-FLR2 pass 1 (default=8)
        max_doubles_2 (Optional[int]): cap for SA-FLR2 pass 2 (default=8)
        share_f_phases (bool): share F-in and F-out phases (default=False)
        use_ring (bool): ring boundary for matchings (default=True)
        use_tree_gadgets (bool): enable multi-qubit phase gadgets (default=True)
        use_iswap_geminals (bool): use iSWAP entanglers in geminal blocks (default=True)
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
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Determine electrons (prefer active; fallback to total; else half-filling)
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

        # Topology and selections
        # Use the device's declared wire labels if available to avoid wire mismatches
        dev_obj = getattr(self.device, "device", self.device)
        dev_wires = getattr(dev_obj, "wires", None)
        if dev_wires is not None:
            self.wires: List = list(dev_wires)
        else:
            self.wires = list(range(self.n_qubits))
        # Early validation to surface configuration issues clearly
        if len(self.wires) < self.n_qubits:
            raise ValueError(
                f"Device provides {len(self.wires)} wires but Hamiltonian requires {self.n_qubits}. "
                "Increase device wires or reduce the problem size."
            )

        self._build_matchings()
        self._build_distance_edges()
        self._build_gadget_groups()
        self._build_excitations(
            max_singles=max_singles,
            max_doubles_1=max_doubles_1,
            max_doubles_2=max_doubles_2,
        )
        self._build_u_fp_stages()

        # Parameter bookkeeping
        self.param_slices: Dict[str, slice] = {}
        self.n_params: int = 0
        self._allocate_params()

    # ---------------------------- structure builders ----------------------------
    def _build_matchings(self) -> None:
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
        self.distance_edges: Dict[int, List[Tuple[int, int]]] = {}
        max_bin = min(self.k_ZZ, max(0, self.n_qubits - 1))
        for d in range(1, max_bin + 1):
            edges = [(i, i + d) for i in range(0, self.n_qubits - d)]
            self.distance_edges[d] = edges
        self.nn_edges: List[Tuple[int, int]] = self.distance_edges.get(1, [])

    def _build_gadget_groups(self) -> None:
        groups: List[List[int]] = []
        if self.r_J > 0 and self.n_qubits > 1:
            g = max(2, min(self.group_size, self.n_qubits))
            start = 0
            while len(groups) < self.r_J:
                group = [((start + t) % self.n_qubits) for t in range(g)]
                groups.append(sorted(set(group)))
                start = (start + max(1, g // 2)) % self.n_qubits
        self.gadget_groups = groups

    def _build_excitations(
        self,
        max_singles: Optional[int],
        max_doubles_1: Optional[int],
        max_doubles_2: Optional[int],
    ) -> None:
        # Singles: holes 0..ne-1, particles ne..N-1 (localized JW proxy)
        holes = list(range(min(self.n_electrons, self.n_qubits)))
        parts = list(range(self.n_electrons, self.n_qubits))
        singles_all: List[Tuple[int, int]] = []
        for h in holes:
            for p in parts:
                singles_all.append((h, p))
        singles_all.sort(key=lambda hp: abs(hp[1] - hp[0]))
        cap_singles_default = 2 * self.n_qubits
        cap_singles = max(0, min(len(singles_all), max_singles if isinstance(max_singles, int) else cap_singles_default))
        self.singles_list = singles_all[:cap_singles]

        # Doubles: choose by minimal total separation
        hole_pairs = list(combinations(holes, 2))
        part_pairs = list(combinations(parts, 2))
        doubles_all: List[Tuple[int, int, int, int, int]] = []
        for (h1, h2) in hole_pairs:
            for (p1, p2) in part_pairs:
                score = abs(p1 - h1) + abs(p2 - h2)
                doubles_all.append((h1, h2, p1, p2, score))
        doubles_all.sort(key=lambda x: x[4])
        doubles_pairs = [(h1, h2, p1, p2) for (h1, h2, p1, p2, _) in doubles_all]

        cap_d1 = max(0, min(len(doubles_pairs), max_doubles_1 if isinstance(max_doubles_1, int) else 8))
        cap_d2 = max(0, min(len(doubles_pairs), max_doubles_2 if isinstance(max_doubles_2, int) else 8))
        self.doubles_list_1 = doubles_pairs[:cap_d1]
        self.doubles_list_2 = doubles_pairs[:cap_d2]

        # EXJX channels (top r_exjx)
        self.exjx_doubles = doubles_pairs[: max(0, min(self.r_exjx, len(doubles_pairs)))]

    def _build_u_fp_stages(self) -> None:
        stages: List[List[Tuple[int, int]]] = []
        if self.n_qubits > 1:
            s = 0
            while (1 << s) < self.n_qubits:
                spacing = 1 << s
                pairs: List[Tuple[int, int]] = []
                for i in range(0, self.n_qubits - spacing, 2 * spacing):
                    span = min(spacing, max(0, self.n_qubits - i - spacing))
                    for t in range(span):
                        pairs.append((i + t, i + t + spacing))
                stages.append(pairs)
                s += 1
        self.ufp_stages = stages

    # ---------------------------- parameter allocation ----------------------------
    def _alloc(self, count: int, name: str) -> None:
        start = self.n_params
        end = start + max(0, int(count))
        self.param_slices[name] = slice(start, end)
        self.n_params = end

    def _allocate_params(self) -> None:
        # U_orb: per pair per layer (SingleExcitation angles)
        orb_pairs_per_layer = len(self.matching_even) + len(self.matching_odd)
        self._alloc(self.n_orb_layers * orb_pairs_per_layer, "orb")
        # U_XJX early: one gamma per distance bin
        self._alloc(len(self.distance_edges.keys()), "xjx_early")
        # U_singles
        self._alloc(len(self.singles_list), "singles")
        # U_MES^{shared}: up to two shared angles (even and odd matching if exist)
        mes_shared_count = (1 if len(self.matching_even) > 0 else 0) + (1 if len(self.matching_odd) > 0 else 0)
        self._alloc(mes_shared_count, "mes_shared")
        # U_F,in: per-qubit phases
        self._alloc(self.n_qubits, "theta_f_in")
        # U_FP: one omega per stage
        self._alloc(len(self.ufp_stages), "ufp")
        # SA-FLR2 pass 1: doubles
        self._alloc(len(self.doubles_list_1), "doubles1")
        # Geminal G1: per even-matching pair xi
        self._alloc(len(self.matching_even), "xi1")
        # EXJX: gammas (bins) + selected doubles angles
        self._alloc(len(self.distance_edges.keys()), "exjx_gamma")
        self._alloc(len(self.exjx_doubles), "exjx_theta")
        # U_F,out: per-qubit phases (we'll apply dagger)
        if self.share_f_phases:
            self.param_slices["theta_f_out"] = self.param_slices["theta_f_in"]
        else:
            self._alloc(self.n_qubits, "theta_f_out")
        # SA-FLR2 pass 2: doubles
        self._alloc(len(self.doubles_list_2), "doubles2")
        # Geminal G2
        self._alloc(len(self.matching_even), "xi2")
        # U_pair_loc^{pruned}: nearest-neighbour phases
        self._alloc(len(self.nn_edges), "loc")

    # ---------------------------- gate primitives ----------------------------
    def _w(self, i: int):
        return self.wires[i]

    def _apply_matchings_orb(self, thetas: List[float], layers: int) -> None:
        idx = 0
        for _ in range(layers):
            for (a, b) in self.matching_even:
                qml.SingleExcitation(phi=thetas[idx], wires=[self._w(a), self._w(b)])
                idx += 1
            for (a, b) in self.matching_odd:
                qml.SingleExcitation(phi=thetas[idx], wires=[self._w(a), self._w(b)])
                idx += 1

    @staticmethod
    def _phase_gadget(group: List, phi: float) -> None:
        # Implements exp(-i phi Z...Z)
        if len(group) == 0:
            return
        if len(group) == 1:
            qml.RZ(phi=2.0 * phi, wires=group[0])
            return
        last = group[-1]
        for t in group[:-1]:
            qml.CNOT(wires=[t, last])
        qml.RZ(phi=2.0 * phi, wires=last)
        for t in reversed(group[:-1]):
            qml.CNOT(wires=[t, last])

    def _apply_distance_binned_jastrow(self, gamma_bins: List[float]) -> None:
        # Two-qubit controlled phases per distance bin
        for d_idx, d in enumerate(sorted(self.distance_edges.keys())):
            gamma = gamma_bins[d_idx]
            for (a, b) in self.distance_edges[d]:
                qml.CPhase(phi=gamma, wires=[self._w(a), self._w(b)])
        # Optional multi-qubit gadgets sharing a small phase budget
        if self.use_tree_gadgets and len(self.gadget_groups) > 0 and len(gamma_bins) > 0:
            phi_ref = gamma_bins[-1]
            share = phi_ref / max(1, len(self.gadget_groups))
            for g in self.gadget_groups:
                mapped_group = [self._w(t) for t in g]
                self._phase_gadget(mapped_group, share)

    def _apply_mes_shared(self, angles: List[float]) -> None:
        idx = 0
        if len(self.matching_even) > 0 and idx < len(angles):
            ang_even = angles[idx]
            for (a, b) in self.matching_even:
                qml.SingleExcitation(phi=ang_even, wires=[self._w(a), self._w(b)])
            idx += 1
        if len(self.matching_odd) > 0 and idx < len(angles):
            ang_odd = angles[idx]
            for (a, b) in self.matching_odd:
                qml.SingleExcitation(phi=ang_odd, wires=[self._w(a), self._w(b)])

    def _apply_ufp(self, omegas: List[float], inverse: bool = False) -> None:
        stages = list(reversed(self.ufp_stages)) if inverse else self.ufp_stages
        angles = list(reversed(omegas)) if inverse else omegas
        for s, pairs in enumerate(stages):
            ang = angles[s] if s < len(angles) else 0.0
            for (a, b) in pairs:
                qml.CPhase(phi=ang, wires=[self._w(a), self._w(b)])

    # ---------------------------- circuit definition ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the C-EXPR SLR2-UFP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized (shape: (n_params,)).
                Access elements by index only; do not reassign `params`.
        """
        # Prepare Hartree-Fock reference |HF>
        occ = np.zeros((self.n_qubits,), dtype=int)
        occ[: int(self.n_electrons)] = 1
        qml.BasisState(occ, wires=self.wires)

        def sl(name: str) -> slice:
            return self.param_slices[name]

        # U_orb
        if self.n_orb_layers > 0 and (sl("orb").stop - sl("orb").start) > 0:
            thetas_orb = [params[i] for i in range(sl("orb").start, sl("orb").stop)]
            self._apply_matchings_orb(thetas=thetas_orb, layers=self.n_orb_layers)

        # U_XJX early
        if (sl("xjx_early").stop - sl("xjx_early").start) > 0:
            gam_early = [params[i] for i in range(sl("xjx_early").start, sl("xjx_early").stop)]
            self._apply_distance_binned_jastrow(gamma_bins=gam_early)

        # U_singles
        if (sl("singles").stop - sl("singles").start) > 0 and len(self.singles_list) > 0:
            for idx, (h, p) in enumerate(self.singles_list):
                angle = params[sl("singles").start + idx]
                qml.SingleExcitation(phi=angle, wires=[self._w(h), self._w(p)])

        # U_MES^{shared}
        if (sl("mes_shared").stop - sl("mes_shared").start) > 0:
            mes_angles = [params[i] for i in range(sl("mes_shared").start, sl("mes_shared").stop)]
            self._apply_mes_shared(angles=mes_angles)

        # U_F,in
        if (sl("theta_f_in").stop - sl("theta_f_in").start) > 0:
            for q in range(self.n_qubits):
                phi = params[sl("theta_f_in").start + q]
                qml.RZ(phi=phi, wires=self._w(q))

        # U_FP
        if (sl("ufp").stop - sl("ufp").start) > 0:
            omegas = [params[i] for i in range(sl("ufp").start, sl("ufp").stop)]
            self._apply_ufp(omegas=omegas, inverse=False)

        # SA-FLR2 (1)
        if (sl("doubles1").stop - sl("doubles1").start) > 0 and len(self.doubles_list_1) > 0:
            for idx, (h1, h2, p1, p2) in enumerate(self.doubles_list_1):
                ang = params[sl("doubles1").start + idx]
                qml.DoubleExcitation(phi=ang, wires=[self._w(h1), self._w(h2), self._w(p1), self._w(p2)])

        # U_FP^\u2020
        if (sl("ufp").stop - sl("ufp").start) > 0:
            omegas = [params[i] for i in range(sl("ufp").start, sl("ufp").stop)]
            self._apply_ufp(omegas=omegas, inverse=True)

        # Geminal G1
        if (sl("xi1").stop - sl("xi1").start) > 0 and len(self.matching_even) > 0:
            for idx, (a, b) in enumerate(self.matching_even):
                if self.use_iswap_geminals:
                    qml.ISWAP(wires=[self._w(a), self._w(b)])
                xi = params[sl("xi1").start + idx]
                qml.PhaseShift(phi=xi, wires=self._w(a))
                qml.PhaseShift(phi=-xi, wires=self._w(b))

        # U_EXJX^{S2}
        if (sl("exjx_gamma").stop - sl("exjx_gamma").start) > 0:
            gam_exjx = [params[i] for i in range(sl("exjx_gamma").start, sl("exjx_gamma").stop)]
            self._apply_distance_binned_jastrow(gamma_bins=gam_exjx)
        if (sl("exjx_theta").stop - sl("exjx_theta").start) > 0 and len(self.exjx_doubles) > 0:
            for idx, (h1, h2, p1, p2) in enumerate(self.exjx_doubles):
                ang = params[sl("exjx_theta").start + idx]
                qml.DoubleExcitation(phi=ang, wires=[self._w(h1), self._w(h2), self._w(p1), self._w(p2)])

        # U_F,out^\u2020
        if self.share_f_phases:
            for q in range(self.n_qubits):
                phi = -params[sl("theta_f_in").start + q]
                qml.RZ(phi=phi, wires=self._w(q))
        else:
            if (sl("theta_f_out").stop - sl("theta_f_out").start) > 0:
                for q in range(self.n_qubits):
                    phi = -params[sl("theta_f_out").start + q]
                    qml.RZ(phi=phi, wires=self._w(q))

        # SA-FLR2 (2)
        if (sl("doubles2").stop - sl("doubles2").start) > 0 and len(self.doubles_list_2) > 0:
            for idx, (h1, h2, p1, p2) in enumerate(self.doubles_list_2):
                ang = params[sl("doubles2").start + idx]
                qml.DoubleExcitation(phi=ang, wires=[self._w(h1), self._w(h2), self._w(p1), self._w(p2)])

        # Geminal G2
        if (sl("xi2").stop - sl("xi2").start) > 0 and len(self.matching_even) > 0:
            for idx, (a, b) in enumerate(self.matching_even):
                if self.use_iswap_geminals:
                    qml.ISWAP(wires=[self._w(a), self._w(b)])
                xi = params[sl("xi2").start + idx]
                qml.PhaseShift(phi=xi, wires=self._w(a))
                qml.PhaseShift(phi=-xi, wires=self._w(b))

        # U_pair_loc^{pruned}
        if (sl("loc").stop - sl("loc").start) > 0 and len(self.nn_edges) > 0:
            for idx, (a, b) in enumerate(self.nn_edges):
                phi = params[sl("loc").start + idx]
                qml.CPhase(phi=phi, wires=[self._w(a), self._w(b)])
