from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SymOVSU2CGv3Ansatz(BaseVQEAnsatz):
    """Sym-OVSU2-CG v3: Diagnostic-Driven OV-First SU(2) with Adaptive Gadgeting and Robust Selection.

    This ansatz prepares an HF reference, applies calibrated pre-circulant XY mixing layers
    (non-trainable), followed by L_main layers of particle-number-conserving OV-first SU(2)
    SingleExcitation blocks on a robustly selected set of occupied-virtual (OV) pairs.
    Optionally, sparse hop pairs and cost-effective XY gadget pairs can be appended.

    The construction is independent of the system size; the set of wire pairs is determined
    at initialization using only Hamiltonian-accessor methods and user-tunable hyperparameters.

    Args:
        device (BaseDevice): backend device wrapper (unused here but retained for API compatibility).
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper.
        L_main (int, optional): number of main SU(2) OV layers. Defaults to 2.
        pre_circ_depth (int, optional): number of pre-circulant distance bins |D|. Defaults to 1.
        pre_circ_kappa (float, optional): baseline small angle for each pre-circulant bin. Defaults to 0.02.
        pre_circ_kappas (Optional[Sequence[float]], optional): overrides per-distance kappas; if provided and
            length < pre_circ_depth it is padded by the last value; values are clamped to 0.05. Defaults to None.
        alpha_pair_budget (float, optional): OV block budget as a fraction of active orbitals (≤1). Defaults to 0.5.
        degree_cap (int, optional): per-qubit degree cap enforced during pair selection. Defaults to 2.
        preserve_spin (bool, optional): restrict OV pairs to same-spin indices (even-even and odd-odd). Defaults True.
        ring_topology (bool, optional): use ring distance for robust locality ordering. Defaults to True.
        enable_sparse_hops (Optional[bool], optional): enable additional sparse hop pairs (20% of OV blocks). If None,
            a conservative heuristic is used (False for small systems, True for very large). Defaults to None.
        hop_fraction (float, optional): fraction of OV count allocated to sparse hops when enabled. Defaults to 0.2.
        enable_gadgets (Optional[bool], optional): enable XY gadget pairs chosen from long-distance bins. If None,
            a conservative heuristic is used (False by default). Defaults to None.
        gadget_budget_fraction (float, optional): fraction of two-qubit budget allocated to gadgets. Defaults to 0.25.
        gadget_variant (str, optional): gadget variant label: 'A' (XX+YY), 'B' (nested/trotter-like), 'C' (ancilla-like).
            Variants map to the same XY primitive here; label is retained for bookkeeping. Defaults to 'B'.
        auto_tune_pre_circ (bool, optional): apply conservative attenuation tuning for kappas based on system size
            and depth (keeps angles small to preserve trainability). Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_main: int = 2,
        pre_circ_depth: int = 1,
        pre_circ_kappa: float = 0.02,
        pre_circ_kappas: Optional[Sequence[float]] = None,
        alpha_pair_budget: float = 0.5,
        degree_cap: int = 2,
        preserve_spin: bool = True,
        ring_topology: bool = True,
        enable_sparse_hops: Optional[bool] = None,
        hop_fraction: float = 0.2,
        enable_gadgets: Optional[bool] = None,
        gadget_budget_fraction: float = 0.25,
        gadget_variant: str = "B",
        auto_tune_pre_circ: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic system sizes via allowed accessors
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals: int = self.hamiltonian.get_spin_orbitals()
        self.n_electrons: int = self.hamiltonian.get_electrons()
        self.n_active_orbitals: int = self.hamiltonian.get_active_orbitals()
        self.n_active_spin_orbitals: int = self.hamiltonian.get_active_spin_orbitals()

        # Hyperparameters
        self.L_main: int = max(1, int(L_main))
        self.pre_circ_depth: int = max(0, int(pre_circ_depth))
        self.alpha_pair_budget: float = float(alpha_pair_budget)
        self.degree_cap: int = max(1, int(degree_cap))
        self.preserve_spin: bool = bool(preserve_spin)
        self.ring_topology: bool = bool(ring_topology)
        self.hop_fraction: float = float(hop_fraction)
        self.gadget_budget_fraction: float = float(gadget_budget_fraction)
        self.gadget_variant: str = str(gadget_variant).upper()

        # Conservative defaults for enabling optional features
        if enable_sparse_hops is None:
            # Enable only for fairly large registers by default
            self.enable_sparse_hops: bool = self.n_qubits >= 24
        else:
            self.enable_sparse_hops = bool(enable_sparse_hops)

        if enable_gadgets is None:
            # Off by default; enable explicitly when desired
            self.enable_gadgets: bool = False
        else:
            self.enable_gadgets = bool(enable_gadgets)

        # Build HF reference bitstring (first n_electrons occupied)
        self.hf_bitstring: List[int] = [1 if i < self.n_electrons else 0 for i in range(self.n_qubits)]

        # Pre-circulant kappas per distance bin
        if self.pre_circ_depth == 0:
            self.pre_circ_kappas: List[float] = []
        else:
            if pre_circ_kappas is None or len(pre_circ_kappas) == 0:
                kappas = [float(pre_circ_kappa)] * self.pre_circ_depth
            else:
                kappas = list(pre_circ_kappas[: self.pre_circ_depth])
                while len(kappas) < self.pre_circ_depth:
                    kappas.append(kappas[-1])
            # Auto-tune attenuation conservatively to preserve trainability
            if auto_tune_pre_circ:
                tuned: List[float] = []
                for d, k in enumerate(kappas, start=1):
                    k_eff = float(k)
                    if self.n_qubits >= 12 and self.pre_circ_depth >= 2:
                        k_eff *= 0.5
                    if self.n_qubits >= 20 and self.pre_circ_depth >= 3:
                        k_eff *= 0.5
                    tuned.append(min(k_eff, 0.05))  # cap
                self.pre_circ_kappas = tuned
            else:
                self.pre_circ_kappas = [min(float(k), 0.05) for k in kappas]

        # Determine selection budget from active space information
        m_active_orb = self.n_active_orbitals if self.n_active_orbitals > 0 else max(1, self.n_spin_orbitals // 2)
        ov_budget = max(1, int(self.alpha_pair_budget * float(m_active_orb)))

        # Build candidate OV set and select robust subset
        self.ov_pairs: List[Tuple[int, int]] = self._select_ov_pairs(
            budget=ov_budget, preserve_spin=self.preserve_spin, degree_cap=self.degree_cap
        )

        # Optional sparse hops (subset of long-distance OV-like pairs not already selected)
        self.hop_pairs: List[Tuple[int, int]] = []
        if self.enable_sparse_hops and len(self.ov_pairs) > 0:
            target_hops = max(0, int(self.hop_fraction * len(self.ov_pairs)))
            if target_hops > 0:
                self.hop_pairs = self._select_sparse_hops(
                    exclude=set(self.ov_pairs), target=target_hops, preserve_spin=self.preserve_spin, degree_cap=self.degree_cap
                )

        # Optional gadget pairs (long-distance XY effective terms)
        self.gadget_pairs: List[Tuple[int, int]] = []
        if self.enable_gadgets:
            base_count = len(self.ov_pairs) + len(self.hop_pairs)
            gadget_budget = max(0, int(self.gadget_budget_fraction * max(1, base_count)))
            if gadget_budget > 0:
                self.gadget_pairs = self._select_gadgets(
                    exclude=set(self.ov_pairs) | set(self.hop_pairs), target=gadget_budget, preserve_spin=self.preserve_spin
                )

        # Parameter accounting: main SU(2) layers + gadgets (single layer)
        self.params_layout = {
            "L_main": self.L_main,
            "ov_count": len(self.ov_pairs),
            "hop_count": len(self.hop_pairs),
            "gadget_count": len(self.gadget_pairs),
        }
        self._main_params_count = self.L_main * (len(self.ov_pairs) + len(self.hop_pairs))
        self._gadget_params_count = len(self.gadget_pairs)
        self.n_params: int = self._main_params_count + self._gadget_params_count

    def _distance(self, i: int, j: int) -> int:
        """Compute wire distance, optionally on a ring."""
        if not self.ring_topology:
            return abs(i - j)
        n = self.n_qubits
        d = abs(i - j)
        return min(d, n - d)

    def _partition_spin(self, indices: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Partition indices by parity as a proxy for spin channels (even=alpha, odd=beta)."""
        even = [w for w in indices if (w % 2) == 0]
        odd = [w for w in indices if (w % 2) == 1]
        return even, odd

    def _candidate_pairs(self, preserve_spin: bool) -> List[Tuple[int, int, int]]:
        """Build all OV candidates with distances; returns list of (dist, o, v)."""
        occ = list(range(0, min(self.n_electrons, self.n_qubits)))
        virt = list(range(min(self.n_electrons, self.n_qubits), self.n_qubits))
        if preserve_spin:
            occ_e, occ_o = self._partition_spin(occ)
            vir_e, vir_o = self._partition_spin(virt)
            groups = [(occ_e, vir_e), (occ_o, vir_o)]
        else:
            groups = [(occ, virt)]
        cand: List[Tuple[int, int, int]] = []
        for O, V in groups:
            for o in O:
                for v in V:
                    dist = self._distance(o, v)
                    cand.append((dist, o, v))
        cand.sort(key=lambda t: (t[0], t[1], t[2]))
        return cand

    def _select_ov_pairs(self, budget: int, preserve_spin: bool, degree_cap: int) -> List[Tuple[int, int]]:
        candidates = self._candidate_pairs(preserve_spin=preserve_spin)
        deg = [0] * self.n_qubits
        selected: List[Tuple[int, int]] = []
        used = set()
        for dist, o, v in candidates:
            if (o, v) in used or (v, o) in used:
                continue
            if deg[o] >= degree_cap or deg[v] >= degree_cap:
                continue
            selected.append((o, v))
            used.add((o, v))
            deg[o] += 1
            deg[v] += 1
            if len(selected) >= budget:
                break
        return selected

    def _select_sparse_hops(
        self,
        exclude: set,
        target: int,
        preserve_spin: bool,
        degree_cap: int,
    ) -> List[Tuple[int, int]]:
        candidates = self._candidate_pairs(preserve_spin=preserve_spin)
        # Prefer long-distance pairs for hops
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
        deg = [0] * self.n_qubits
        for (o, v) in exclude:
            deg[o] += 1
            deg[v] += 1
        selected: List[Tuple[int, int]] = []
        used = set(exclude)
        for dist, o, v in candidates:
            if (o, v) in used or (v, o) in used:
                continue
            if dist <= 1:
                continue
            if deg[o] >= degree_cap or deg[v] >= degree_cap:
                continue
            selected.append((o, v))
            used.add((o, v))
            deg[o] += 1
            deg[v] += 1
            if len(selected) >= target:
                break
        return selected

    def _select_gadgets(
        self,
        exclude: set,
        target: int,
        preserve_spin: bool,
    ) -> List[Tuple[int, int]]:
        candidates = self._candidate_pairs(preserve_spin=preserve_spin)
        # Prefer very long-distance bins for gadgeting
        candidates.sort(key=lambda t: (-t[0], t[1], t[2]))
        selected: List[Tuple[int, int]] = []
        used = set(exclude)
        for dist, i, j in candidates:
            if (i, j) in used or (j, i) in used:
                continue
            if dist <= 1:
                continue
            selected.append((i, j))
            used.add((i, j))
            if len(selected) >= target:
                break
        return selected

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Sym-OVSU2-CG v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                Note: params is managed by the optimizer; do not reassign it.
        """
        # 1) HF reference state
        qml.BasisState(state=qml.numpy.array(self.hf_bitstring, dtype=int), wires=list(range(self.n_qubits)))

        # 2) Pre-circulant XY mixing layers (non-trainable, small angles)
        #    Implements exp(-i kappa/2 (XX + YY)) per selected distance bin
        for d_idx, kappa in enumerate(self.pre_circ_kappas, start=1):
            if abs(kappa) <= 0.0:
                continue
            for i in range(self.n_qubits):
                j = (i + d_idx) % self.n_qubits
                if i == j:
                    continue
                qml.IsingXX(phi=kappa, wires=[i, j])
                qml.IsingYY(phi=kappa, wires=[i, j])

        # 3) Main OV-first SU(2) layers
        p = 0
        for _ in range(self.L_main):
            # OV pairs
            for (o, v) in self.ov_pairs:
                qml.SingleExcitation(phi=params[p], wires=[o, v])
                p += 1
            # Optional sparse hops
            for (o, v) in self.hop_pairs:
                qml.SingleExcitation(phi=params[p], wires=[o, v])
                p += 1

        # 4) Optional gadget layer using XY effective interaction per selected pair
        if self.enable_gadgets and len(self.gadget_pairs) > 0:
            for (i, j) in self.gadget_pairs:
                # One parameter shared by XX and YY to emulate exp(-i theta/2 (XX+YY))
                qml.IsingXX(phi=params[p], wires=[i, j])
                qml.IsingYY(phi=params[p], wires=[i, j])
                p += 1

        # Ensure all parameters are consumed if provided correctly; silent if exact.
        return
