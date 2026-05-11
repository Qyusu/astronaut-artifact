from typing import cast, List, Tuple, Dict, Set, Optional
from math import ceil, log2

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HEx_OVB_ER_HybrOV_J2(BaseVQEAnsatz):
    """HEx-OVB-ER+HybrOV-J2 ansatz (S^2-Exact by default, optional Controlled-Relax cross-spin terms).

    Builder-locked twin entanglers: a single parameter is used for both spin channels (alpha/beta)
    for each spatial-orbital edge. The circuit applies identical two-qubit gates on (pα,qα) and
    (pβ,qβ) using the same parameter, guaranteeing [S^2, U]=0 in the default mode.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        cluster_count (int, optional): number of parameter clusters for tying OV/Hybrid edges. Defaults to 5.
        c_cap (float, optional): cap multiplier c in M = min(ceil(0.05*n_occ*n_vir), c*N_s). Defaults to 1.0.
        use_controlled_relax (bool, optional): enable cross-spin relaxed couplings. Defaults to False.
        relax_frac (float, optional): fraction of selected OV edges to apply relaxed couplings on when enabled. Defaults to 0.25.
        spin_ordering (str, optional): wire ordering of spins: 'interleaved' (pα,pβ,...) or 'block' (all α then all β). Defaults to 'interleaved'.
        apply_pre_heis (bool, optional): include adjacent-orbital pre Heisenberg layer. Defaults to True.
        apply_butterfly (bool, optional): include log-depth butterfly OV mixing. Defaults to True.
        apply_hybrid (bool, optional): include capped Hybrid-OV layer. Defaults to True.
        j2_block (bool, optional): include per-orbital Jastrow-2 ZZ and Z phases. Defaults to True.
        global_butterfly (bool, optional): tie one global angle per butterfly depth t (stage-0 warmup style). Defaults to True.

    Notes:
        - The ansatz is qubit-count agnostic and derives occupancies from the Hamiltonian.
        - No measurement operations are included here; this is a pure state-preparation ansatz.
        - Parameter initialization is handled externally by the optimizer; however, small initial
          angles in [0.02, 0.1] are recommended for entanglers in practice.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        cluster_count: int = 5,
        c_cap: float = 1.0,
        use_controlled_relax: bool = False,
        relax_frac: float = 0.25,
        spin_ordering: str = "interleaved",
        apply_pre_heis: bool = True,
        apply_butterfly: bool = True,
        apply_hybrid: bool = True,
        j2_block: bool = True,
        global_butterfly: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Basic counts
        self.N_s: int = int(self.n_qubits)  # spin orbitals == wires used
        self.N_orb: int = max(0, self.N_s // 2)  # spatial orbitals

        # Electrons (prefer active if available/meaningful)
        try:
            e_active = int(self.hamiltonian.get_active_electrons())
        except Exception:
            e_active = 0
        if e_active <= 0:
            try:
                e_active = int(self.hamiltonian.get_electrons())
            except Exception:
                e_active = 0
        self.n_elec: int = max(0, min(self.N_s, e_active))

        # Closed-shell assumption for reference (singlet default)
        self.n_occ_spatial: int = max(0, min(self.N_orb, self.n_elec // 2))
        self.n_vir_spatial: int = max(0, self.N_orb - self.n_occ_spatial)

        # Config
        self.cluster_count: int = max(1, int(cluster_count))
        self.c_cap: float = float(c_cap)
        self.use_controlled_relax: bool = bool(use_controlled_relax)
        self.relax_frac: float = float(relax_frac)
        self.spin_ordering: str = spin_ordering if spin_ordering in ("interleaved", "block") else "interleaved"
        self.apply_pre_heis: bool = bool(apply_pre_heis)
        self.apply_butterfly: bool = bool(apply_butterfly)
        self.apply_hybrid: bool = bool(apply_hybrid)
        self.j2_block: bool = bool(j2_block)
        self.global_butterfly: bool = bool(global_butterfly)

        # Edge construction
        self.pre_edges: List[Tuple[int, int]] = []  # [(p,q)] spatial indices
        if self.apply_pre_heis and self.N_orb >= 2:
            self.pre_edges = [(i, i + 1) for i in range(self.N_orb - 1)]

        # All OV edges (occupied -> virtual)
        all_ov: List[Tuple[int, int]] = []
        if self.n_occ_spatial > 0 and self.n_vir_spatial > 0:
            for o in range(self.n_occ_spatial):
                for v in range(self.n_occ_spatial, self.N_orb):
                    all_ov.append((o, v))

        # Mandatory cap M
        cap_linear = int(ceil(self.c_cap * self.N_s))
        cap_chem = int(ceil(0.05 * self.n_occ_spatial * self.n_vir_spatial)) if (self.n_occ_spatial > 0 and self.n_vir_spatial > 0) else 0
        M = min(cap_chem, cap_linear)
        M = max(0, M)

        # Primary OV subset (lexicographic deterministic)
        self.ov_edges: List[Tuple[int, int]] = all_ov[:M] if M > 0 else []

        # Butterfly edges depth
        if self.n_vir_spatial > 0:
            self.bfly_depth: int = int(ceil(log2(self.n_vir_spatial)))
        else:
            self.bfly_depth = 0
        self.bfly_pairs: List[Tuple[int, int]] = []
        if self.apply_butterfly and self.bfly_depth > 0 and self.n_occ_spatial > 0:
            for t in range(self.bfly_depth):
                for o in range(self.n_occ_spatial):
                    v_index = (o ^ (1 << t)) % self.n_vir_spatial
                    v = self.n_occ_spatial + v_index
                    self.bfly_pairs.append((o, v))

        # Hybrid-OV extra subset (different sweep order to diversify edges)
        self.hyb_edges: List[Tuple[int, int]] = []
        if self.apply_hybrid and M > 0:
            used: Set[Tuple[int, int]] = set(self.ov_edges)
            for pair in reversed(all_ov):
                if pair not in used:
                    self.hyb_edges.append(pair)
                    used.add(pair)
                if len(self.hyb_edges) >= M:
                    break

        # Controlled-relax edge subset (fraction of OV)
        self.relax_edges: List[Tuple[int, int]] = []
        if self.use_controlled_relax and len(self.ov_edges) > 0:
            k_relax = max(0, int(ceil(self.relax_frac * len(self.ov_edges))))
            self.relax_edges = self.ov_edges[:k_relax]

        # Parameter layout (slices)
        self._slices: Dict[str, Tuple[int, int]] = {}
        pidx = 0

        # Start phase per spatial orbital (twin RZ)
        self._slices["start_phase"] = (pidx, pidx + self.N_orb)
        pidx += self.N_orb

        # Pre Heisenberg (cluster-tied)
        if len(self.pre_edges) > 0:
            n_pre = min(self.cluster_count, len(self.pre_edges))
            self._slices["pre_heis"] = (pidx, pidx + n_pre)
            pidx += n_pre

        # OV Heisenberg (cluster-tied)
        if len(self.ov_edges) > 0:
            n_ov = min(self.cluster_count, len(self.ov_edges))
            self._slices["ov_heis"] = (pidx, pidx + n_ov)
            pidx += n_ov

        # Butterfly
        if self.apply_butterfly and self.bfly_depth > 0 and len(self.bfly_pairs) > 0:
            if self.global_butterfly:
                n_bfly = self.bfly_depth  # one per depth t (global shared angle per stage)
            else:
                n_bfly = min(self.cluster_count, len(self.bfly_pairs))
            self._slices["bfly"] = (pidx, pidx + n_bfly)
            pidx += n_bfly

        # Hybrid OV (cluster-tied)
        if len(self.hyb_edges) > 0:
            n_hyb = min(self.cluster_count, len(self.hyb_edges))
            self._slices["hyb"] = (pidx, pidx + n_hyb)
            pidx += n_hyb

        # J2 block per spatial orbital
        if self.j2_block and self.N_orb > 0:
            # ZZ strengths (phi_k)
            self._slices["j2_phi"] = (pidx, pidx + self.N_orb)
            pidx += self.N_orb
            # 1-body Z phases (psi_k)
            self._slices["j2_psi"] = (pidx, pidx + self.N_orb)
            pidx += self.N_orb

        # Controlled-relax (cluster-tied)
        if self.use_controlled_relax and len(self.relax_edges) > 0:
            n_relax = min(self.cluster_count, len(self.relax_edges))
            self._slices["relax"] = (pidx, pidx + n_relax)
            pidx += n_relax

        # End phase per spatial orbital (twin RZ)
        self._slices["end_phase"] = (pidx, pidx + self.N_orb)
        pidx += self.N_orb

        self.n_params = max(1, pidx)

    # ----------------------------- helpers -----------------------------
    def _spin_wires(self, p: int) -> Tuple[int, int]:
        if self.spin_ordering == "interleaved":
            a = 2 * p
            b = 2 * p + 1
        else:  # block: all alpha then all beta
            a = p
            b = p + self.N_orb
        return a, b

    @staticmethod
    def _cluster_pick(param_block: Tuple[int, int], edge_index: int, n_cluster_params: int, params: qml.numpy.ndarray) -> float:
        # Map an edge index to a tied parameter index in [0, n_cluster_params)
        # Returned as a scalar from params
        base, end = param_block
        if n_cluster_params <= 0:
            # Should not happen; fallback to first if block exists
            n_cluster_params = max(1, end - base)
        offset = edge_index % n_cluster_params
        return params[base + offset]

    def _apply_twin_heisenberg(self, theta: float, p: int, q: int) -> None:
        # Enforce the same theta on both spin channels (builder-locked)
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        # alpha-alpha
        qml.IsingXX(phi=theta, wires=[pa, qa])
        qml.IsingYY(phi=theta, wires=[pa, qa])
        qml.IsingZZ(phi=theta, wires=[pa, qa])
        # beta-beta
        qml.IsingXX(phi=theta, wires=[pb, qb])
        qml.IsingYY(phi=theta, wires=[pb, qb])
        qml.IsingZZ(phi=theta, wires=[pb, qb])

    def _apply_relaxed_cross_spin(self, eta: float, p: int, q: int) -> None:
        # Cross-spin relaxed generator: sum of XX+YY across (pα,qβ) and (pβ,qα)
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        # pα - qβ
        qml.IsingXX(phi=eta, wires=[pa, qb])
        qml.IsingYY(phi=eta, wires=[pa, qb])
        # pβ - qα
        qml.IsingXX(phi=eta, wires=[pb, qa])
        qml.IsingYY(phi=eta, wires=[pb, qa])

    # ------------------------------ circuit ----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HEx-OVB-ER+HybrOV-J2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Hartree-Fock reference (closed shell): flip the first n_elec spin-orbitals
        for i in range(self.n_elec):
            qml.PauliX(wires=i)

        # Start phases (twin RZ on each spatial orbital)
        s0, s1 = self._slices["start_phase"]
        for p in range(self.N_orb):
            ang = params[s0 + p]
            pa, pb = self._spin_wires(p)
            qml.RZ(phi=ang, wires=pa)
            qml.RZ(phi=ang, wires=pb)

        # Pre Heisenberg adjacent spatial orbital mixing
        if "pre_heis" in self._slices and len(self.pre_edges) > 0:
            b = self._slices["pre_heis"]
            n_pre = min(self.cluster_count, len(self.pre_edges))
            for ei, (p, q) in enumerate(self.pre_edges):
                theta = self._cluster_pick(b, ei, n_pre, params)
                self._apply_twin_heisenberg(theta=theta, p=p, q=q)

        # OV Heisenberg entanglers with cap and parameter tying
        if "ov_heis" in self._slices and len(self.ov_edges) > 0:
            b = self._slices["ov_heis"]
            n_ov = min(self.cluster_count, len(self.ov_edges))
            for ei, (p, q) in enumerate(self.ov_edges):
                alpha = self._cluster_pick(b, ei, n_ov, params)
                self._apply_twin_heisenberg(theta=alpha, p=p, q=q)

        # Butterfly stages (global angle per depth t or cluster-tied across edges)
        if "bfly" in self._slices and self.bfly_depth > 0 and len(self.bfly_pairs) > 0:
            b0, b1 = self._slices["bfly"]
            if self.global_butterfly:
                # One parameter per depth t, shared for all o
                # Build list of pairs per depth
                if self.n_vir_spatial > 0 and self.n_occ_spatial > 0:
                    for t in range(self.bfly_depth):
                        theta_t = params[b0 + t]
                        for o in range(self.n_occ_spatial):
                            v_index = (o ^ (1 << t)) % self.n_vir_spatial
                            v = self.n_occ_spatial + v_index
                            self._apply_twin_heisenberg(theta=theta_t, p=o, q=v)
            else:
                n_bfly = min(self.cluster_count, len(self.bfly_pairs))
                for ei, (p, q) in enumerate(self.bfly_pairs):
                    theta = self._cluster_pick((b0, b1), ei, n_bfly, params)
                    self._apply_twin_heisenberg(theta=theta, p=p, q=q)

        # Hybrid OV layer (additional diversified edges)
        if "hyb" in self._slices and len(self.hyb_edges) > 0:
            b = self._slices["hyb"]
            n_hyb = min(self.cluster_count, len(self.hyb_edges))
            for ei, (p, q) in enumerate(self.hyb_edges):
                alpha = self._cluster_pick(b, ei, n_hyb, params)
                self._apply_twin_heisenberg(theta=alpha, p=p, q=q)

        # J2 block: per-orbital ZZ and Z phases
        if self.j2_block and "j2_phi" in self._slices and "j2_psi" in self._slices:
            pphi0, pphi1 = self._slices["j2_phi"]
            ppsi0, ppsi1 = self._slices["j2_psi"]
            for p in range(self.N_orb):
                pa, pb = self._spin_wires(p)
                phi_k = params[pphi0 + p]
                psi_k = params[ppsi0 + p]
                # Implement exp(-i phi ZZ) and exp(-i psi Z) via IsingZZ(2*phi) and RZ(2*psi)
                qml.IsingZZ(phi=2.0 * phi_k, wires=[pa, pb])
                qml.RZ(phi=2.0 * psi_k, wires=pa)
                qml.RZ(phi=2.0 * psi_k, wires=pb)

        # Optional Controlled-Relax cross-spin couplings
        if self.use_controlled_relax and "relax" in self._slices and len(self.relax_edges) > 0:
            b = self._slices["relax"]
            n_relax = min(self.cluster_count, len(self.relax_edges))
            for ei, (p, q) in enumerate(self.relax_edges):
                eta = self._cluster_pick(b, ei, n_relax, params)
                self._apply_relaxed_cross_spin(eta=eta, p=p, q=q)

        # End phases (twin RZ)
        e0, e1 = self._slices["end_phase"]
        for p in range(self.N_orb):
            ang = params[e0 + p]
            pa, pb = self._spin_wires(p)
            qml.RZ(phi=ang, wires=pa)
            qml.RZ(phi=ang, wires=pb)
