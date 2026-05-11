from typing import cast, List, Tuple, Dict, Optional
from math import ceil, log2

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class HEx_OVB_LR_ER_HybLite(BaseVQEAnsatz):
    """HEx-OVB-LR-ER+HybLite ansatz (S^2-Exact by default; optional cross-spin ER).

    - Builder-locked twin entanglers: one shared parameter per spatial edge across both spin channels.
    - OV edges capped by M = min(ceil(0.05*n_occ*n_vir), c_cap*N_s).
    - Low-rank (LR) layers parameterize per-edge angles via rank-2 symmetric bilinear forms.
    - HybLite adds a small extra capped set of OV edges with light parameterization.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian
        c_cap: cap multiplier for OV edges (default 1.0)
        cluster_count_pre: clusters for pre-adjacent entanglers (default 2)
        cluster_count_lr: clusters for LR per-layer biases (default 5)
        lr_layers: number of LR layers (default 2)
        apply_pre: include adjacent-orbital Heisenberg layer (default True)
        apply_lr: include LR OV layers (default True)
        apply_hyblite: include HybLite extra edges (default True)
        hyb_clusters: clusters for HybLite biases (default 2)
        hyb_frac: HybLite fraction of OV candidates (default 0.02)
        j2_block: include per-orbital Jastrow-2 block (default True)
        use_cross_spin_er: include cross-spin XY exchange on a subset of OV edges (default False)
        er_frac: fraction of OV edges for cross-spin ER when enabled (default 0.2)
        er_clusters: clusters for cross-spin ER angles (default 2)
        spin_ordering: 'interleaved' or 'block' (default 'interleaved')
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        c_cap: float = 1.0,
        cluster_count_pre: int = 2,
        cluster_count_lr: int = 5,
        lr_layers: int = 2,
        apply_pre: bool = True,
        apply_lr: bool = True,
        apply_hyblite: bool = True,
        hyb_clusters: int = 2,
        hyb_frac: float = 0.02,
        j2_block: bool = True,
        use_cross_spin_er: bool = False,
        er_frac: float = 0.2,
        er_clusters: int = 2,
        spin_ordering: str = "interleaved",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Counts
        self.N_s: int = int(self.n_qubits)
        self.N_orb: int = max(0, self.N_s // 2)

        # Electron count (prefer active if available)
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

        # Closed-shell reference
        self.n_occ_spatial: int = max(0, min(self.N_orb, self.n_elec // 2))
        self.n_vir_spatial: int = max(0, self.N_orb - self.n_occ_spatial)

        # Config
        self.c_cap: float = float(c_cap)
        self.cluster_count_pre: int = max(1, int(cluster_count_pre))
        self.cluster_count_lr: int = max(1, int(cluster_count_lr))
        self.lr_layers: int = max(0, int(lr_layers))
        self.apply_pre: bool = bool(apply_pre)
        self.apply_lr: bool = bool(apply_lr)
        self.apply_hyblite: bool = bool(apply_hyblite)
        self.hyb_clusters: int = max(1, int(hyb_clusters))
        self.hyb_frac: float = max(0.0, float(hyb_frac))
        self.j2_block: bool = bool(j2_block)
        self.use_cross_spin_er: bool = bool(use_cross_spin_er)
        self.er_frac: float = max(0.0, float(er_frac))
        self.er_clusters: int = max(1, int(er_clusters))
        self.spin_ordering: str = spin_ordering if spin_ordering in ("interleaved", "block") else "interleaved"

        # Pre edges (adjacent spatial orbitals)
        self.pre_edges: List[Tuple[int, int]] = []
        if self.apply_pre and self.N_orb >= 2:
            self.pre_edges = [(i, i + 1) for i in range(self.N_orb - 1)]

        # All OV candidates
        all_ov: List[Tuple[int, int]] = []
        if self.n_occ_spatial > 0 and self.n_vir_spatial > 0:
            for o in range(self.n_occ_spatial):
                for v in range(self.n_occ_spatial, self.N_orb):
                    all_ov.append((o, v))

        # Mandatory cap for main OV set
        cap_linear = int(ceil(self.c_cap * self.N_s))
        cap_chem = int(ceil(0.05 * self.n_occ_spatial * self.n_vir_spatial)) if (self.n_occ_spatial > 0 and self.n_vir_spatial > 0) else 0
        M = max(0, min(cap_chem, cap_linear))
        self.ov_edges: List[Tuple[int, int]] = all_ov[:M] if M > 0 else []

        # HybLite subset (extra small set distinct from ov_edges)
        self.hyb_edges: List[Tuple[int, int]] = []
        if self.apply_hyblite and len(all_ov) > 0:
            M_lite_target = int(ceil(self.hyb_frac * max(1, self.n_occ_spatial * self.n_vir_spatial)))
            M_lite_max = max(1, self.N_orb // 2)
            M_lite = max(0, min(M_lite_target, M_lite_max))
            used = set(self.ov_edges)
            for pair in reversed(all_ov):
                if pair not in used:
                    self.hyb_edges.append(pair)
                    used.add(pair)
                if len(self.hyb_edges) >= M_lite:
                    break

        # Cross-spin ER edges (subset of OV)
        self.er_edges: List[Tuple[int, int]] = []
        if self.use_cross_spin_er and len(self.ov_edges) > 0:
            k_er = max(0, int(ceil(self.er_frac * len(self.ov_edges))))
            self.er_edges = self.ov_edges[:k_er]

        # Cluster assignments for edges
        self.pre_cluster: List[int] = [i % max(1, min(self.cluster_count_pre, len(self.pre_edges) if len(self.pre_edges) > 0 else 1)) for i in range(len(self.pre_edges))]
        self.ov_cluster: List[int] = [i % max(1, min(self.cluster_count_lr, len(self.ov_edges) if len(self.ov_edges) > 0 else 1)) for i in range(len(self.ov_edges))]
        self.hyb_cluster: List[int] = [i % max(1, min(self.hyb_clusters, len(self.hyb_edges) if len(self.hyb_edges) > 0 else 1)) for i in range(len(self.hyb_edges))]
        self.er_cluster: List[int] = [i % max(1, min(self.er_clusters, len(self.er_edges) if len(self.er_edges) > 0 else 1)) for i in range(len(self.er_edges))]

        # Parameter slices
        self._slices: Dict[str, Tuple[int, int]] = {}
        pidx = 0

        # Start phases per spatial orbital
        self._slices["start_phase"] = (pidx, pidx + self.N_orb)
        pidx += self.N_orb

        # Pre-adjacent Heisenberg biases
        if len(self.pre_edges) > 0:
            n_pre = min(self.cluster_count_pre, len(self.pre_edges))
            self._slices["pre_bias"] = (pidx, pidx + n_pre)
            pidx += n_pre

        # Low-rank layers
        self.lr_blocks: List[Dict[str, Tuple[int, int]]] = []
        if self.apply_lr and self.lr_layers > 0 and len(self.ov_edges) > 0:
            for ell in range(self.lr_layers):
                block: Dict[str, Tuple[int, int]] = {}
                n_bias = min(self.cluster_count_lr, len(self.ov_edges))
                block["bias"] = (pidx, pidx + n_bias)
                pidx += n_bias
                # u, v, x, y vectors over spatial orbitals
                for name in ("u", "v", "x", "y"):
                    block[name] = (pidx, pidx + self.N_orb)
                    pidx += self.N_orb
                self.lr_blocks.append(block)

        # HybLite biases
        if len(self.hyb_edges) > 0:
            n_hyb = min(self.hyb_clusters, len(self.hyb_edges))
            self._slices["hyb_bias"] = (pidx, pidx + n_hyb)
            pidx += n_hyb

        # J2 block per spatial orbital
        if self.j2_block and self.N_orb > 0:
            self._slices["j2_phi"] = (pidx, pidx + self.N_orb)
            pidx += self.N_orb
            self._slices["j2_psi"] = (pidx, pidx + self.N_orb)
            pidx += self.N_orb

        # Cross-spin ER biases
        if self.use_cross_spin_er and len(self.er_edges) > 0:
            n_er = min(self.er_clusters, len(self.er_edges))
            self._slices["er_bias"] = (pidx, pidx + n_er)
            pidx += n_er

        # End phases per spatial orbital
        self._slices["end_phase"] = (pidx, pidx + self.N_orb)
        pidx += self.N_orb

        self.n_params = max(1, pidx)

    # ---------------- helpers ----------------
    def _spin_wires(self, p: int) -> Tuple[int, int]:
        if self.spin_ordering == "interleaved":
            return 2 * p, 2 * p + 1
        # block: all alpha then all beta
        return p, p + self.N_orb

    def _apply_twin_heis(self, theta: float, p: int, q: int) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        qml.IsingXX(phi=theta, wires=[pa, qa])
        qml.IsingYY(phi=theta, wires=[pa, qa])
        qml.IsingZZ(phi=theta, wires=[pa, qa])
        qml.IsingXX(phi=theta, wires=[pb, qb])
        qml.IsingYY(phi=theta, wires=[pb, qb])
        qml.IsingZZ(phi=theta, wires=[pb, qb])

    def _apply_cross_spin_xy(self, eta: float, p: int, q: int) -> None:
        pa, pb = self._spin_wires(p)
        qa, qb = self._spin_wires(q)
        qml.IsingXX(phi=eta, wires=[pa, qb])
        qml.IsingYY(phi=eta, wires=[pa, qb])
        qml.IsingXX(phi=eta, wires=[pb, qa])
        qml.IsingYY(phi=eta, wires=[pb, qa])

    def _get_param(self, sl: Tuple[int, int], idx: int, modulo: Optional[int] = None, params: Optional[qml.numpy.ndarray] = None) -> float:
        base, end = sl
        if params is None:
            raise ValueError("params required")
        if modulo is not None and modulo > 0:
            idx = idx % modulo
        return params[base + idx]

    # ---------------- circuit ----------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # Hartree-Fock reference (closed-shell): fill lowest spin-orbitals
        for i in range(self.n_elec):
            qml.PauliX(wires=i)

        # Start phases
        s0, s1 = self._slices["start_phase"]
        for p in range(self.N_orb):
            ang = params[s0 + p]
            pa, pb = self._spin_wires(p)
            qml.RZ(phi=ang, wires=pa)
            qml.RZ(phi=ang, wires=pb)

        # Pre adjacent Heisenberg
        if len(self.pre_edges) > 0 and "pre_bias" in self._slices:
            pb0, pb1 = self._slices["pre_bias"]
            n_pre = pb1 - pb0
            for ei, (p, q) in enumerate(self.pre_edges):
                theta = self._get_param((pb0, pb1), self.pre_cluster[ei], n_pre, params)
                self._apply_twin_heis(theta=theta, p=p, q=q)

        # Low-rank layers over OV edges
        if self.apply_lr and self.lr_layers > 0 and len(self.ov_edges) > 0 and len(self.lr_blocks) == self.lr_layers:
            for ell in range(self.lr_layers):
                blk = self.lr_blocks[ell]
                b0, b1 = blk["bias"]
                n_bias = b1 - b0
                u0, u1 = blk["u"]
                v0, v1 = blk["v"]
                x0, x1 = blk["x"]
                y0, y1 = blk["y"]
                # angles per edge: bias[cluster] + u[p]v[q] + u[q]v[p] + x[p]y[q] + x[q]y[p]
                for ei, (p, q) in enumerate(self.ov_edges):
                    c = self.ov_cluster[ei]
                    bias = params[b0 + (c % n_bias)]
                    up = params[u0 + p]
                    uq = params[u0 + q]
                    vp = params[v0 + p]
                    vq = params[v0 + q]
                    xp = params[x0 + p]
                    xq = params[x0 + q]
                    yp = params[y0 + p]
                    yq = params[y0 + q]
                    theta = bias + (up * vq + uq * vp) + (xp * yq + xq * yp)
                    self._apply_twin_heis(theta=theta, p=p, q=q)

        # HybLite extra edges (light cluster-tied)
        if len(self.hyb_edges) > 0 and "hyb_bias" in self._slices:
            hb0, hb1 = self._slices["hyb_bias"]
            n_hyb = hb1 - hb0
            for ei, (p, q) in enumerate(self.hyb_edges):
                theta = params[hb0 + (self.hyb_cluster[ei] % n_hyb)]
                self._apply_twin_heis(theta=theta, p=p, q=q)

        # J2 block: spin-summed ZZ and Z phases per orbital
        if self.j2_block and "j2_phi" in self._slices and "j2_psi" in self._slices:
            pphi0, pphi1 = self._slices["j2_phi"]
            ppsi0, ppsi1 = self._slices["j2_psi"]
            for p in range(self.N_orb):
                pa, pb = self._spin_wires(p)
                phi_k = params[pphi0 + p]
                psi_k = params[ppsi0 + p]
                qml.IsingZZ(phi=phi_k, wires=[pa, pb])
                qml.RZ(phi=2.0 * psi_k, wires=pa)
                qml.RZ(phi=2.0 * psi_k, wires=pb)

        # Optional cross-spin ER XY terms (disabled by default)
        if self.use_cross_spin_er and len(self.er_edges) > 0 and "er_bias" in self._slices:
            eb0, eb1 = self._slices["er_bias"]
            n_er = eb1 - eb0
            for ei, (p, q) in enumerate(self.er_edges):
                eta = params[eb0 + (self.er_cluster[ei] % n_er)]
                self._apply_cross_spin_xy(eta=eta, p=p, q=q)

        # End phases
        e0, e1 = self._slices["end_phase"]
        for p in range(self.N_orb):
            ang = params[e0 + p]
            pa, pb = self._spin_wires(p)
            qml.RZ(phi=ang, wires=pa)
            qml.RZ(phi=ang, wires=pb)
