from typing import cast, List, Tuple, Optional, Dict, Set

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class S2SigmaPiUG1JSectorizedTiledUGSparseSSMinimalABrhoAnsatz(BaseVQEAnsatz):
    """S2-σπ-UG1-J + Sectorized TiledUG≥2 with Sparse-SS Upgrades (Minimal ABρ) — Robustified v1.2

    Hardware-agnostic, qubit-count independent ansatz with:
      - HF reference preparation
      - Geminal seed: K_ref pairs with spin-tied XY(i<->a) and on-site ZZ terms
      - Non-echoed UG1 per spin (nearest-neighbour XY)
      - Layer-1 spin-summed ZZ Jastrow (nearest and far buckets)
      - Optional micro-layer XY on longer distances (d=2..3 and d>=4)
      - Deeper sectorized tiled UG layers (tiles>=2): families g∈{σσ, ππ, σπ} and distances d∈{1,2..3,>=4}
        with per-layer scalars (s_theta, s_lambda_mag, s_lambda_dist) and minimal ABρ backpass
      - Sparse SU(2) upgrades on selected |P-Q|=2 edges (pragmatic XY + same-spin ZZ)

    Defaults are chosen for robust high accuracy across common CAS sizes.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L_tiles: int = 2,
        K_ref: Optional[int] = None,
        sector_mode: str = "alternating",  # options: "alternating", "occ-virt"
        enable_micro: bool = True,
        upgrade_k: int = 1,
        rho_tiles: Optional[List[float]] = None,  # minimal ABρ per deeper tile (len=L_tiles), default 0.3
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orb = self.hamiltonian.get_spin_orbitals()
        self.n_spin_orb: int = self.n_qubits if spin_orb is None or spin_orb <= 0 else spin_orb

        # Clamp to available device wires to avoid WireError
        self._dev_num_wires: Optional[int] = self._infer_device_num_wires()
        if self._dev_num_wires is not None and self._dev_num_wires > 0:
            if self.n_qubits > self._dev_num_wires:
                self.n_qubits = self._dev_num_wires
            if self.n_spin_orb > self._dev_num_wires:
                self.n_spin_orb = self._dev_num_wires

        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        nelec = int(self.hamiltonian.get_electrons())
        self.n_elec: int = max(0, nelec)
        self.n_docc: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_singly: int = self.n_elec % 2

        # Tiles and ABρ
        self.L_tiles: int = max(1, int(L_tiles))
        if rho_tiles is None:
            self.rho_tiles: List[float] = [0.3 for _ in range(self.L_tiles)]  # minimal backpass
        else:
            self.rho_tiles = list(rho_tiles)[: self.L_tiles]
            if len(self.rho_tiles) < self.L_tiles:
                self.rho_tiles += [0.3] * (self.L_tiles - len(self.rho_tiles))

        # Seeds: default K_ref small set of occupied->virtual pairs
        if K_ref is None:
            K_default = min(2, self.n_docc, max(0, self.n_spatial - self.n_docc))
            self.K_ref: int = max(0, K_default)
        else:
            self.K_ref = max(0, min(int(K_ref), self.n_docc, max(0, self.n_spatial - self.n_docc)))

        # Sectorization
        self.sector_mode: str = sector_mode if sector_mode in ("alternating", "occ-virt") else "alternating"
        sigma_set: Set[int]
        pi_set: Set[int]
        if self.sector_mode == "occ-virt":
            sigma_set = set(range(self.n_docc))
            pi_set = set(range(self.n_docc, self.n_spatial))
        else:  # alternating even/odd spatial indices to balance sectors
            sigma_set = {p for p in range(self.n_spatial) if p % 2 == 0}
            pi_set = {p for p in range(self.n_spatial) if p % 2 == 1}
        self._sigma = sigma_set
        self._pi = pi_set

        # Convenience: spin-adjacent wires
        def up(p: int) -> int:
            return 2 * p

        def dn(p: int) -> int:
            return 2 * p + 1

        self._up = up
        self._dn = dn

        # Seed pairs (i->a)
        occ_spatial = list(range(self.n_docc))
        virt_spatial = list(range(self.n_docc, self.n_spatial))
        self.seed_pairs: List[Tuple[int, int]] = []
        for k in range(self.K_ref):
            self.seed_pairs.append((occ_spatial[k], virt_spatial[k]))

        # Distance groups over spatial orbitals
        self.edges_by_d: Dict[str, List[Tuple[int, int]]] = {"d1": [], "d23": [], "d4p": []}
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                d = q - p
                if d == 1:
                    self.edges_by_d["d1"].append((p, q))
                elif d in (2, 3):
                    self.edges_by_d["d23"].append((p, q))
                else:
                    self.edges_by_d["d4p"].append((p, q))

        # Family grouping by sectors
        def fam_of(p: int, q: int) -> str:
            in_sigma = (p in self._sigma) and (q in self._sigma)
            in_pi = (p in self._pi) and (q in self._pi)
            if in_sigma:
                return "ss"  # σσ
            if in_pi:
                return "pp"  # ππ
            return "sp"  # σπ

        self.family_edges: Dict[str, Dict[str, List[Tuple[int, int]]]] = {
            "ss": {"d1": [], "d23": [], "d4p": []},
            "pp": {"d1": [], "d23": [], "d4p": []},
            "sp": {"d1": [], "d23": [], "d4p": []},
        }
        for dk, edges in self.edges_by_d.items():
            for (p, q) in edges:
                self.family_edges[fam_of(p, q)][dk].append((p, q))

        # UG1 nearest-neighbour edges
        self.ug1_edges: List[Tuple[int, int]] = list(self.edges_by_d["d1"])  # per spin, tied

        # Layer-1 Jastrow buckets
        self.jastrow_nn_edges: List[Tuple[int, int]] = list(self.edges_by_d["d1"])  # nearest
        self.jastrow_far_edges: List[Tuple[int, int]] = list(self.edges_by_d["d23"]) + list(
            self.edges_by_d["d4p"]
        )

        # Micro-layer edges
        self.enable_micro: bool = bool(enable_micro)
        self.micro_edges_23: List[Tuple[int, int]] = list(self.edges_by_d["d23"]) if self.enable_micro else []
        self.micro_edges_4p: List[Tuple[int, int]] = list(self.edges_by_d["d4p"]) if self.enable_micro else []

        # Sparse upgrades: choose |P-Q|=2 edges greedily with degree cap upgrade_k
        self.upgrade_k: int = max(0, int(upgrade_k))
        self.upgrade_edges: List[Tuple[int, int]] = []
        if self.upgrade_k > 0:
            deg: Dict[int, int] = {p: 0 for p in range(self.n_spatial)}
            for (p, q) in self.edges_by_d["d23"]:
                if (q - p) == 2 and deg[p] < self.upgrade_k and deg[q] < self.upgrade_k:
                    self.upgrade_edges.append((p, q))
                    deg[p] += 1
                    deg[q] += 1

        # Parameter indexing
        self.n_params: int = 0
        self.idx_seed_theta: List[int] = []
        self.idx_seed_phi: List[int] = []
        self.idx_ug1: List[int] = []
        self.idx_l1_jastrow_nn: Optional[int] = None
        self.idx_l1_jastrow_far: Optional[int] = None
        self.idx_micro_23: Optional[int] = None
        self.idx_micro_4p: Optional[int] = None
        # Sectorized base XY angles per family and distance
        self.idx_theta_fam_d: Dict[str, Dict[str, Optional[int]]] = {
            "ss": {"d1": None, "d23": None, "d4p": None},
            "pp": {"d1": None, "d23": None, "d4p": None},
            "sp": {"d1": None, "d23": None, "d4p": None},
        }
        # Family density (ZZ) parameters χ_fam
        self.idx_chi_fam: Dict[str, Optional[int]] = {"ss": None, "pp": None, "sp": None}
        # Deeper-layer Jastrow base params
        self.idx_lambda_mag: Dict[str, Optional[int]] = {"nn": None, "far": None}
        self.idx_lambda_dist: Dict[str, Optional[int]] = {"d1": None, "d23": None, "d4p": None}
        # Per-tile scalars (for tiles ℓ=1..L_tiles corresponding to deeper layers ℓ=2..L_total)
        self.idx_s_theta: List[int] = []
        self.idx_s_lambda_mag: List[int] = []
        self.idx_s_lambda_dist: List[int] = []
        # Sparse upgrades angles
        self.idx_upgrades: List[int] = []

        # Seed params
        for _ in range(self.K_ref):
            self.idx_seed_theta.append(self.n_params)
            self.n_params += 1
        for _ in range(self.K_ref):
            self.idx_seed_phi.append(self.n_params)
            self.n_params += 1

        # UG1 per nearest-neighbour edge
        for _ in self.ug1_edges:
            self.idx_ug1.append(self.n_params)
            self.n_params += 1

        # Layer-1 Jastrow
        if len(self.jastrow_nn_edges) > 0:
            self.idx_l1_jastrow_nn = self.n_params
            self.n_params += 1
        if len(self.jastrow_far_edges) > 0:
            self.idx_l1_jastrow_far = self.n_params
            self.n_params += 1

        # Micro-layer
        if len(self.micro_edges_23) > 0:
            self.idx_micro_23 = self.n_params
            self.n_params += 1
        if len(self.micro_edges_4p) > 0:
            self.idx_micro_4p = self.n_params
            self.n_params += 1

        # Sectorized base XY params per family-distance
        for fam in ("ss", "pp", "sp"):
            for dk in ("d1", "d23", "d4p"):
                if len(self.family_edges[fam][dk]) > 0:
                    self.idx_theta_fam_d[fam][dk] = self.n_params
                    self.n_params += 1
        # Family density χ_fam
        for fam in ("ss", "pp", "sp"):
            # Only add if family has any edges
            if any(len(self.family_edges[fam][dk]) > 0 for dk in ("d1", "d23", "d4p")):
                self.idx_chi_fam[fam] = self.n_params
                self.n_params += 1

        # Deeper-layer Jastrow base
        if len(self.jastrow_nn_edges) > 0:
            self.idx_lambda_mag["nn"] = self.n_params
            self.n_params += 1
        if len(self.jastrow_far_edges) > 0:
            self.idx_lambda_mag["far"] = self.n_params
            self.n_params += 1
        for dk in ("d1", "d23", "d4p"):
            if len(self.edges_by_d[dk]) > 0:
                self.idx_lambda_dist[dk] = self.n_params
                self.n_params += 1

        # Per-tile scalars
        for _ in range(self.L_tiles):
            self.idx_s_theta.append(self.n_params)
            self.n_params += 1
            self.idx_s_lambda_mag.append(self.n_params)
            self.n_params += 1
            self.idx_s_lambda_dist.append(self.n_params)
            self.n_params += 1

        # Sparse upgrades per edge
        for _ in self.upgrade_edges:
            self.idx_upgrades.append(self.n_params)
            self.n_params += 1

    def _infer_device_num_wires(self) -> Optional[int]:
        """Best-effort to get the number of available wires from the provided device wrapper.
        Returns None if it cannot be determined.
        """
        dev = getattr(self, "device", None)
        try:
            # Try common callables first
            for meth in ("get_num_wires", "num_wires", "n_wires", "get_n_wires", "get_num_qubits"):
                if hasattr(dev, meth):
                    val = getattr(dev, meth)
                    try:
                        iv = int(val() if callable(val) else val)
                        if iv > 0:
                            return iv
                    except Exception:
                        pass
            # Direct attributes
            for attr in ("num_wires", "n_wires", "num_qubits", "n_qubits"):
                if hasattr(dev, attr):
                    val = getattr(dev, attr)
                    try:
                        iv = int(val)
                        if iv > 0:
                            return iv
                    except Exception:
                        pass
            if hasattr(dev, "wires"):
                try:
                    return len(getattr(dev, "wires"))
                except Exception:
                    pass
            # Common nested device attributes
            for sub in ("pl_device", "qml_device", "dev", "device", "inner_device", "backend"):
                if hasattr(dev, sub):
                    subdev = getattr(dev, sub)
                    try:
                        if callable(subdev):
                            subdev = subdev()
                    except Exception:
                        pass
                    for meth in ("get_num_wires", "num_wires", "n_wires", "get_n_wires", "get_num_qubits"):
                        if hasattr(subdev, meth):
                            val = getattr(subdev, meth)
                            try:
                                iv = int(val() if callable(val) else val)
                                if iv > 0:
                                    return iv
                            except Exception:
                                pass
                    for attr in ("num_wires", "n_wires", "num_qubits", "n_qubits"):
                        if hasattr(subdev, attr):
                            try:
                                iv = int(getattr(subdev, attr))
                                if iv > 0:
                                    return iv
                            except Exception:
                                pass
                    if hasattr(subdev, "wires"):
                        try:
                            return len(getattr(subdev, "wires"))
                        except Exception:
                            pass
        except Exception:
            return None
        return None

    def circuit(self, params: np.ndarray) -> None:
        """Build the ansatz circuit.

        Args:
            params (np.ndarray): parameters to be optimized (shape (n_params,))
        """
        # Utility: check wire validity against device size if known
        def _wires_ok(p: int, q: Optional[int] = None) -> bool:
            if self._dev_num_wires is None:
                return True
            up_p = self._up(p)
            dn_p = self._dn(p)
            if up_p >= self._dev_num_wires or dn_p >= self._dev_num_wires:
                return False
            if q is not None:
                up_q = self._up(q)
                dn_q = self._dn(q)
                if up_q >= self._dev_num_wires or dn_q >= self._dev_num_wires:
                    return False
            return True

        # Gate helpers
        def xy_pair(P: int, Q: int, angle: float) -> None:
            # exp(-i/2 * angle * (XX+YY)) per spin via IsingXY(phi=-2*angle)
            if 0 <= P < self.n_spatial and 0 <= Q < self.n_spatial and _wires_ok(P, Q):
                qml.IsingXY(phi=-2.0 * angle, wires=[self._up(P), self._up(Q)])
                qml.IsingXY(phi=-2.0 * angle, wires=[self._dn(P), self._dn(Q)])

        def zz_same_spin(P: int, Q: int, angle: float) -> None:
            # spin-summed same-spin ZZ: apply to up-up and down-down
            if 0 <= P < self.n_spatial and 0 <= Q < self.n_spatial and _wires_ok(P, Q):
                qml.IsingZZ(phi=angle, wires=[self._up(P), self._up(Q)])
                qml.IsingZZ(phi=angle, wires=[self._dn(P), self._dn(Q)])

        def onsite_zz(P: int, angle: float) -> None:
            if 0 <= P < self.n_spatial and _wires_ok(P):
                qml.IsingZZ(phi=angle, wires=[self._up(P), self._dn(P)])

        # HF reference |Phi_HF>
        max_wires = self._dev_num_wires if self._dev_num_wires is not None else self.n_spin_orb
        occ_limit = min(2 * self.n_docc, max_wires)
        for w in range(occ_limit):
            qml.X(wires=w)
        if self.n_singly == 1:
            s_idx = 2 * self.n_docc
            if s_idx < max_wires:
                qml.X(wires=s_idx)

        # Geminal seed layer
        for k, (i, a) in enumerate(self.seed_pairs):
            th = params[self.idx_seed_theta[k]]
            ph = params[self.idx_seed_phi[k]]
            xy_pair(i, a, angle=th)
            onsite_zz(i, angle=ph)
            onsite_zz(a, angle=ph)

        # Layer-1 UG per spin (nearest-neighbour XY)
        for e_idx, (p, q) in enumerate(self.ug1_edges):
            th = params[self.idx_ug1[e_idx]]
            xy_pair(p, q, angle=th)

        # Layer-1 spin-summed ZZ Jastrow
        if self.idx_l1_jastrow_nn is not None:
            lam_nn = params[self.idx_l1_jastrow_nn]
            for (p, q) in self.jastrow_nn_edges:
                zz_same_spin(p, q, angle=lam_nn)
        if self.idx_l1_jastrow_far is not None:
            lam_far = params[self.idx_l1_jastrow_far]
            for (p, q) in self.jastrow_far_edges:
                zz_same_spin(p, q, angle=lam_far)

        # Optional micro-layer (longer distances)
        if self.idx_micro_23 is not None:
            z23 = params[self.idx_micro_23]
            for (p, q) in self.micro_edges_23:
                xy_pair(p, q, angle=z23)
        if self.idx_micro_4p is not None:
            z4p = params[self.idx_micro_4p]
            for (p, q) in self.micro_edges_4p:
                xy_pair(p, q, angle=z4p)

        # Deeper sectorized tiled layers: tiles ℓ=1..L_tiles correspond to circuit layers (ell=2..L_total)
        for t in range(self.L_tiles):
            s_theta = params[self.idx_s_theta[t]] if t < len(self.idx_s_theta) else 1.0
            s_lmag = params[self.idx_s_lambda_mag[t]] if t < len(self.idx_s_lambda_mag) else 1.0
            s_ldst = params[self.idx_s_lambda_dist[t]] if t < len(self.idx_s_lambda_dist) else 1.0
            rho = self.rho_tiles[t] if t < len(self.rho_tiles) else 0.3

            # Forward XY per family-distance
            for fam in ("ss", "pp", "sp"):
                for dk in ("d1", "d23", "d4p"):
                    idx = self.idx_theta_fam_d[fam][dk]
                    if idx is None:
                        continue
                    base_th = params[idx]
                    ang = s_theta * base_th
                    for (p, q) in self.family_edges[fam][dk]:
                        xy_pair(p, q, angle=ang)

            # Sparse SU(2) upgrades (pragmatic): XY + same-spin ZZ on selected |P-Q|=2 edges
            for u_i, (p, q) in enumerate(self.upgrade_edges):
                chi = params[self.idx_upgrades[u_i]]
                xy_pair(p, q, angle=chi)
                zz_same_spin(p, q, angle=chi)

            # Family density χ_fam (ZZ across family edges)
            for fam in ("ss", "pp", "sp"):
                idx_chi = self.idx_chi_fam[fam]
                if idx_chi is None:
                    continue
                chi_f = params[idx_chi]
                for dk in ("d1", "d23", "d4p"):
                    for (p, q) in self.family_edges[fam][dk]:
                        zz_same_spin(p, q, angle=chi_f)

            # Jastrow magnitude buckets (nn, far)
            if self.idx_lambda_mag["nn"] is not None:
                lam_nn_b = s_lmag * params[self.idx_lambda_mag["nn"]]
                for (p, q) in self.jastrow_nn_edges:
                    zz_same_spin(p, q, angle=lam_nn_b)
            if self.idx_lambda_mag["far"] is not None:
                lam_far_b = s_lmag * params[self.idx_lambda_mag["far"]]
                for (p, q) in self.jastrow_far_edges:
                    zz_same_spin(p, q, angle=lam_far_b)

            # Jastrow per distance
            for dk in ("d1", "d23", "d4p"):
                idx = self.idx_lambda_dist[dk]
                if idx is None:
                    continue
                lam_d = s_ldst * params[idx]
                for (p, q) in self.edges_by_d[dk]:
                    zz_same_spin(p, q, angle=lam_d)

            # Minimal ABρ backpass: inverse-signed XY with scaled angles
            for fam in ("ss", "pp", "sp"):
                for dk in ("d1", "d23", "d4p"):
                    idx = self.idx_theta_fam_d[fam][dk]
                    if idx is None:
                        continue
                    base_th = params[idx]
                    ang_back = -rho * s_theta * base_th
                    for (p, q) in self.family_edges[fam][dk]:
                        xy_pair(p, q, angle=ang_back)
