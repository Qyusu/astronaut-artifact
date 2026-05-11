from typing import cast, Optional, Dict, Any, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class APML_pD(BaseVQEAnsatz):
    """Alternating Pair‑Matching Ladder with Minimal Jastrow and Split Mixer (APML‑pD).

    Mapping-agnostic, spin-tied construction using particle-conserving primitives.

    Blocks per layer (single-Γ default):
      - HF kick (pre-layer): small SingleExcitation on a disjoint occ→vir matching.
      - Backbone alternating matching (XY/SingleExcitation, spin-tied).
      - Per-orbital RZ content phases (spin-tied).
      - Minimal star Jastrow around a center orbital (single ζ per layer, applied to all other orbitals, spin-tied).
      - Split sparse mixers A and B (XY), around the pair-doubles block.
      - Pair-doubles (pUCCD-lite): XY(iα,aα;κ)·XY(iβ,aβ;κ)·ZZ(iα,iβ;κ/2)·ZZ(aα,aβ;−κ/2).
      - Two passes of partial fSWAP (even, odd) interleaved with small XY to realize long-range mixing.

    Hyperparameters (defaults are automatic and size-aware):
      - L: number of layers, default L = max(1, ceil(N_occ/3)).
      - mode: 'tied' (default) ties parameters within each block per layer; 'full' uses independent parameters.
      - rho_m: mixer density fraction (0..1), default 0.20.
      - rho_pair: fraction of disjoint pairs for pair-doubles, default 0.6.
      - use_pfswap: enable partial fSWAP passes (default True).

    Assumptions:
      - Spin-interleaved wires per spatial orbital r: (alpha=2r, beta=2r+1).
      - If symmetry/Fock data are unavailable via the provided API, deterministic, chemistry-inspired schedules are used.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = None,
        mode: str = "tied",
        rho_m: float = 0.20,
        rho_pair: float = 0.60,
        use_pfswap: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(1, self.n_qubits // 2)
        ne_act = self.hamiltonian.get_active_electrons()
        ne_tot = self.hamiltonian.get_electrons()
        n_e = ne_act if isinstance(ne_act, int) and ne_act > 0 else ne_tot
        self.n_electrons: int = int(max(0, n_e))
        self.occ_spatial: int = max(0, min(self.n_spatial, self.n_electrons // 2))
        self.virt_spatial: int = max(0, self.n_spatial - self.occ_spatial)

        # Defaults
        if L is None:
            L = max(1, math.ceil(max(1, self.occ_spatial) / 3))
        self.L: int = int(L)
        self.mode: str = "tied" if mode not in ("tied", "full") else mode
        self.rho_m: float = float(min(1.0, max(0.0, rho_m)))
        self.rho_pair: float = float(min(1.0, max(0.0, rho_pair)))
        self.use_pfswap: bool = bool(use_pfswap)

        # Precompute schedule
        self.schedule: Dict[str, Any] = self._build_schedule()

        # Count parameters
        n_params = 0
        # Kick: one shared δ if there is at least one kick pair
        if len(self.schedule["kick_pairs"]) > 0:
            n_params += 1
        for linfo in self.schedule["layers"]:
            # Backbone
            if self.mode == "tied":
                n_params += 1 if len(linfo["backbone_pairs"]) > 0 else 0
            else:
                n_params += len(linfo["backbone_pairs"])
            # Content phases
            if self.mode == "tied":
                n_params += 1 if self.n_spatial > 0 else 0
            else:
                n_params += self.n_spatial
            # Minimal Jastrow (single ζ per layer if there is at least one edge)
            n_params += 1 if len(linfo["jastrow_edges"]) > 0 else 0
            # Mixer A
            if self.mode == "tied":
                n_params += 1 if len(linfo["mixer_A"]) > 0 else 0
            else:
                n_params += len(linfo["mixer_A"])
            # Pair-doubles
            if self.mode == "tied":
                n_params += 1 if len(linfo["pair_doubles"]) > 0 else 0
            else:
                n_params += len(linfo["pair_doubles"])
            # Mixer B
            if self.mode == "tied":
                n_params += 1 if len(linfo["mixer_B"]) > 0 else 0
            else:
                n_params += len(linfo["mixer_B"])
            # pFSWAP passes
            if self.use_pfswap:
                if self.mode == "tied":
                    n_params += 1 if len(linfo["pfswap_even"]) > 0 else 0
                    n_params += 1 if len(linfo["pfswap_odd"]) > 0 else 0
                else:
                    n_params += len(linfo["pfswap_even"]) + len(linfo["pfswap_odd"])
        self.n_params: int = int(n_params)

    # ---------------------------- helpers ----------------------------
    def _a(self, r: int) -> int:
        return 2 * r

    def _b(self, r: int) -> int:
        return 2 * r + 1

    def _pairs_round_robin(self, offset: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        K = min(self.occ_spatial, self.virt_spatial)
        if K <= 0:
            return pairs
        for i in range(K):
            a = self.occ_spatial + ((i + offset) % max(1, self.virt_spatial))
            pairs.append((i, a))
        return pairs

    def _pfswap_edges(self) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        even_edges: List[Tuple[int, int]] = []
        odd_edges: List[Tuple[int, int]] = []
        for i in range(0, self.n_spatial - 1, 2):
            even_edges.append((i, i + 1))
        for i in range(1, self.n_spatial - 1, 2):
            odd_edges.append((i, i + 1))
        return even_edges, odd_edges

    def _choose_jastrow_center(self) -> int:
        # Fallback center: last occupied if exists, else middle orbital
        if self.occ_spatial > 0:
            return max(0, self.occ_spatial - 1)
        return self.n_spatial // 2

    def _build_schedule(self) -> Dict[str, Any]:
        sched: Dict[str, Any] = {}
        # Kick matching (offset 0)
        sched["kick_pairs"] = self._pairs_round_robin(offset=0)
        even_edges, odd_edges = self._pfswap_edges()
        layers: List[Dict[str, Any]] = []
        c = self._choose_jastrow_center()

        for ell in range(self.L):
            info: Dict[str, Any] = {}
            # Backbone alternating matchings
            bb_offset = 0 if (ell % 2 == 0) else 1
            info["backbone_pairs"] = self._pairs_round_robin(offset=bb_offset)

            # Content phases apply to all spatial orbitals implicitly
            info["rz_orbitals"] = list(range(self.n_spatial))

            # Minimal Jastrow star centered at c
            info["jastrow_center"] = c
            info["jastrow_edges"] = [(c, q) for q in range(self.n_spatial) if q != c]

            # Split mixers A and B (two different offsets)
            k_mx = int(math.ceil(self.rho_m * min(self.occ_spatial, self.virt_spatial))) if self.virt_spatial > 0 else 0
            mxA_all = self._pairs_round_robin(offset=2)
            mxB_all = self._pairs_round_robin(offset=3)
            info["mixer_A"] = mxA_all[:k_mx]
            info["mixer_B"] = mxB_all[:k_mx]

            # Pair-doubles disjoint set (offset 4)
            pd_all = self._pairs_round_robin(offset=4)
            k_pd = int(math.ceil(self.rho_pair * len(pd_all))) if pd_all else 0
            info["pair_doubles"] = pd_all[:k_pd]

            # pFSWAP passes
            info["pfswap_even"] = even_edges
            info["pfswap_odd"] = odd_edges

            layers.append(info)
        sched["layers"] = layers
        return sched

    # ----------------------------- circuit -----------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply the APML-pD ansatz.

        Args:
            params (qml.numpy.ndarray): Flattened parameter vector of length self.n_params.
        """
        # Prepare HF reference (closed-shell default)
        for r in range(self.occ_spatial):
            qa, qb = self._a(r), self._b(r)
            if qa < self.n_qubits:
                qml.PauliX(wires=qa)
            if qb < self.n_qubits:
                qml.PauliX(wires=qb)

        pidx = 0
        # HF kick (shared δ if kick pairs exist)
        if len(self.schedule["kick_pairs"]) > 0:
            delta = params[pidx]
            pidx += 1
            for (i, a) in self.schedule["kick_pairs"]:
                qml.SingleExcitation(phi=delta, wires=[self._a(i), self._a(a)])
                qml.SingleExcitation(phi=delta, wires=[self._b(i), self._b(a)])

        # Layers
        for ell in range(self.L):
            info = self.schedule["layers"][ell]

            # Backbone
            if self.mode == "tied":
                if len(info["backbone_pairs"]) > 0:
                    theta = params[pidx]
                    pidx += 1
                    for (i, a) in info["backbone_pairs"]:
                        qml.SingleExcitation(phi=theta, wires=[self._a(i), self._a(a)])
                        qml.SingleExcitation(phi=theta, wires=[self._b(i), self._b(a)])
            else:
                for (i, a) in info["backbone_pairs"]:
                    theta = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=theta, wires=[self._a(i), self._a(a)])
                    qml.SingleExcitation(phi=theta, wires=[self._b(i), self._b(a)])

            # Content phases (spin-tied RZ)
            if self.mode == "tied":
                if self.n_spatial > 0:
                    phi_r = params[pidx]
                    pidx += 1
                    for r in info["rz_orbitals"]:
                        qml.RZ(phi=phi_r, wires=self._a(r))
                        qml.RZ(phi=phi_r, wires=self._b(r))
            else:
                for r in info["rz_orbitals"]:
                    phi_r = params[pidx]
                    pidx += 1
                    qml.RZ(phi=phi_r, wires=self._a(r))
                    qml.RZ(phi=phi_r, wires=self._b(r))

            # Minimal star Jastrow (single ζ per layer)
            if len(info["jastrow_edges"]) > 0:
                zeta = params[pidx]
                pidx += 1
                for (c, q) in info["jastrow_edges"]:
                    # alpha spin
                    qml.IsingZZ(phi=0.5 * zeta, wires=[self._a(c), self._a(q)])  # exp(-i zeta/4 ZcZq)
                    qml.RZ(phi=-0.5 * zeta, wires=self._a(c))  # exp(+i zeta/4 Zc)
                    qml.RZ(phi=-0.5 * zeta, wires=self._a(q))  # exp(+i zeta/4 Zq)
                    # beta spin
                    qml.IsingZZ(phi=0.5 * zeta, wires=[self._b(c), self._b(q)])
                    qml.RZ(phi=-0.5 * zeta, wires=self._b(c))
                    qml.RZ(phi=-0.5 * zeta, wires=self._b(q))

            # Split mixer A
            if self.mode == "tied":
                if len(info["mixer_A"]) > 0:
                    phiA = params[pidx]
                    pidx += 1
                    for (i, a) in info["mixer_A"]:
                        qml.SingleExcitation(phi=phiA, wires=[self._a(i), self._a(a)])
                        qml.SingleExcitation(phi=phiA, wires=[self._b(i), self._b(a)])
            else:
                for (i, a) in info["mixer_A"]:
                    phiA = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=phiA, wires=[self._a(i), self._a(a)])
                    qml.SingleExcitation(phi=phiA, wires=[self._b(i), self._b(a)])

            # Pair-doubles (pUCCD-lite)
            if self.mode == "tied":
                if len(info["pair_doubles"]) > 0:
                    kappa = params[pidx]
                    pidx += 1
                    for (i, a) in info["pair_doubles"]:
                        qml.SingleExcitation(phi=kappa, wires=[self._a(i), self._a(a)])
                        qml.SingleExcitation(phi=kappa, wires=[self._b(i), self._b(a)])
                        qml.IsingZZ(phi=0.5 * kappa, wires=[self._a(i), self._b(i)])
                        qml.IsingZZ(phi=-0.5 * kappa, wires=[self._a(a), self._b(a)])
            else:
                for (i, a) in info["pair_doubles"]:
                    kappa = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=kappa, wires=[self._a(i), self._a(a)])
                    qml.SingleExcitation(phi=kappa, wires=[self._b(i), self._b(a)])
                    qml.IsingZZ(phi=0.5 * kappa, wires=[self._a(i), self._b(i)])
                    qml.IsingZZ(phi=-0.5 * kappa, wires=[self._a(a), self._b(a)])

            # Split mixer B
            if self.mode == "tied":
                if len(info["mixer_B"]) > 0:
                    phiB = params[pidx]
                    pidx += 1
                    for (i, a) in info["mixer_B"]:
                        qml.SingleExcitation(phi=phiB, wires=[self._a(i), self._a(a)])
                        qml.SingleExcitation(phi=phiB, wires=[self._b(i), self._b(a)])
            else:
                for (i, a) in info["mixer_B"]:
                    phiB = params[pidx]
                    pidx += 1
                    qml.SingleExcitation(phi=phiB, wires=[self._a(i), self._a(a)])
                    qml.SingleExcitation(phi=phiB, wires=[self._b(i), self._b(a)])

            # Partial fSWAP passes (even then odd)
            if self.use_pfswap:
                # Even edges
                if self.mode == "tied":
                    if len(info["pfswap_even"]) > 0:
                        eta_e = params[pidx]
                        pidx += 1
                        for (r, s) in info["pfswap_even"]:
                            qml.SingleExcitation(phi=eta_e, wires=[self._a(r), self._a(s)])
                            qml.SingleExcitation(phi=eta_e, wires=[self._b(r), self._b(s)])
                            qml.FermionicSWAP(phi=math.pi, wires=[self._a(r), self._a(s)])
                            qml.FermionicSWAP(phi=math.pi, wires=[self._b(r), self._b(s)])
                else:
                    for (r, s) in info["pfswap_even"]:
                        eta_e = params[pidx]
                        pidx += 1
                        qml.SingleExcitation(phi=eta_e, wires=[self._a(r), self._a(s)])
                        qml.SingleExcitation(phi=eta_e, wires=[self._b(r), self._b(s)])
                        qml.FermionicSWAP(phi=math.pi, wires=[self._a(r), self._a(s)])
                        qml.FermionicSWAP(phi=math.pi, wires=[self._b(r), self._b(s)])
                # Odd edges
                if self.mode == "tied":
                    if len(info["pfswap_odd"]) > 0:
                        eta_o = params[pidx]
                        pidx += 1
                        for (r, s) in info["pfswap_odd"]:
                            qml.SingleExcitation(phi=eta_o, wires=[self._a(r), self._a(s)])
                            qml.SingleExcitation(phi=eta_o, wires=[self._b(r), self._b(s)])
                            qml.FermionicSWAP(phi=math.pi, wires=[self._a(r), self._a(s)])
                            qml.FermionicSWAP(phi=math.pi, wires=[self._b(r), self._b(s)])
                else:
                    for (r, s) in info["pfswap_odd"]:
                        eta_o = params[pidx]
                        pidx += 1
                        qml.SingleExcitation(phi=eta_o, wires=[self._a(r), self._a(s)])
                        qml.SingleExcitation(phi=eta_o, wires=[self._b(r), self._b(s)])
                        qml.FermionicSWAP(phi=math.pi, wires=[self._a(r), self._a(s)])
                        qml.FermionicSWAP(phi=math.pi, wires=[self._b(r), self._b(s)])

        return None
