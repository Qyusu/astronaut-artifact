from typing import cast, List, Tuple
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class HK_PSJ0_3C_DAEX1_iSEP_PF_to_PRC_PSJlayer(BaseVQEAnsatz):
    """HK‑PSJ0‑3C‑DAEX1‑iSEP‑PF→PRC‑PSJlayer (refined v3).

    Structure (O(N) per layer, device-independent):
      [HF reference] → [HF-kick] → [per-occupied star-J preamble]
      Repeat L layers:
        - Backbone singles (spin-tied; optional tying across occupied)
        - DAEX on cycle-1 layers only (every 3 layers)
        - Pair doubles (spin-tied)
        - Independent square plaquettes (disjoint (i,j)-(a,b) squares)
        - Pair-forest XY bridges
        - Pair-ring coupler over virtuals
        - PSJlayer: per-occupied star-J (trainable, spin-adapted)
        - Content phase (single RZ)
        - Tiny symmetry-breaking RZ

    Notes:
      - Uses only allowed MolecularHamiltonian accessors.
      - Orbitals assumed interleaved spin ordering: [0:α0, 1:β0, 2:α1, 3:β1, ...].
      - Default hyperparameters chosen for robust accuracy at shallow depth.

    Args:
        device: QXMT device wrapper.
        hamiltonian: MolecularHamiltonian wrapper.
        depth: number of layers (3-cycle backbone). Default 3.
        rho_pair: fraction for selecting occupied pair subset. Default 0.75.
        twirl_threshold_pairs: enable tying of singles when active pairs ≤ this. Default 8.
        tie_singles: force-enable/disable tying across occupied for singles; None → heuristic. Default None.
        daex_every: period for DAEX insertion (every k-th layer). Default 3.
        small_break_eps: tiny symmetry-breaking RZ per layer. Default 0.0075.
        topk_small_problem_orbital_cut: spatial orbital cutoff for Top-2 heuristic. Default 40.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        depth: int = 3,
        rho_pair: float = 0.75,
        twirl_threshold_pairs: int = 8,
        tie_singles: bool | None = None,
        daex_every: int = 3,
        small_break_eps: float = 0.0075,
        topk_small_problem_orbital_cut: int = 40,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes from Hamiltonian (allowed accessors only)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial: int = max(0, self.n_spin_orbs // 2)

        # Electron counts (closed-shell default)
        try:
            ne = int(self.hamiltonian.get_active_electrons())
        except Exception:
            try:
                ne = int(self.hamiltonian.get_electrons())
            except Exception:
                ne = 0
        ne = max(0, min(ne, self.n_spin_orbs))
        self.n_elec: int = ne
        self.n_occ: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_virt: int = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters
        self.depth: int = max(0, int(depth))
        self.rho_pair: float = float(rho_pair)
        self.twirl_threshold_pairs: int = int(twirl_threshold_pairs)
        self.daex_every: int = max(1, int(daex_every))
        self.small_break_eps: float = float(small_break_eps)
        self.topk_small_problem_orbital_cut: int = int(topk_small_problem_orbital_cut)

        # Preamble constants (non-trainable small magnitudes)
        self.delta_kick: float = 0.02  # HOMO–LUMO kick
        self.zeta0_starJ: float = 0.02  # star-J preamble strength

        # Select occupied subset (O(N)) and small virtual neighborhood
        n_active_pairs = min(self.n_occ, self.n_virt)
        K = 0
        if n_active_pairs > 0:
            K = min(self.n_occ, max(1, math.ceil(self.rho_pair * n_active_pairs)))
        self.occ_sel: List[int] = list(range(max(0, K)))

        if self.n_spatial < self.topk_small_problem_orbital_cut:
            topk = min(2, self.n_virt)
        else:
            topk = max(1, int(math.floor(0.02 * self.n_virt)))
        self.virt_sel: List[int] = list(range(self.n_occ, self.n_occ + max(0, min(topk, self.n_virt))))

        # Tying heuristic for singles (practical equivariance)
        if tie_singles is None:
            self.tie_singles: bool = bool(n_active_pairs <= self.twirl_threshold_pairs)
        else:
            self.tie_singles = bool(tie_singles)

        # DAEX insertion flags (3-cycle: layers 0,3,6,...)
        self.has_daex_layer: List[bool] = [((l % self.daex_every) == 0) for l in range(self.depth)]

        # Plaquettes: disjoint squares from (i,j)-(a,b)
        self.n_plaquettes: int = 0
        if len(self.occ_sel) >= 2 and len(self.virt_sel) >= 2:
            self.n_plaquettes = min(len(self.occ_sel) // 2, len(self.virt_sel) // 2)

        # Pair-forest edges: (i,j;a,b)
        self.forest_edges: List[Tuple[int, int, int, int]] = []
        if len(self.occ_sel) >= 2 and len(self.virt_sel) >= 1:
            V = max(1, len(self.virt_sel))
            for k in range(len(self.occ_sel) - 1):
                i = self.occ_sel[k]
                j = self.occ_sel[k + 1]
                a = self.virt_sel[k % V]
                b = self.virt_sel[(k + 1) % V]
                self.forest_edges.append((i, j, a, b))

        # Ring coupler availability
        self.has_ring: bool = bool(len(self.virt_sel) >= 2)

        # Per-layer parameter counts
        V = len(self.virt_sel)
        Ksel = len(self.occ_sel)
        singles_per_layer = 0
        if Ksel > 0 and V > 0:
            singles_per_layer = V if self.tie_singles else Ksel * V
        doubles_per_layer = Ksel * V
        plaquettes_per_layer = self.n_plaquettes
        forest_per_layer = len(self.forest_edges)
        ring_per_layer = 1 if self.has_ring else 0
        psjlayer_per_layer = Ksel  # per-occupied parameter
        content_phase_per_layer = 1 if self.n_qubits > 0 else 0

        # Total parameters
        self.n_params = (
            self.depth * singles_per_layer
            + sum(1 for f in self.has_daex_layer if f)
            + self.depth * doubles_per_layer
            + self.depth * plaquettes_per_layer
            + self.depth * forest_per_layer
            + self.depth * ring_per_layer
            + self.depth * psjlayer_per_layer
            + self.depth * content_phase_per_layer
        )

        # Cache counts
        self._counts = {
            "singles_per_layer": singles_per_layer,
            "doubles_per_layer": doubles_per_layer,
            "plaquettes_per_layer": plaquettes_per_layer,
            "forest_per_layer": forest_per_layer,
            "ring_per_layer": ring_per_layer,
            "psjlayer_per_layer": psjlayer_per_layer,
            "content_phase_per_layer": content_phase_per_layer,
        }

    # ------- wiring helpers -------
    def _wa(self, s: int) -> int:
        return 2 * s

    def _wb(self, s: int) -> int:
        return 2 * s + 1

    def _orbital_rotation(self, phi: float, p: int, q: int) -> None:
        qml.OrbitalRotation(phi=phi, wires=[self._wa(p), self._wb(p), self._wa(q), self._wb(q)])

    def _single_excitation_pair(self, theta: float, i: int, a: int) -> None:
        qml.SingleExcitation(phi=theta, wires=[self._wa(i), self._wa(a)])
        qml.SingleExcitation(phi=theta, wires=[self._wb(i), self._wb(a)])

    def _double_excitation_pair(self, kappa: float, i: int, a: int) -> None:
        qml.DoubleExcitation(phi=kappa, wires=[self._wa(i), self._wb(i), self._wa(a), self._wb(a)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK‑PSJ0‑3C‑DAEX1‑iSEP‑PF→PRC‑PSJlayer ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        occ_sel = self.occ_sel
        virt_sel = self.virt_sel
        K = len(occ_sel)
        V = len(virt_sel)

        # 1) HF closed-shell reference
        for s in range(self.n_occ):
            wa = self._wa(s)
            wb = self._wb(s)
            if wa < self.n_qubits:
                qml.PauliX(wires=wa)
            if wb < self.n_qubits:
                qml.PauliX(wires=wb)

        # 2) HF kick on HOMO-LUMO
        if self.n_occ > 0 and self.n_virt > 0:
            homo = self.n_occ - 1
            lumo = self.n_occ
            if 0 <= homo < self.n_spatial and 0 <= lumo < self.n_spatial:
                self._orbital_rotation(phi=self.delta_kick, p=homo, q=lumo)

        # 3) Star-J preamble (small non-trainable)
        if K > 0 and V > 0:
            for i in occ_sel:
                for a in virt_sel:
                    self._orbital_rotation(phi=self.zeta0_starJ, p=i, q=a)

        idx = 0
        for layer in range(self.depth):
            # Backbone singles
            s_count = self._counts["singles_per_layer"]
            if s_count > 0:
                if self.tie_singles:
                    # one parameter per virtual target, tied across occupied
                    for v_i, a in enumerate(virt_sel):
                        theta = params[idx + v_i]
                        for i in occ_sel:
                            self._single_excitation_pair(theta=theta, i=i, a=a)
                else:
                    cur = idx
                    for i in occ_sel:
                        for a in virt_sel:
                            theta = params[cur]
                            cur += 1
                            self._single_excitation_pair(theta=theta, i=i, a=a)
                idx += s_count

            # DAEX (only on cycle-1 layers)
            if self.has_daex_layer[layer] and K > 0 and V > 0:
                xi = params[idx]
                idx += 1
                # Apply DAEX dressing around strongest M(1) style edges: use a0 for simplicity
                a0 = virt_sel[0]
                for k_i, i in enumerate(occ_sel):
                    s_i = occ_sel[(k_i + 1) % K] if K > 1 else i
                    wa_si, wa_i = self._wa(s_i), self._wa(i)
                    wb_si, wb_i = self._wb(s_i), self._wb(i)
                    wa_a0, wb_a0 = self._wa(a0), self._wb(a0)
                    # Guard against duplicate wires when K == 1
                    if wa_si != wa_i:
                        qml.IsingZZ(phi=xi, wires=[wa_si, wa_i])
                    if wb_si != wb_i:
                        qml.IsingZZ(phi=xi, wires=[wb_si, wb_i])
                    if wa_si != wa_a0:
                        qml.IsingZZ(phi=-xi, wires=[wa_si, wa_a0])
                    if wb_si != wb_a0:
                        qml.IsingZZ(phi=-xi, wires=[wb_si, wb_a0])

            # Pair doubles
            d_count = self._counts["doubles_per_layer"]
            if d_count > 0:
                for i in occ_sel:
                    for a in virt_sel:
                        kappa = params[idx]
                        idx += 1
                        self._double_excitation_pair(kappa=kappa, i=i, a=a)

            # Independent square plaquettes
            p_count = self._counts["plaquettes_per_layer"]
            if p_count > 0:
                for t in range(p_count):
                    eta = params[idx]
                    idx += 1
                    i = occ_sel[2 * t]
                    j = occ_sel[2 * t + 1]
                    a = virt_sel[t % V]
                    b = virt_sel[(t + 1) % V]
                    self._orbital_rotation(phi=eta, p=i, q=a)
                    self._orbital_rotation(phi=-eta, p=j, q=b)
                    self._orbital_rotation(phi=eta, p=i, q=b)
                    self._orbital_rotation(phi=-eta, p=j, q=a)

            # Pair-forest bridges
            f_count = self._counts["forest_per_layer"]
            if f_count > 0:
                for e in range(f_count):
                    omega = params[idx]
                    idx += 1
                    i, j, a, b = self.forest_edges[e]
                    self._single_excitation_pair(theta=omega, i=i, a=b)
                    self._single_excitation_pair(theta=-omega, i=j, a=a)

            # Pair-ring coupler (shared per layer)
            if self._counts["ring_per_layer"] > 0 and V >= 2:
                psi = params[idx]
                idx += 1
                for t in range(V):
                    p = virt_sel[t]
                    q = virt_sel[(t + 1) % V]
                    self._orbital_rotation(phi=psi, p=p, q=q)

            # PSJlayer: per-occupied trainable star-J (to first virtual a0)
            psj_count = self._counts["psjlayer_per_layer"]
            if psj_count > 0 and V > 0:
                a0 = virt_sel[0]
                for r in range(psj_count):
                    zeta_i = params[idx]
                    idx += 1
                    i = occ_sel[r]
                    self._orbital_rotation(phi=zeta_i, p=i, q=a0)

            # Content phase (single RZ)
            if self._counts["content_phase_per_layer"] > 0:
                if self.n_virt > 0:
                    rep_w = self._wa(self.n_occ)
                elif self.n_occ > 0:
                    rep_w = self._wa(self.n_occ - 1)
                else:
                    rep_w = 0
                phi_c = params[idx]
                idx += 1
                if rep_w < self.n_qubits:
                    qml.RZ(phi=phi_c, wires=rep_w)

            # Tiny symmetry-breaking RZ
            if self.n_occ > 0:
                rep_occ_a = self._wa(self.n_occ - 1)
                if rep_occ_a < self.n_qubits:
                    qml.RZ(phi=self.small_break_eps, wires=rep_occ_a)

        return
