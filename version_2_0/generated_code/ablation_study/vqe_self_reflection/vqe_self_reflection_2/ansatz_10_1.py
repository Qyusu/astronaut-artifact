from typing import cast, List, Tuple
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import warnings

# Suppress NumPy 2.0 deprecation warnings related to __array_wrap__
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class HK_SJ0_3C_DAEX1_iSEP_PF_PRC(BaseVQEAnsatz):
    """HK + per‑irrep star‑J preamble; 3‑cycle M/P with DAEX(M1), independent Square‑Plaquettes,
    Pair‑Forest + Ring (HK‑SJ0‑3C‑DAEX1‑iSEP‑PF+PRC) — refined (symmetry‑aware, sampling‑guided, topology‑aware).

    Notes/scope constraints:
    - Implementation is symmetry-aware via optional parameter tying (twirling emulation) over backbone singles.
    - Uses only Hamiltonian accessors allowed by the framework; irreps and integrals are approximated by
      generic, device-independent wiring based on occupied/virtual partition.
    - Preambles (HF-kick and star-J) use fixed small angles consistent with the design.
    - All trainable quantities are real angles; per-layer parameter count remains O(N).

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        depth (int, optional): number of layers (3-cycle backbone). Defaults to 3.
        rho_pair (float, optional): fraction for selecting occupied pairs (K). Defaults to 0.75.
        twirl_threshold_pairs (int, optional): when active-pair count <= threshold, enable tying for singles.
            Defaults to 8.
        tie_singles (bool | None, optional): force-enable/disable tying for singles. If None, uses heuristic
            based on active-pair count. Defaults to None.
        daex_every (int, optional): period for DAEX insertion (every daex_every layers; default 3). Defaults to 3.
        small_break_eps (float, optional): tiny symmetry-breaking RZ angle inserted each layer. Defaults to 0.0075.
        topk_small_problem_orbital_cut (int, optional): threshold on spatial orbitals to use Top-2 heuristic.
            Defaults to 40.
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

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orbs: int = self.n_qubits
        self.n_spatial: int = max(0, self.n_spin_orbs // 2)

        # Electrons/occupation (closed-shell assumption for seniority-zero backbone)
        ne_act = 0
        try:
            ne_act = int(self.hamiltonian.get_active_electrons())
        except Exception:
            ne_act = 0
        if ne_act <= 0:
            try:
                ne_act = int(self.hamiltonian.get_electrons())
            except Exception:
                ne_act = 0
        self.n_elec: int = max(0, min(ne_act, self.n_spin_orbs))
        self.n_alpha: int = max(0, min(self.n_spatial, self.n_elec // 2))
        self.n_occ: int = self.n_alpha
        self.n_virt: int = max(0, self.n_spatial - self.n_occ)

        # Hyperparameters
        self.depth: int = max(0, int(depth))
        self.rho_pair: float = float(rho_pair)
        self.twirl_threshold_pairs: int = int(twirl_threshold_pairs)
        self.daex_every: int = max(1, int(daex_every))
        self.small_break_eps: float = float(small_break_eps)
        self.topk_small_problem_orbital_cut: int = int(topk_small_problem_orbital_cut)

        # Preamble small constants (non-trainable, from design E.1)
        self.delta_kick: float = 0.02  # HF-kick δ_Γ
        self.zeta0_starJ: float = 0.02  # per-irrep star-J ζ_Γ^0
        self.zeta_star_occ_layer: float = 0.02  # per-occupied star-J before mixer ζ_i^{*(ℓ)}

        # Selected subsets for O(N) wiring
        self.K_pairs: int = 0
        if self.n_spatial > 0 and self.n_occ > 0 and self.n_virt > 0:
            n_active_pairs = min(self.n_occ, self.n_virt)
            self.K_pairs = max(0, min(self.n_occ, math.ceil(self.rho_pair * n_active_pairs)))
        self.occ_sel: List[int] = list(range(max(0, self.K_pairs)))

        if self.n_spatial < self.topk_small_problem_orbital_cut:
            topk = min(2, self.n_virt)
        else:
            topk = max(1, int(math.floor(0.02 * self.n_virt)))
        self.virt_sel: List[int] = list(range(self.n_occ, self.n_occ + max(0, min(topk, self.n_virt))))

        # Heuristic symmetry tying for singles
        if tie_singles is None:
            n_active_pairs = min(self.n_occ, self.n_virt)
            self.tie_singles: bool = bool(n_active_pairs <= self.twirl_threshold_pairs)
        else:
            self.tie_singles = bool(tie_singles)

        # Derived topology per layer
        self.has_daex_layer: List[bool] = [((l % self.daex_every) == 0) for l in range(self.depth)]

        # Plaquettes per layer (independent square plaquettes)
        n_active_pairs = min(self.n_occ, self.n_virt)
        q_plaq = n_active_pairs // 2
        self.n_plaquettes: int = max(
            0,
            min(
                q_plaq,
                max(0, len(self.occ_sel) // 2),
                max(0, len(self.virt_sel) // 2),
            ),
        )

        # Pair-forest edges (XY bridges)
        self.forest_edges: List[Tuple[int, int, int, int]] = []  # (i, j, a, b)
        if len(self.occ_sel) >= 2 and len(self.virt_sel) >= 1:
            V = max(1, len(self.virt_sel))
            for k in range(len(self.occ_sel) - 1):
                i = self.occ_sel[k]
                j = self.occ_sel[k + 1]
                a = self.virt_sel[(k) % V]
                b = self.virt_sel[(k + 1) % V]
                self.forest_edges.append((i, j, a, b))

        # Ring coupler among selected virtuals
        self.has_ring: bool = bool(len(self.virt_sel) >= 2)

        # Parameter accounting per layer
        singles_per_layer = 0
        if len(self.occ_sel) > 0 and len(self.virt_sel) > 0:
            if self.tie_singles:
                singles_per_layer = len(self.virt_sel)
            else:
                singles_per_layer = len(self.occ_sel) * len(self.virt_sel)
        daex_per_layer_flags = self.has_daex_layer  # 1 param if True else 0
        doubles_per_layer = len(self.occ_sel) * len(self.virt_sel)
        plaquettes_per_layer = self.n_plaquettes
        forest_per_layer = len(self.forest_edges)
        ring_per_layer = 1 if self.has_ring else 0
        content_phase_per_layer = 1 if self.n_qubits > 0 else 0

        # Total params
        self.n_params = (
            self.depth * singles_per_layer
            + sum(1 for f in daex_per_layer_flags if f)
            + self.depth * doubles_per_layer
            + self.depth * plaquettes_per_layer
            + self.depth * forest_per_layer
            + self.depth * ring_per_layer
            + self.depth * content_phase_per_layer
        )

        # Store counts for use in circuit
        self._counts = {
            "singles_per_layer": singles_per_layer,
            "doubles_per_layer": doubles_per_layer,
            "plaquettes_per_layer": plaquettes_per_layer,
            "forest_per_layer": forest_per_layer,
            "ring_per_layer": ring_per_layer,
            "content_phase_per_layer": content_phase_per_layer,
        }

    # ---------- utility wiring helpers ----------
    def _wa(self, s: int) -> int:
        """Alpha wire for spatial orbital s."""
        return 2 * s

    def _wb(self, s: int) -> int:
        """Beta wire for spatial orbital s."""
        return 2 * s + 1

    def _orbital_rotation(self, phi: float, p: int, q: int) -> None:
        qml.OrbitalRotation(phi=phi, wires=[self._wa(p), self._wb(p), self._wa(q), self._wb(q)])

    def _single_excitation_pair(self, theta: float, i: int, a: int) -> None:
        qml.SingleExcitation(phi=theta, wires=[self._wa(i), self._wa(a)])
        qml.SingleExcitation(phi=theta, wires=[self._wb(i), self._wb(a)])

    def _double_excitation_pair(self, kappa: float, i: int, a: int) -> None:
        qml.DoubleExcitation(phi=kappa, wires=[self._wa(i), self._wb(i), self._wa(a), self._wb(a)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the HK‑SJ0‑3C‑DAEX1‑iSEP‑PF+PRC refined ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Helper locals
        occ_sel = self.occ_sel
        virt_sel = self.virt_sel
        V = len(virt_sel)
        K = len(occ_sel)

        # Prepare seniority-zero HF reference (closed-shell filling)
        n_occ_pairs = self.n_occ
        for s in range(n_occ_pairs):
            wa = self._wa(s)
            wb = self._wb(s)
            if wa < self.n_qubits:
                qml.PauliX(wires=wa)
            if wb < self.n_qubits:
                qml.PauliX(wires=wb)

        # Preamble: HF kick (HOMO-LUMO)
        if self.n_occ > 0 and self.n_virt > 0 and self.n_spatial >= 2:
            homo = self.n_occ - 1
            lumo = self.n_occ
            if 0 <= homo < self.n_spatial and 0 <= lumo < self.n_spatial:
                self._orbital_rotation(phi=self.delta_kick, p=homo, q=lumo)

        # Preamble: one-sided per-"irrep" star-J (approximated: all occ to top-k virtuals)
        if K > 0 and V > 0:
            for i in range(self.n_occ):  # use all initially occupied as weak star spokes
                for a in virt_sel:
                    self._orbital_rotation(phi=self.zeta0_starJ, p=i, q=a)

        # Parameter cursor
        idx = 0

        # Layered construction
        for layer in range(self.depth):
            # Backbone singles (with optional tying across virtuals)
            singles_this = self._counts["singles_per_layer"]
            if singles_this > 0:
                if self.tie_singles:
                    # One parameter per virtual target
                    for ai, a in enumerate(virt_sel):
                        theta = params[idx + ai]
                        for i in occ_sel:
                            self._single_excitation_pair(theta=theta, i=i, a=a)
                else:
                    cur = idx
                    for i in occ_sel:
                        for a in virt_sel:
                            theta = params[cur]
                            cur += 1
                            self._single_excitation_pair(theta=theta, i=i, a=a)
                idx += singles_this

            # DAEX block (first sub-cycle of 3-cycle): one xi per such layer
            if self.has_daex_layer[layer] and K > 0 and V > 0:
                xi = params[idx]
                idx += 1
                a0 = virt_sel[0]
                # Simple spectator choice: next occupied (cyclic). Spin-tied application.
                for k_i, i in enumerate(occ_sel):
                    s_i = occ_sel[(k_i + 1) % K] if K > 1 else i
                    # Guard against identical wires when K == 1
                    if s_i != i:
                        qml.IsingZZ(phi=xi, wires=[self._wa(s_i), self._wa(i)])
                        qml.IsingZZ(phi=xi, wires=[self._wb(s_i), self._wb(i)])
                    qml.IsingZZ(phi=-xi, wires=[self._wa(s_i), self._wa(a0)])
                    qml.IsingZZ(phi=-xi, wires=[self._wb(s_i), self._wb(a0)])

            # Pair-doubles (spin-tied pair excitations)
            doubles_this = self._counts["doubles_per_layer"]
            if doubles_this > 0:
                for i in occ_sel:
                    for a in virt_sel:
                        kappa = params[idx]
                        idx += 1
                        self._double_excitation_pair(kappa=kappa, i=i, a=a)

            # Independent square plaquettes (on disjoint (i,j)-(a,b) squares)
            plaq_this = self._counts["plaquettes_per_layer"]
            if plaq_this > 0:
                for t in range(plaq_this):
                    eta = params[idx]
                    idx += 1
                    i = occ_sel[2 * t]
                    j = occ_sel[2 * t + 1]
                    a = virt_sel[t % V]
                    b = virt_sel[(t + 1) % V]
                    # Four edges of the square with a balanced pattern
                    self._orbital_rotation(phi=eta, p=i, q=a)
                    self._orbital_rotation(phi=-eta, p=j, q=b)
                    self._orbital_rotation(phi=eta, p=i, q=b)
                    self._orbital_rotation(phi=-eta, p=j, q=a)

            # Pair-forest XY bridges (i->b; j->a) per forest edge
            forest_this = self._counts["forest_per_layer"]
            if forest_this > 0:
                for e in range(forest_this):
                    omega = params[idx]
                    idx += 1
                    i, j, a, b = self.forest_edges[e]
                    self._single_excitation_pair(theta=omega, i=i, a=b)
                    self._single_excitation_pair(theta=-omega, i=j, a=a)

            # Pair-ring coupler on virtual set (shared psi per layer)
            if self._counts["ring_per_layer"] > 0 and V >= 2:
                psi = params[idx]
                idx += 1
                for t in range(V):
                    p = virt_sel[t]
                    q = virt_sel[(t + 1) % V]
                    self._orbital_rotation(phi=psi, p=p, q=q)

            # Per-occupied small star-J before sparse mixer (constant)
            if K > 0 and V > 0:
                a0 = virt_sel[0]
                for i in occ_sel:
                    self._orbital_rotation(phi=self.zeta_star_occ_layer, p=i, q=a0)

            # Content phase (single shared angle per layer)
            if self._counts["content_phase_per_layer"] > 0:
                # Apply on a representative wire (LUMO alpha if exists, else last occupied alpha, else wire 0)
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

            # Tiny symmetry-breaking RZ on representative occupied alpha
            if self.n_occ > 0:
                rep_occ_a = self._wa(self.n_occ - 1)
                if rep_occ_a < self.n_qubits:
                    qml.RZ(phi=self.small_break_eps, wires=rep_occ_a)

        # End of circuit
        return
