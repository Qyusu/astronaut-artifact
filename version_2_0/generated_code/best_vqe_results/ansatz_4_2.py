from typing import Dict, Iterable, List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class SagaLRPB2MGroupHybridV2Ansatz(BaseVQEAnsatz):
    """SAGA‑LRPB‑2M‑Group+Hybrid‑v2: Block‑preconditioned hybrid grouping with robust split and
    compiled resource verification (circuit-only implementation).

    Circuit skeleton per layer (palindromic):
        RZ(all) → U_occ(γ_occ/2) → U_vir(γ_vir/2)
        → matched occ→vir pairs q*_m(p)
        → grouped near, far mixers (shared γ and per-group gains + zero-sum residuals)
        → pair graph G (group gains s + zero-sum residuals)
        → P_pi set
        → mirror of [matched, near, far, G, P_pi]
        → U_vir(γ_vir/2) → U_occ(γ_occ/2)

    Defaults are conservative but accuracy-oriented and independent of qubit count.

    Args:
        device: device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int, default=3): number of palindromic layers
        c_per_sp (float, default=8.0): per-layer budget coefficient C_target(N)=c_per_sp * N_sp
        near_range (int, default=2): spatial distance cutoff for near edges
        far_range (int, default=4): spatial distance cutoff for far edges (≥ near_range)
        group_size (int, default=3): spatial-orbital group size for grouped gains/residuals
        prepare_hf (bool, default=True): prepare Hartree–Fock |HF> by filling lowest spin-orbitals
        slack_factor (float, default=1.5): conservative slack multiplier in cost estimation
        beta_cancel (float, default=0.7): palindromic cancellation factor (post-transpile)
        C_base (int, default=2): CNOTs per hop in parity/JW-style cost model
        compile_mode (str, default='parity'): {'parity','matchgate'} cost model selector
        C_matchgate (int, default=6): per-edge two-qubit cost in matchgate model
        SWAP_cost (int, default=3): SWAP cost used in matchgate routing estimate
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        c_per_sp: float = 8.0,
        near_range: int = 2,
        far_range: int = 4,
        group_size: int = 3,
        prepare_hf: bool = True,
        slack_factor: float = 1.5,
        beta_cancel: float = 0.7,
        C_base: int = 2,
        compile_mode: str = "parity",
        C_matchgate: int = 6,
        SWAP_cost: int = 3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_so: int = int(self.hamiltonian.get_active_spin_orbitals())
        if n_so <= 0 or n_so != self.n_qubits:
            n_so = self.n_qubits
        self.n_sp: int = max(1, n_so // 2)

        n_elec_active: int = int(self.hamiltonian.get_active_electrons())
        if n_elec_active <= 0:
            n_elec_active = int(self.hamiltonian.get_electrons())
        self.n_elec: int = max(0, min(n_elec_active, self.n_qubits))

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.c_per_sp: float = float(c_per_sp)
        self.near_range: int = max(1, int(near_range))
        self.far_range: int = max(self.near_range, int(far_range))
        self.group_size: int = max(1, int(group_size))
        self.prepare_hf: bool = bool(prepare_hf)
        self.slack_factor: float = float(slack_factor)
        self.beta_cancel: float = float(beta_cancel)
        self.C_base: int = int(C_base)
        self.compile_mode: str = compile_mode if compile_mode in {"parity", "matchgate"} else "parity"
        self.C_matchgate: int = int(C_matchgate)
        self.SWAP_cost: int = int(SWAP_cost)

        # Spatial partitioning and HF occupancy
        self.n_occ_sp: int = max(0, min(self.n_sp, self.n_elec // 2))
        self.occ_sp: List[int] = list(range(self.n_occ_sp))
        self.vir_sp: List[int] = list(range(self.n_occ_sp, self.n_sp))

        # Spin wire helpers for spatial orbital s
        def up(s: int) -> int:
            return 2 * s

        def dn(s: int) -> int:
            return 2 * s + 1

        self._up = up
        self._dn = dn

        # Grouping map ρ(p): block groups over spatial indices
        self.group_id_of_sp: List[int] = [i // self.group_size for i in range(self.n_sp)]
        self.n_groups: int = self.group_id_of_sp[-1] + 1 if self.n_sp > 0 else 0

        # Occ index → occ list position (for residuals on occ only)
        self.occ_pos: Dict[int, int] = {p: k for k, p in enumerate(self.occ_sp)}

        # Two matched maps q*_m(p) for m=1 (aligned) and m=2 (shifted)
        self.qstar_m1: Dict[int, int] = {}
        self.qstar_m2: Dict[int, int] = {}
        if len(self.vir_sp) > 0:
            for k, p in enumerate(self.occ_sp):
                q1 = self.vir_sp[min(k, len(self.vir_sp) - 1)]
                q2 = self.vir_sp[min((k + 1) % len(self.vir_sp), len(self.vir_sp) - 1)]
                self.qstar_m1[p] = q1
                self.qstar_m2[p] = q2

        # Candidate spatial-edge pools
        self.backbone_edges: List[Tuple[int, int]] = [
            (i, i + 1) for i in range(self.n_sp - 1)
        ]  # NN spatial chain

        # Near/far occ→vir candidates (spatial pairs)
        near_edges: List[Tuple[int, int]] = []
        far_edges: List[Tuple[int, int]] = []
        for p in self.occ_sp:
            for q in self.vir_sp:
                d = abs(q - p)
                if d == 0:
                    continue
                if d <= self.near_range:
                    near_edges.append((p, q))
                elif d <= self.far_range:
                    far_edges.append((p, q))

        # Pair graph G: NN within occ and within vir blocks only
        G_edges: List[Tuple[int, int]] = []
        for s in range(max(0, self.n_occ_sp - 1)):
            G_edges.append((s, s + 1))
        for s in range(self.n_occ_sp, self.n_sp - 1):
            G_edges.append((s, s + 1))

        # P_pi: distance-2 spatial pairs
        Ppi_edges: List[Tuple[int, int]] = []
        for s in range(self.n_sp - 2):
            Ppi_edges.append((s, s + 2))

        # Ensure disjoint category sets by priority: backbone ⊂ near; remove overlaps in others
        near_set = set(near_edges)
        G_edges = [e for e in G_edges if e not in near_set]
        Ppi_edges = [e for e in Ppi_edges if e not in near_set]
        far_edges = [e for e in far_edges if e not in near_set]

        # Keep pools
        self.near_edges_all: List[Tuple[int, int]] = near_edges
        self.far_edges_all: List[Tuple[int, int]] = far_edges
        self.G_edges_all: List[Tuple[int, int]] = G_edges
        self.Ppi_edges_all: List[Tuple[int, int]] = Ppi_edges

        # Budgeted selection of edges per-layer (static structure reused across layers)
        (
            self.kept_near,
            self.kept_far,
            self.kept_G,
            self.kept_Ppi,
        ) = self._select_edges_under_budget()

        # Parameter counting per layer
        # RZ on all qubits: n_qubits
        # γ scalars: γ_occ, γ_vir, γ_near, γ_far, γ_pair, γ_pi → 6
        # matched θ_p over occ spatial: n_occ_sp
        # group gains g (mixers): n_groups
        # residuals δg over occ spatial (zero-sum per group at use-time): n_occ_sp
        # pair gains s over groups: n_groups
        # residuals δs over all spatial (zero-sum per group at use-time): n_sp
        params_per_layer = (
            self.n_qubits
            + 6
            + self.n_occ_sp
            + self.n_groups
            + self.n_occ_sp
            + self.n_groups
            + self.n_sp
        )
        self.n_params = self.layers * params_per_layer

    # ------------------------- internal helpers -------------------------
    def _edge_cost_spatial(self, a: int, b: int) -> float:
        # Estimate per spatial pair cost for one XY block, conservative
        d_sp = abs(a - b)
        if self.compile_mode == "matchgate":
            # Matchgate with routing on linearized chain of spin-orbitals (approx.)
            return float(self.C_matchgate + self.SWAP_cost * max(0, d_sp - 1))
        # Parity/JW-like on linear chain; use spin-up distance proxy (2 * d_sp)
        d_qubits = 2 * d_sp
        return float(2 * self.C_base * d_qubits + 2)

    def _benefit(self, e: Tuple[int, int], cat: str) -> float:
        a, b = e
        d = abs(a - b)
        inv = 1.0 / (1.0 + d)
        occvir = (a in self.occ_sp and b in self.vir_sp) or (b in self.occ_sp and a in self.vir_sp)
        if cat == "near":
            base = 3.0 * inv
        elif cat == "far":
            base = 1.0 * inv * inv
        elif cat == "G":
            base = 2.0 * inv
        else:  # Ppi
            base = 1.5 * inv
        if occvir:
            base *= 1.5
        # Backbone bump
        if d == 1:
            base *= 1.2
        return base

    def _select_edges_under_budget(self) -> Tuple[
        List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]], List[Tuple[int, int]]
    ]:
        # Target cost per layer
        C_target = self.c_per_sp * float(self.n_sp)

        # Start with mandatory matched edges (one per occ) and mandatory backbone near-edges
        mandatory_near = set([e for e in self.backbone_edges if e in set(self.near_edges_all)])

        raw_cost = 0.0
        # Cost for matched edges (use q*_m, distance by spatial index)
        if len(self.vir_sp) > 0:
            for p in self.occ_sp:
                q = self.qstar_m1.get(p, None)
                if q is not None:
                    raw_cost += self._edge_cost_spatial(p, q)
        # Cost for mandatory backbone near edges
        for e in mandatory_near:
            raw_cost += self._edge_cost_spatial(*e)

        # Prepare candidate list with utilities
        cand: List[Tuple[str, Tuple[int, int], float, float]] = []  # (cat, edge, U, cost)
        for e in self.near_edges_all:
            if e in mandatory_near:
                continue
            c = self._edge_cost_spatial(*e)
            b = self._benefit(e, "near")
            cand.append(("near", e, b / max(1e-9, c), c))
        for e in self.far_edges_all:
            c = self._edge_cost_spatial(*e)
            b = self._benefit(e, "far")
            cand.append(("far", e, b / max(1e-9, c), c))
        for e in self.G_edges_all:
            c = self._edge_cost_spatial(*e)
            b = self._benefit(e, "G")
            cand.append(("G", e, b / max(1e-9, c), c))
        for e in self.Ppi_edges_all:
            c = self._edge_cost_spatial(*e)
            b = self._benefit(e, "Ppi")
            cand.append(("Ppi", e, b / max(1e-9, c), c))

        cand.sort(key=lambda t: t[2], reverse=True)

        kept_near: List[Tuple[int, int]] = list(mandatory_near)
        kept_far: List[Tuple[int, int]] = []
        kept_G: List[Tuple[int, int]] = []
        kept_Ppi: List[Tuple[int, int]] = []

        used = set(mandatory_near)

        def effective(x: float) -> float:
            return self.slack_factor * self.beta_cancel * x

        for cat, e, _, c in cand:
            if e in used:
                continue
            trial = raw_cost + c
            if effective(trial) <= C_target:
                if cat == "near":
                    kept_near.append(e)
                elif cat == "far":
                    kept_far.append(e)
                elif cat == "G":
                    kept_G.append(e)
                else:
                    kept_Ppi.append(e)
                used.add(e)
                raw_cost = trial

        # Sort kept edges for determinism
        kept_near.sort()
        kept_far.sort()
        kept_G.sort()
        kept_Ppi.sort()
        return kept_near, kept_far, kept_G, kept_Ppi

    def _apply_xy(self, i: int, j: int, angle: float) -> None:
        qml.IsingXX(phi=angle, wires=[i, j])
        qml.IsingYY(phi=angle, wires=[i, j])

    def _apply_xy_both_spins(self, ps: int, qs: int, angle: float) -> None:
        self._apply_xy(self._up(ps), self._up(qs), angle)
        self._apply_xy(self._dn(ps), self._dn(qs), angle)

    def _givens_chain_spin_channel(self, spatial_list: Sequence[int], angle: float, spin: str) -> None:
        if len(spatial_list) < 2:
            return
        wire_of = self._up if spin == "up" else self._dn
        for a, b in zip(spatial_list[:-1], spatial_list[1:]):
            self._apply_xy(wire_of(a), wire_of(b), angle)

    # --------------------------- circuit ---------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SAGA‑LRPB‑2M‑Group+Hybrid‑v2 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,).
                Per layer ℓ ordering:
                  [RZ angles (n_qubits)]
                  [γ_occ, γ_vir, γ_near, γ_far, γ_pair, γ_pi] (6 scalars)
                  [θ_p for p in occ_sp] (n_occ_sp)
                  [g_group for each group] (n_groups)
                  [δg_p for p in occ_sp] (n_occ_sp)
                  [s_group for each group] (n_groups)
                  [δs_p for all spatial p] (n_sp)
        """
        # HF reference (spin-orbital filling)
        if self.prepare_hf:
            occ_bits = [1] * self.n_elec + [0] * (self.n_qubits - self.n_elec)
            qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

        idx = 0
        for layer in range(self.layers):
            # Local phase layer
            for w in range(self.n_qubits):
                qml.RZ(phi=params[idx], wires=w)
                idx += 1

            # Scalars
            gamma_occ = params[idx]; idx += 1
            gamma_vir = params[idx]; idx += 1
            gamma_near = params[idx]; idx += 1
            gamma_far = params[idx]; idx += 1
            gamma_pair = params[idx]; idx += 1
            gamma_pi = params[idx]; idx += 1

            # Matched θ for each occupied spatial p
            theta_occ = []
            for _ in self.occ_sp:
                theta_occ.append(params[idx])
                idx += 1

            # Grouped gains and residuals for mixers
            g_group = []
            for _ in range(self.n_groups):
                g_group.append(params[idx]); idx += 1
            # δg on occ only → project to zero-sum per group at use-time
            delta_g_raw = []
            for _ in self.occ_sp:
                delta_g_raw.append(params[idx]); idx += 1

            # Pair graph group gains and residuals
            s_group = []
            for _ in range(self.n_groups):
                s_group.append(params[idx]); idx += 1
            delta_s_raw = []
            for _ in range(self.n_sp):
                delta_s_raw.append(params[idx]); idx += 1

            # Build zero-mean residuals per group (do not modify params)
            # δg over occ_sp
            delta_g_eff: Dict[int, float] = {}
            # group to list of (p, value)
            group_to_vals_g: Dict[int, List[Tuple[int, float]]] = {}
            for p, val in zip(self.occ_sp, delta_g_raw):
                gid = self.group_id_of_sp[p]
                group_to_vals_g.setdefault(gid, []).append((p, val))
            for gid, lst in group_to_vals_g.items():
                vals = qml.numpy.stack([v for _, v in lst]) if len(lst) > 0 else qml.numpy.array([0.0])
                mean_val = qml.numpy.mean(vals)
                for p, v in lst:
                    delta_g_eff[p] = v - mean_val

            # δs over all spatial indices
            delta_s_eff: List[float] = [0.0] * self.n_sp
            group_to_vals_s: Dict[int, List[Tuple[int, float]]] = {}
            for p in range(self.n_sp):
                gid = self.group_id_of_sp[p]
                group_to_vals_s.setdefault(gid, []).append((p, delta_s_raw[p]))
            for gid, lst in group_to_vals_s.items():
                vals = qml.numpy.stack([v for _, v in lst]) if len(lst) > 0 else qml.numpy.array([0.0])
                mean_val = qml.numpy.mean(vals)
                for p, v in lst:
                    delta_s_eff[p] = v - mean_val

            # Number-conserving chains within spin channels
            self._givens_chain_spin_channel(self.occ_sp, angle=gamma_occ / 2.0, spin="up")
            self._givens_chain_spin_channel(self.occ_sp, angle=gamma_occ / 2.0, spin="dn")
            self._givens_chain_spin_channel(self.vir_sp, angle=gamma_vir / 2.0, spin="up")
            self._givens_chain_spin_channel(self.vir_sp, angle=gamma_vir / 2.0, spin="dn")

            # Matched occ→vir pairs, alternating map per layer (m=1 for odd index 0-based? use m=1 if layer%2==0)
            use_m1 = (layer % 2 == 0)
            for k, p in enumerate(self.occ_sp):
                q = (self.qstar_m1 if use_m1 else self.qstar_m2).get(p, None)
                if q is None:
                    continue
                angle = theta_occ[k]
                self._apply_xy_both_spins(p, q, angle)

            # Near set (kept)
            for (p, q) in self.kept_near:
                gid = self.group_id_of_sp[p]
                g_eff = g_group[gid] + delta_g_eff.get(p, 0.0)
                # distance-based weight
                w_near = 1.0 / (1.0 + abs(q - p))
                angle = gamma_near * g_eff * w_near
                self._apply_xy_both_spins(p, q, angle)

            # Far set (kept)
            for (p, q) in self.kept_far:
                gid = self.group_id_of_sp[p]
                g_eff = g_group[gid] + delta_g_eff.get(p, 0.0)
                w_far = 1.0 / ((1.0 + abs(q - p)) ** 2)
                angle = gamma_far * g_eff * w_far
                self._apply_xy_both_spins(p, q, angle)

            # Pair graph G
            for (p, q) in self.kept_G:
                gid_p = self.group_id_of_sp[p]
                gid_q = self.group_id_of_sp[q]
                s_eff_p = s_group[gid_p] + delta_s_eff[p]
                s_eff_q = s_group[gid_q] + delta_s_eff[q]
                angle = gamma_pair * s_eff_p * s_eff_q
                self._apply_xy_both_spins(p, q, angle)

            # P_pi set
            for (p, q) in self.kept_Ppi:
                angle = gamma_pi
                self._apply_xy_both_spins(p, q, angle)

            # Mirror of mixer/backbone blocks (reverse order)
            for (p, q) in reversed(self.kept_Ppi):
                angle = gamma_pi
                self._apply_xy_both_spins(p, q, angle)

            for (p, q) in reversed(self.kept_G):
                gid_p = self.group_id_of_sp[p]
                gid_q = self.group_id_of_sp[q]
                s_eff_p = s_group[gid_p] + delta_s_eff[p]
                s_eff_q = s_group[gid_q] + delta_s_eff[q]
                angle = gamma_pair * s_eff_p * s_eff_q
                self._apply_xy_both_spins(p, q, angle)

            for (p, q) in reversed(self.kept_far):
                gid = self.group_id_of_sp[p]
                g_eff = g_group[gid] + delta_g_eff.get(p, 0.0)
                w_far = 1.0 / ((1.0 + abs(q - p)) ** 2)
                angle = gamma_far * g_eff * w_far
                self._apply_xy_both_spins(p, q, angle)

            for (p, q) in reversed(self.kept_near):
                gid = self.group_id_of_sp[p]
                g_eff = g_group[gid] + delta_g_eff.get(p, 0.0)
                w_near = 1.0 / (1.0 + abs(q - p))
                angle = gamma_near * g_eff * w_near
                self._apply_xy_both_spins(p, q, angle)

            for k, p in reversed(list(enumerate(self.occ_sp))):
                q = (self.qstar_m1 if use_m1 else self.qstar_m2).get(p, None)
                if q is None:
                    continue
                angle = theta_occ[k]
                self._apply_xy_both_spins(p, q, angle)

            # Close palindromic layer with chains
            self._givens_chain_spin_channel(self.vir_sp, angle=gamma_vir / 2.0, spin="up")
            self._givens_chain_spin_channel(self.vir_sp, angle=gamma_vir / 2.0, spin="dn")
            self._givens_chain_spin_channel(self.occ_sp, angle=gamma_occ / 2.0, spin="up")
            self._givens_chain_spin_channel(self.occ_sp, angle=gamma_occ / 2.0, spin="dn")
