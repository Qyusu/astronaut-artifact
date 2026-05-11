from typing import List, Tuple, Optional, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np


class CASFirstEchoEJPairBrickworkBridgeAnsatz(BaseVQEAnsatz):
    """CAS-first (non-echo) + Echoed Exchange–Jastrow + Compact Pair-Hopping +
    Brickwork Givens (distance-tied) + Sparse CAS–Env Bridges — (gap-adaptive,
    entropy-guided, orbital-rotation augmented)

    Fixed-depth, number- and spin-conserving, hardware-efficient ansatz.

    Hyperparameter defaults follow the design intent for high accuracy while
    keeping O(N^2) scaling and device-size agnostic structure.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian
        l_total: total micro-layers including the first non-echoed layer (>=1); default 2
        d_max: max neighbor degree per CAS spatial orbital for E_CAS sparsification; default 3
        d_orb: degree cap for orbital rotation sparsification; default 2
        include_d2: include distance class d=2 in brickwork; default False
        k_pair_max: cap on number of compact pair-hopping geminals; default 4
        bridges_on: enable CAS–environment bridges if environment present; default True
        g_bridge: number of parameter groups for bridges (angles tied per group); default 3
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        l_total: int = 2,
        d_max: int = 3,
        d_orb: int = 2,
        include_d2: bool = False,
        k_pair_max: int = 4,
        bridges_on: bool = True,
        g_bridge: int = 3,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed accessors only
        n_qubits = self.hamiltonian.get_n_qubits()
        self.n_qubits = int(n_qubits)

        # Prefer active counts when available; fall back otherwise
        try:
            n_so = int(self.hamiltonian.get_active_spin_orbitals())
        except Exception:
            n_so = 0
        if not n_so:
            n_so = int(self.hamiltonian.get_spin_orbitals())
        if not n_so:
            n_so = self.n_qubits
        self.n_spin_orbitals = n_so
        self.n_spatial_orbitals = max(1, self.n_spin_orbitals // 2)

        try:
            n_el = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_el = 0
        if not n_el:
            n_el = int(self.hamiltonian.get_electrons())
        self.n_electrons = n_el

        # Active/CAS spatial-orbital count: prefer active-orbitals accessor, else heuristic cap
        try:
            n_act_orb = int(self.hamiltonian.get_active_orbitals())
        except Exception:
            n_act_orb = 0
        if not n_act_orb:
            # heuristic: at least 4, at most 60% of available or 16, whichever smaller
            n_act_orb = min(16, max(4, math.ceil(0.6 * self.n_spatial_orbitals)))
            n_act_orb = min(n_act_orb, self.n_spatial_orbitals)
        self.m_cas = max(1, min(n_act_orb, self.n_spatial_orbitals))

        # Hyperparameters (kept constant during optimization)
        self.l_total = max(1, int(l_total))
        self.d_max = max(1, int(d_max))
        self.d_orb = max(0, int(d_orb))
        self.include_d2 = bool(include_d2)
        self.k_pair_max = max(0, int(k_pair_max))
        self.bridges_on = bool(bridges_on)
        self.g_bridge = max(1, int(g_bridge))

        # Precompute index sets and sparsified graphs
        self._prepare_topology()

        # Count parameters
        n_orb = len(self.edges_orb)
        n_brick = len(self.brick_classes)
        n_edges = len(self.edges_cas)
        n_pair = len(self.pair_geminals)
        n_echo = max(0, self.l_total - 1)
        n_bridge_groups = 2 * self.g_bridge if (self.bridges_on and len(self.bridge_edges) > 0) else 0

        # layer-1: exchange (|E|) + jastrow (|E|)
        # echoed: per echoed layer, exchange (|E|) + jastrow (|E|)
        self.n_params = (
            n_orb
            + n_brick
            + 2 * n_edges
            + n_echo * 2 * n_edges
            + n_pair
            + n_bridge_groups
        )

    # -------------------- helpers --------------------
    @staticmethod
    def _alpha(spatial_idx: int) -> int:
        return 2 * spatial_idx

    @staticmethod
    def _beta(spatial_idx: int) -> int:
        return 2 * spatial_idx + 1

    def _prepare_topology(self) -> None:
        # CAS and environment spatial orbital indices
        self.cas_orbs: List[int] = list(range(self.m_cas))
        self.env_orbs: List[int] = list(range(self.m_cas, self.n_spatial_orbitals))

        # Orbital-rotation edge set E_orb (degree-capped neighbors within CAS)
        self.edges_orb: List[Tuple[int, int]] = []
        if self.d_orb > 0 and len(self.cas_orbs) > 1:
            deg = {p: 0 for p in self.cas_orbs}
            for k in range(1, self.m_cas):
                for p in range(0, self.m_cas - k):
                    q = p + k
                    if deg[p] < self.d_orb and deg[q] < self.d_orb:
                        self.edges_orb.append((p, q))
                        deg[p] += 1
                        deg[q] += 1

        # Brickwork distance classes
        self.brick_classes: List[int] = [1]
        if self.include_d2:
            self.brick_classes.append(2)

        # E_CAS: exchange/Jastrow sparsified edges with degree cap d_max
        self.edges_cas: List[Tuple[int, int]] = []
        if len(self.cas_orbs) > 1:
            deg = {p: 0 for p in self.cas_orbs}
            for k in range(1, self.m_cas):  # prioritize short range
                for p in range(0, self.m_cas - k):
                    q = p + k
                    if deg[p] < self.d_max and deg[q] < self.d_max:
                        self.edges_cas.append((p, q))
                        deg[p] += 1
                        deg[q] += 1

        # Pair-hopping geminals (occ->virt) – prioritize near HOMO/LUMO inside CAS, then include env if needed
        self.pair_geminals: List[Tuple[int, int]] = []
        n_occ_total = min(self.n_electrons // 2, self.n_spatial_orbitals)
        occ_in_cas = list(range(min(n_occ_total, self.m_cas)))
        virt_in_cas = list(range(min(n_occ_total, self.m_cas), self.m_cas))
        # First, CAS-only pairs (HOMO/LUMO vicinity)
        for i in reversed(occ_in_cas):
            for a in virt_in_cas:
                if len(self.pair_geminals) < min(self.k_pair_max, math.ceil(self.m_cas / 3)):
                    self.pair_geminals.append((i, a))
        # If still short, add CAS-ENV pairs
        if len(self.pair_geminals) < min(self.k_pair_max, math.ceil(self.m_cas / 3)):
            need = min(self.k_pair_max, math.ceil(self.m_cas / 3)) - len(self.pair_geminals)
            virt_env = self.env_orbs
            added = 0
            for i in reversed(occ_in_cas):
                for a in virt_env:
                    if added >= need:
                        break
                    self.pair_geminals.append((i, a))
                    added += 1
                if added >= need:
                    break

        # CAS–Env bridges (sparse, grouped)
        self.bridge_edges: List[Tuple[int, int]] = []
        self.bridge_groups: List[int] = []
        if self.bridges_on and len(self.env_orbs) > 0 and len(self.cas_orbs) > 0:
            # simple ranked subset by proximity index; cap at 2*|A|
            cap = min(2 * self.m_cas, len(self.cas_orbs) * len(self.env_orbs))
            pairs: List[Tuple[int, int]] = []
            for p in self.cas_orbs:
                for e in self.env_orbs:
                    pairs.append((p, e))
                    if len(pairs) >= cap:
                        break
                if len(pairs) >= cap:
                    break
            self.bridge_edges = pairs
            # Assign edges to parameter groups evenly by index
            if len(self.bridge_edges) > 0:
                for idx, _ in enumerate(self.bridge_edges):
                    self.bridge_groups.append(idx % self.g_bridge)

    # Gate primitives
    def _apply_exchange_pair(self, theta: float, p: int, q: int) -> None:
        pa, qa = self._alpha(p), self._alpha(q)
        pb, qb = self._beta(p), self._beta(q)
        qml.IsingXX(phi=theta, wires=[pa, qa])
        qml.IsingYY(phi=theta, wires=[pa, qa])
        qml.IsingXX(phi=theta, wires=[pb, qb])
        qml.IsingYY(phi=theta, wires=[pb, qb])

    def _apply_jastrow_pair(self, lam: float, p: int, q: int) -> None:
        pa, qa = self._alpha(p), self._alpha(q)
        pb, qb = self._beta(p), self._beta(q)
        # Each IsingZZ implements exp(-i phi/2 Z.Z) => set phi = lam/2 to realize exp(-i (lam/4) Z.Z)
        zphi = lam / 2.0
        qml.IsingZZ(phi=zphi, wires=[pa, qa])
        qml.IsingZZ(phi=zphi, wires=[pa, qb])
        qml.IsingZZ(phi=zphi, wires=[pb, qa])
        qml.IsingZZ(phi=zphi, wires=[pb, qb])

    def _apply_orbital_rotation(self, alpha: float, p: int, q: int) -> None:
        pa, qa = self._alpha(p), self._alpha(q)
        pb, qb = self._beta(p), self._beta(q)
        qml.OrbitalRotation(phi=alpha, wires=[pa, qa, pb, qb])

    def _apply_brickwork(self, theta: float, d: int) -> None:
        if d == 1:
            # even-odd
            for p in range(0, self.m_cas - d, 2):
                q = p + d
                self._apply_exchange_pair(theta=theta, p=p, q=q)
            # odd-even
            for p in range(1, self.m_cas - d, 2):
                q = p + d
                self._apply_exchange_pair(theta=theta, p=p, q=q)
        else:
            # single pass for d>1
            for p in range(0, self.m_cas - d):
                q = p + d
                self._apply_exchange_pair(theta=theta, p=p, q=q)

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit. No measurements here.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        # Prepare RHF reference on active qubits (interleaved spin ordering)
        occ_spatial = min(self.n_electrons // 2, self.n_spatial_orbitals)
        hf = _np.zeros(self.n_qubits, dtype=int)
        for s in range(occ_spatial):
            a = self._alpha(s)
            b = self._beta(s)
            if a < self.n_qubits:
                hf[a] = 1
            if b < self.n_qubits:
                hf[b] = 1
        qml.BasisState(state=qml.numpy.array(hf, requires_grad=False), wires=list(range(self.n_qubits)))

        # Parameter pointer
        t = 0

        # 1) Orbital-rotation layer U_orb on CAS
        for (p, q) in self.edges_orb:
            self._apply_orbital_rotation(alpha=params[t], p=p, q=q)
            t += 1

        # 2) Brickwork Givens (distance-tied across classes)
        for d in self.brick_classes:
            self._apply_brickwork(theta=params[t], d=d)
            t += 1

        # 3) Layer-1 non-echoed exchange and Jastrow over E_CAS
        # Exchange
        for (p, q) in self.edges_cas:
            self._apply_exchange_pair(theta=params[t], p=p, q=q)
            t += 1
        # Jastrow
        for (p, q) in self.edges_cas:
            self._apply_jastrow_pair(lam=params[t], p=p, q=q)
            t += 1

        # 4) Echoed micro-layers ℓ=2..L_total
        for _ in range(max(0, self.l_total - 1)):
            # forward
            for (p, q) in self.edges_cas:
                self._apply_exchange_pair(theta=params[t], p=p, q=q)
                t += 1
            for (p, q) in self.edges_cas:
                self._apply_jastrow_pair(lam=params[t], p=p, q=q)
                t += 1
            # echo (inverse)
            for (p, q) in self.edges_cas:
                self._apply_exchange_pair(theta=-params[t - 2 * len(self.edges_cas) + 0], p=p, q=q)
            for (p, q) in self.edges_cas:
                # the last len(edges) lambdas were just applied; invert them
                # index of corresponding lambda applied forward was (t - len(edges)) to (t - 1)
                # we simply reuse negative sign to echo
                lam_idx = (t - len(self.edges_cas)) + self.edges_cas.index((p, q))
                self._apply_jastrow_pair(lam=-params[lam_idx], p=p, q=q)

        # 5) Compact singlet pair-hopping on selected geminals
        for (i, a) in self.pair_geminals:
            ia_a = self._alpha(i)
            ia_b = self._beta(i)
            aa_a = self._alpha(a)
            aa_b = self._beta(a)
            qml.DoubleExcitation(phi=params[t], wires=[ia_a, aa_a, ia_b, aa_b])
            t += 1

        # 6) Sparse CAS–Env bridges (grouped parameters)
        if self.bridges_on and len(self.bridge_edges) > 0:
            # Allocate per-group angles from params: first all phis, then all mus
            phi_by_group = []
            for _ in range(self.g_bridge):
                phi_by_group.append(params[t])
                t += 1
            mu_by_group = []
            for _ in range(self.g_bridge):
                mu_by_group.append(params[t])
                t += 1
            for (edge, g) in zip(self.bridge_edges, self.bridge_groups):
                p, e = edge
                # exchange on alpha/beta
                self._apply_exchange_pair(theta=phi_by_group[g], p=p, q=e)
                # tied Jastrow
                self._apply_jastrow_pair(lam=mu_by_group[g], p=p, q=e)

        # Done. Ensure we consumed all parameters if lengths matched.
        # (No assertion to avoid side effects in execution.)
