from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as np


class PaSSPEXButterfly(BaseVQEAnsatz):
    """PaSS-PEX-Butterfly ansatz (final).

    Layering: paired XY, paired ZZ, pairX (double-excitation), tiny ZZZ, per-wire RZ, with an optional
    one-shot delocalization booster (circulant/Givens/random-XY) applied before the main stack.

    The ansatz is defined on spin-orbital wires assuming interleaved ordering [pα=2p, pβ=2p+1].

    Automated mode decision (pair/DOCI-like vs full) is implemented heuristically using only
    information available via MolecularHamiltonian getters.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers_main (int, optional): number of main repeating layers. Defaults to 2.
        periodic (bool, optional): treat spatial lattice with periodic boundary (ring). Defaults to False.
        include_pairx (bool, optional): include pair-exchange double-excitation layer. Defaults to True.
        include_zzz (bool, optional): include tiny ZZZ layer. Defaults to True.
        booster_type (str, optional): one of {"circulant", "givens", "random_xy", "none"}. Defaults to "circulant".
        c_max (int, optional): per-edge parity/routing budget proxy used to cap circulant distance. Defaults to 8.
        max_circulant_distance (int | None, optional): explicit max spatial distance; overrides c_max rule if set. Defaults to None.
        randomized_alpha (float, optional): fraction of spatial chords for randomized XY booster. Defaults to 0.25.
        seed (int, optional): RNG seed for randomized XY booster. Defaults to 23.
        mode_decision (str, optional): {"auto","pair","full"}; auto decides from electron counts. Defaults to "auto".
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_main: int = 2,
        periodic: bool = False,
        include_pairx: bool = True,
        include_zzz: bool = True,
        booster_type: str = "circulant",
        c_max: int = 8,
        max_circulant_distance: int | None = None,
        randomized_alpha: float = 0.25,
        seed: int = 23,
        mode_decision: str = "auto",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # qubit and orbital counts (only via allowed getters)
        n_qubits_from_h = self.hamiltonian.get_n_qubits()
        self.n_qubits: int = int(n_qubits_from_h)
        # Prefer active spin orbitals if available; otherwise fall back
        so_active = self.hamiltonian.get_active_spin_orbitals()
        so_total = self.hamiltonian.get_spin_orbitals()
        so = int(so_active if (so_active is not None and so_active > 0) else (so_total if (so_total is not None and so_total > 0) else self.n_qubits))
        self.n_spin_orbitals: int = max(1, min(self.n_qubits, so))
        self.n_spatial: int = self.n_spin_orbitals // 2

        # Electrons (prefer active electrons if available)
        e_active = self.hamiltonian.get_active_electrons()
        e_total = self.hamiltonian.get_electrons()
        self.nelec: int = int(e_active if (e_active is not None and e_active > 0) else (e_total if (e_total is not None and e_total > 0) else 0))

        # Heuristic mode decision (pair/DOCI-like vs full). Only uses allowed getters.
        if mode_decision not in {"auto", "pair", "full"}:
            mode_decision = "auto"
        if mode_decision == "pair":
            self.mode = "pair"
        elif mode_decision == "full":
            self.mode = "full"
        else:
            # auto: choose pair mode if electrons are even and map cleanly to spatial pairs
            self.mode = "pair" if (self.nelec % 2 == 0 and self.n_spatial >= 1) else "full"

        # Hyperparameters
        self.layers_main = int(max(0, layers_main))
        self.periodic = bool(periodic)
        self.include_pairx = bool(include_pairx)
        self.include_zzz = bool(include_zzz)
        self.booster_type = booster_type if booster_type in {"circulant", "givens", "random_xy", "none"} else "circulant"
        self.c_max = int(max(0, c_max))
        self.randomized_alpha = float(max(0.0, min(1.0, randomized_alpha)))
        self.seed = int(seed)

        # Connectivity (spatial index graph)
        self.edges_line = self._build_line_edges(self.n_spatial, self.periodic)
        # For simplicity, use the same set for XY/ZZ and pairX
        self.edges_xy = list(self.edges_line)
        self.edges_zz = list(self.edges_line)
        self.edges_pairx = list(self.edges_line)
        # ZZZ triads (per spin)
        self.triads = self._build_triads(self.n_spatial, self.periodic)

        # Booster configuration
        if max_circulant_distance is not None:
            dmax = int(max(1, min(max_circulant_distance, max(0, self.n_spatial - 1))))
        else:
            # c_max rule: d_spatial <= floor((c_max/4) + 0.5)
            dmax = int(max(1, min(self.n_spatial - 1, int(np.floor(self.c_max / 4.0 + 0.5))))) if self.n_spatial > 1 else 1
        self.booster_distances = list(range(1, dmax + 1)) if self.booster_type == "circulant" else []

        # Randomized XY edges preselection (deterministic)
        self.random_xy_edges: list[tuple[int, int]] = []
        if self.booster_type == "random_xy" and self.n_spatial > 1:
            rng = np.random.RandomState(self.seed)
            all_edges = []
            # Allow distances up to dmax
            for d in range(1, dmax + 1):
                es = self._build_distance_edges(self.n_spatial, d, self.periodic)
                all_edges.extend(es)
            all_edges = list(dict.fromkeys(all_edges))  # unique
            k_pick = max(0, int(np.ceil(self.randomized_alpha * self.n_spatial)))
            if k_pick > 0 and len(all_edges) > 0:
                idxs = rng.choice(len(all_edges), size=min(k_pick, len(all_edges)), replace=False)
                self.random_xy_edges = [all_edges[i] for i in idxs]

        # Parameter counting
        n_edges_xy = len(self.edges_xy)
        n_edges_zz = len(self.edges_zz)
        n_edges_pairx = len(self.edges_pairx) if self.include_pairx else 0
        n_triads_per_spin = len(self.triads) if self.include_zzz else 0
        n_triads_total = 2 * n_triads_per_spin  # alpha and beta
        n_rz_per_layer = self.n_spin_orbitals

        params_per_layer = n_edges_xy + n_edges_zz + n_edges_pairx + n_triads_total + n_rz_per_layer

        if self.booster_type == "circulant":
            booster_params = len(self.booster_distances)
        elif self.booster_type in {"givens", "random_xy"}:
            booster_params = 1 if self.n_spatial > 1 else 0
        else:
            booster_params = 0

        self.n_params = int(booster_params + self.layers_main * params_per_layer)

    # ----------------------------- helpers -----------------------------

    def _alpha_wire(self, p: int) -> int:
        w = 2 * p
        return w if w < self.n_spin_orbitals else self.n_spin_orbitals - 1

    def _beta_wire(self, p: int) -> int:
        w = 2 * p + 1
        return w if w < self.n_spin_orbitals else self.n_spin_orbitals - 1

    @staticmethod
    def _build_line_edges(n_spatial: int, periodic: bool) -> list[tuple[int, int]]:
        if n_spatial <= 1:
            return []
        edges: list[tuple[int, int]] = []
        last = n_spatial if periodic else n_spatial - 1
        for p in range(last):
            q = (p + 1) % n_spatial
            if p < q:
                edges.append((p, q))
        return edges

    @staticmethod
    def _build_distance_edges(n_spatial: int, d: int, periodic: bool) -> list[tuple[int, int]]:
        if n_spatial <= 1 or d <= 0:
            return []
        edges: list[tuple[int, int]] = []
        for p in range(n_spatial):
            q = (p + d) % n_spatial
            if not periodic and p + d >= n_spatial:
                continue
            if p < q:
                edges.append((p, q))
        return edges

    @staticmethod
    def _build_triads(n_spatial: int, periodic: bool) -> list[tuple[int, int, int]]:
        if n_spatial < 3:
            return []
        triads: list[tuple[int, int, int]] = []
        last = n_spatial if periodic else (n_spatial - 2)
        for p in range(last):
            i = p
            j = (p + 1) % n_spatial
            k = (p + 2) % n_spatial
            if not periodic and (p + 2) >= n_spatial:
                continue
            triads.append((i, j, k))
        return triads

    # ----------------------------- circuit -----------------------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PaSS-PEX-Butterfly ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector with shape (n_params,).
        """
        # Prepare a closed-shell HF reference: flip the lowest nelec spin orbitals
        n_fill = int(max(0, min(self.nelec, self.n_spin_orbitals)))
        for w in range(n_fill):
            qml.PauliX(wires=w)

        idx = 0

        # One-shot booster (pre-delocalizer)
        if self.booster_type == "circulant" and len(self.booster_distances) > 0 and self.n_spatial > 1:
            for d in self.booster_distances:
                kappa = params[idx]
                idx += 1
                # Apply same angle across all chords at distance d, both spins
                for p in range(self.n_spatial):
                    if self.periodic:
                        q = (p + d) % self.n_spatial
                        if p == q:
                            continue
                        qa = self._alpha_wire(p)
                        qb = self._alpha_wire(q)
                        qml.SingleExcitation(phi=kappa, wires=[qa, qb])
                        qa = self._beta_wire(p)
                        qb = self._beta_wire(q)
                        qml.SingleExcitation(phi=kappa, wires=[qa, qb])
                    else:
                        q = p + d
                        if q >= self.n_spatial:
                            continue
                        qa = self._alpha_wire(p)
                        qb = self._alpha_wire(q)
                        qml.SingleExcitation(phi=kappa, wires=[qa, qb])
                        qa = self._beta_wire(p)
                        qb = self._beta_wire(q)
                        qml.SingleExcitation(phi=kappa, wires=[qa, qb])

        elif self.booster_type == "givens" and self.n_spatial > 1:
            kappa = params[idx]
            idx += 1
            # Near-neighbor spin-adapted orbital rotations
            nsteps = self.n_spatial if self.periodic else (self.n_spatial - 1)
            for p in range(nsteps):
                q = (p + 1) % self.n_spatial
                wa = self._alpha_wire(p)
                wb = self._beta_wire(p)
                wc = self._alpha_wire(q)
                wd = self._beta_wire(q)
                if not self.periodic and p + 1 >= self.n_spatial:
                    continue
                qml.OrbitalRotation(phi=kappa, wires=[wa, wb, wc, wd])

        elif self.booster_type == "random_xy" and len(self.random_xy_edges) > 0:
            kappa = params[idx]
            idx += 1
            for (p, q) in self.random_xy_edges:
                qa = self._alpha_wire(p)
                qb = self._alpha_wire(q)
                qml.SingleExcitation(phi=kappa, wires=[qa, qb])
                qa = self._beta_wire(p)
                qb = self._beta_wire(q)
                qml.SingleExcitation(phi=kappa, wires=[qa, qb])

        # Main layered structure
        for _ in range(self.layers_main):
            # 1) Paired XY layer (spin-separable)
            for (p, q) in self.edges_xy:
                theta = params[idx]
                idx += 1
                qa = self._alpha_wire(p)
                qb = self._alpha_wire(q)
                qml.SingleExcitation(phi=theta, wires=[qa, qb])
                qa = self._beta_wire(p)
                qb = self._beta_wire(q)
                qml.SingleExcitation(phi=theta, wires=[qa, qb])

            # 2) Paired ZZ layer
            for (p, q) in self.edges_zz:
                zeta = params[idx]
                idx += 1
                qa = self._alpha_wire(p)
                qb = self._alpha_wire(q)
                qml.IsingZZ(phi=zeta, wires=[qa, qb])
                qa = self._beta_wire(p)
                qb = self._beta_wire(q)
                qml.IsingZZ(phi=zeta, wires=[qa, qb])

            # 3) PairX layer (pair exchange via double excitation)
            if self.include_pairx:
                for (p, q) in self.edges_pairx:
                    chi = params[idx]
                    idx += 1
                    qa = self._alpha_wire(p)
                    qb = self._beta_wire(p)
                    qc = self._alpha_wire(q)
                    qd = self._beta_wire(q)
                    qml.DoubleExcitation(phi=chi, wires=[qa, qb, qc, qd])

            # 4) Tiny ZZZ layer (per spin); MultiRZ implements exp(-i phi/2 ZZZ), so use 2*tau
            if self.include_zzz and len(self.triads) > 0:
                for (i, j, k) in self.triads:
                    tau_a = params[idx]
                    idx += 1
                    wa = self._alpha_wire(i)
                    wb = self._alpha_wire(j)
                    wc = self._alpha_wire(k)
                    qml.MultiRZ(theta=2.0 * tau_a, wires=[wa, wb, wc])
                    tau_b = params[idx]
                    idx += 1
                    wa = self._beta_wire(i)
                    wb = self._beta_wire(j)
                    wc = self._beta_wire(k)
                    qml.MultiRZ(theta=2.0 * tau_b, wires=[wa, wb, wc])

            # 5) On-site phase layer (per spin-orbital)
            for w in range(self.n_spin_orbitals):
                phi = params[idx]
                idx += 1
                qml.RZ(phi=phi, wires=w)

        # No measurements here; handled by the VQE driver
        return None
