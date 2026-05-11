from typing import cast, List, Tuple, Dict

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import numpy as np


class SHAREDPEXButterflyV12(BaseVQEAnsatz):
    """SHARED-PEX-Butterfly v1.2 ansatz.

    Structure per idea: tied (shared) paired-XY, paired-ZZ, pair-exchange (DoubleExcitation),
    tiny ZZZ, and per-orbital Z phases, preceded by a one-shot delocalizing booster
    (circulant distances / Givens / randomized XY). Parameters are organized to promote
    compiler fusion and stable optimization: base vectors are shared across layers and
    normalized on-the-fly; per-layer scales and low-rank coordinates modulate shared bases.

    Wires use interleaved spin ordering: pα -> 2*p, pβ -> 2*p+1.

    Args:
        device (BaseDevice): execution device wrapper.
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper (only getter methods used).
        layers_main (int, optional): number of main layers. Defaults to 3.
        periodic (bool, optional): periodic boundary over spatial orbitals. Defaults to False.
        max_main_distance (int, optional): max spatial distance in main edge sets. Defaults to 1.
        include_pairx (bool, optional): include pair-exchange layer. Defaults to True.
        include_zzz (bool, optional): include ZZZ triple layer. Defaults to True.
        booster_type (str, optional): one of {"circulant","givens","random_xy","none"}. Defaults to "circulant".
        c_max (int, optional): per-edge parity/routing proxy; limits circulant distance. Defaults to 8.
        max_circulant_distance (int | None, optional): override for circulant max distance. Defaults to None.
        randomized_alpha (float, optional): fraction of chords for randomized XY booster. Defaults to 0.25.
        seed (int, optional): RNG seed for randomized booster. Defaults to 11.
        r_xy (int, optional): low-rank feature dimension for XY modulation. Defaults to 2.
        r_zz (int, optional): low-rank feature dimension for ZZ modulation. Defaults to 1.
        r_pex (int, optional): low-rank feature dimension for PEX modulation. Defaults to 1.
        lambda_xy (float, optional): residual scaling for XY residuals. Defaults to 0.1.
        lambda_zz (float, optional): residual scaling for ZZ residuals. Defaults to 0.1.
        lambda_pex (float, optional): residual scaling for PEX residuals. Defaults to 0.1.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_main: int = 3,
        periodic: bool = False,
        max_main_distance: int = 1,
        include_pairx: bool = True,
        include_zzz: bool = True,
        booster_type: str = "circulant",
        c_max: int = 8,
        max_circulant_distance: int | None = None,
        randomized_alpha: float = 0.25,
        seed: int = 11,
        r_xy: int = 2,
        r_zz: int = 1,
        r_pex: int = 1,
        lambda_xy: float = 0.1,
        lambda_zz: float = 0.1,
        lambda_pex: float = 0.1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Counts (via getters only)
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        so_active = self.hamiltonian.get_active_spin_orbitals()
        so_total = self.hamiltonian.get_spin_orbitals()
        n_so = int(so_active if (so_active is not None and so_active > 0) else (so_total if (so_total is not None and so_total > 0) else self.n_qubits))
        self.n_spin_orbitals: int = max(1, min(self.n_qubits, n_so))
        self.n_spatial: int = max(1, self.n_spin_orbitals // 2)
        e_active = self.hamiltonian.get_active_electrons()
        e_total = self.hamiltonian.get_electrons()
        self.nelec: int = int(e_active if (e_active is not None and e_active > 0) else (e_total if (e_total is not None and e_total > 0) else 0))

        # Hyperparameters
        self.layers_main = int(max(0, layers_main))
        self.periodic = bool(periodic)
        self.max_main_distance = int(max(1, min(max_main_distance, max(1, self.n_spatial - 1)))) if self.n_spatial > 1 else 1
        self.include_pairx = bool(include_pairx)
        self.include_zzz = bool(include_zzz)
        self.booster_type = booster_type if booster_type in {"circulant", "givens", "random_xy", "none"} else "circulant"
        self.c_max = int(max(0, c_max))
        self.randomized_alpha = float(max(0.0, min(1.0, randomized_alpha)))
        self.seed = int(seed)
        self.r_xy = int(max(0, r_xy))
        self.r_zz = int(max(0, r_zz))
        self.r_pex = int(max(0, r_pex))
        self.lambda_xy = float(lambda_xy)
        self.lambda_zz = float(lambda_zz)
        self.lambda_pex = float(lambda_pex)

        # Spatial graph and collections
        self.distances_main: List[int] = list(range(1, self.max_main_distance + 1)) if self.n_spatial > 1 else []
        self.edges_by_d: Dict[int, List[Tuple[int, int]]] = {
            d: self._build_distance_edges(self.n_spatial, d, self.periodic) for d in self.distances_main
        }
        # Flattened main edges with distance index mapping
        self.edges_main: List[Tuple[int, int]] = []
        self.edge_to_didx: List[int] = []  # distance index into distances_main
        for di, d in enumerate(self.distances_main):
            es = self.edges_by_d[d]
            self.edges_main.extend(es)
            self.edge_to_didx.extend([di] * len(es))
        self.n_edges_main: int = len(self.edges_main)

        # Triads for ZZZ
        self.triads: List[Tuple[int, int, int]] = self._build_triads(self.n_spatial, self.periodic)

        # Booster configuration
        if self.booster_type == "circulant" and self.n_spatial > 1:
            if max_circulant_distance is not None:
                dmax = int(max(1, min(max_circulant_distance, self.n_spatial - (0 if self.periodic else 1))))
            else:
                dmax = int(max(1, min(self.n_spatial - (0 if self.periodic else 1), int(np.floor(self.c_max / 4.0 + 0.5)))))
            self.booster_distances: List[int] = list(range(1, dmax + 1))
        else:
            self.booster_distances = []

        # Randomized XY edges (deterministic selection)
        self.random_xy_edges: List[Tuple[int, int]] = []
        if self.booster_type == "random_xy" and self.n_spatial > 1:
            rng = np.random.RandomState(self.seed)
            all_edges = []
            dmax = self.max_main_distance if self.max_main_distance > 0 else 1
            for d in range(1, dmax + 1):
                all_edges.extend(self._build_distance_edges(self.n_spatial, d, self.periodic))
            all_edges = list(dict.fromkeys(all_edges))
            k_pick = max(0, int(np.ceil(self.randomized_alpha * self.n_spatial)))
            if k_pick > 0 and len(all_edges) > 0:
                idxs = rng.choice(len(all_edges), size=min(k_pick, len(all_edges)), replace=False)
                self.random_xy_edges = [all_edges[i] for i in idxs]

        # Low-rank feature matrices (fixed, geometry-based) for edges
        # Feature: f0 = cos(2π c/M), f1 = sin(2π c/M), where c=(p+q)/2
        self.features_xy = self._edge_features(self.edges_main, self.n_spatial, self.r_xy)
        self.features_zz = self._edge_features(self.edges_main, self.n_spatial, self.r_zz)
        self.features_pex = self._edge_features(self.edges_main, self.n_spatial, self.r_pex)

        # Parameter counting
        booster_params = 0
        if self.booster_type == "circulant":
            booster_params = len(self.booster_distances)
        elif self.booster_type in {"givens", "random_xy"}:
            booster_params = 1 if self.n_spatial > 1 else 0

        # Shared base vectors (XY, ZZ, PEX): one scalar per distance; ZZZ has a single shared base scalar
        n_base = 3 * len(self.distances_main) + (1 if (self.include_zzz and len(self.triads) > 0) else 0)

        # Global residuals (sparse under proximal L1 driver): per-edge for XY, ZZ, PEX
        n_residuals = 3 * self.n_edges_main

        # Per-layer parameters
        per_layer = (
            (1 + self.r_xy) +  # XY: scale + low-rank v
            (1 + self.r_zz) +  # ZZ
            ((1 + self.r_pex) if self.include_pairx else 0) +  # PEX
            (1 if self.include_zzz and len(self.triads) > 0 else 0) +  # ZZZ scale
            self.n_spatial  # tied per-orbital phases (shared across spins)
        )

        self.n_params = int(booster_params + n_base + n_residuals + self.layers_main * per_layer)

    # ---------------- helpers ----------------

    @staticmethod
    def _build_distance_edges(n_spatial: int, d: int, periodic: bool) -> List[Tuple[int, int]]:
        if n_spatial <= 1 or d <= 0:
            return []
        edges: List[Tuple[int, int]] = []
        for p in range(n_spatial):
            q = (p + d) % n_spatial
            if not periodic and (p + d) >= n_spatial:
                continue
            if p < q:
                edges.append((p, q))
        return edges

    @staticmethod
    def _build_triads(n_spatial: int, periodic: bool) -> List[Tuple[int, int, int]]:
        if n_spatial < 3:
            return []
        triads: List[Tuple[int, int, int]] = []
        for p in range(n_spatial):
            i = p
            j = (p + 1) % n_spatial
            k = (p + 2) % n_spatial
            if not periodic and (p + 2) >= n_spatial:
                continue
            triads.append((i, j, k))
        return triads

    @staticmethod
    def _alpha_wire(p: int) -> int:
        return 2 * p

    @staticmethod
    def _beta_wire(p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _edge_features(edges: List[Tuple[int, int]], n_spatial: int, r: int) -> np.ndarray:
        if r <= 0 or len(edges) == 0:
            return np.zeros((len(edges), 0), dtype=float)
        feats = np.zeros((len(edges), r), dtype=float)
        if n_spatial <= 0:
            return feats
        # Use harmonics of edge center index
        for ei, (p, q) in enumerate(edges):
            c = 0.5 * (p + q)
            angle = 2.0 * np.pi * (c / max(1, n_spatial))
            basis = [np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)]
            for k in range(r):
                feats[ei, k] = basis[k % len(basis)]
        return feats

    # ---------------- circuit ----------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        # HF reference (closed shell): occupy lowest nelec spin orbitals
        n_fill = int(max(0, min(self.nelec, self.n_spin_orbitals)))
        for w in range(n_fill):
            qml.PauliX(wires=w)

        idx = 0

        # Booster
        if self.booster_type == "circulant" and len(self.booster_distances) > 0 and self.n_spatial > 1:
            for d in self.booster_distances:
                kappa = params[idx]
                idx += 1
                # apply to all pairs at distance d for both spins
                edges_d = self._build_distance_edges(self.n_spatial, d, self.periodic)
                for (p, q) in edges_d:
                    qa = self._alpha_wire(p)
                    qb = self._alpha_wire(q)
                    qml.SingleExcitation(phi=kappa, wires=[qa, qb])
                    qa = self._beta_wire(p)
                    qb = self._beta_wire(q)
                    qml.SingleExcitation(phi=kappa, wires=[qa, qb])
        elif self.booster_type == "givens" and self.n_spatial > 1:
            kappa = params[idx]
            idx += 1
            steps = self.n_spatial if self.periodic else (self.n_spatial - 1)
            for p in range(steps):
                q = (p + 1) % self.n_spatial
                if not self.periodic and p + 1 >= self.n_spatial:
                    continue
                wa = self._alpha_wire(p)
                wb = self._beta_wire(p)
                wc = self._alpha_wire(q)
                wd = self._beta_wire(q)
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

        # Shared bases
        D = len(self.distances_main)
        # XY base vector (length D), normalized
        theta_xy_base = qml.numpy.array([params[idx + i] for i in range(D)]) if D > 0 else qml.numpy.array([])
        idx += D
        norm_xy = qml.numpy.sqrt(qml.numpy.sum(theta_xy_base ** 2)) + 1e-12 if D > 0 else 1.0
        theta_xy_hat = theta_xy_base / norm_xy if D > 0 else theta_xy_base
        # ZZ base
        theta_zz_base = qml.numpy.array([params[idx + i] for i in range(D)]) if D > 0 else qml.numpy.array([])
        idx += D
        norm_zz = qml.numpy.sqrt(qml.numpy.sum(theta_zz_base ** 2)) + 1e-12 if D > 0 else 1.0
        theta_zz_hat = theta_zz_base / norm_zz if D > 0 else theta_zz_base
        # PEX base
        theta_pex_base = qml.numpy.array([params[idx + i] for i in range(D)]) if D > 0 else qml.numpy.array([])
        idx += D
        norm_pex = qml.numpy.sqrt(qml.numpy.sum(theta_pex_base ** 2)) + 1e-12 if D > 0 else 1.0
        theta_pex_hat = theta_pex_base / norm_pex if D > 0 else theta_pex_base

        # ZZZ base scalar (shared)
        tau3_base = 0.0
        if self.include_zzz and len(self.triads) > 0:
            tau3_base = params[idx]
            idx += 1

        # Residuals (global)
        # Order matches self.edges_main
        delta_xy = [0.0] * self.n_edges_main
        delta_zz = [0.0] * self.n_edges_main
        delta_pex = [0.0] * self.n_edges_main
        for e in range(self.n_edges_main):
            delta_xy[e] = params[idx]
            idx += 1
        for e in range(self.n_edges_main):
            delta_zz[e] = params[idx]
            idx += 1
        for e in range(self.n_edges_main):
            delta_pex[e] = params[idx]
            idx += 1

        # Main layers
        for _ in range(self.layers_main):
            # Per-layer scales and low-rank vectors
            # XY
            s_xy = params[idx]
            idx += 1
            v_xy = [params[idx + k] for k in range(self.r_xy)] if self.r_xy > 0 else []
            idx += self.r_xy
            # ZZ
            s_zz = params[idx]
            idx += 1
            v_zz = [params[idx + k] for k in range(self.r_zz)] if self.r_zz > 0 else []
            idx += self.r_zz
            # PEX
            if self.include_pairx:
                s_pex = params[idx]
                idx += 1
                v_pex = [params[idx + k] for k in range(self.r_pex)] if self.r_pex > 0 else []
                idx += self.r_pex
            else:
                s_pex = 0.0
                v_pex = []
            # ZZZ scale
            if self.include_zzz and len(self.triads) > 0:
                s_zzz = params[idx]
                idx += 1
            else:
                s_zzz = 0.0

            # Paired XY layer
            for ei, (p, q) in enumerate(self.edges_main):
                didx = self.edge_to_didx[ei] if len(self.edge_to_didx) > 0 else 0
                base = theta_xy_hat[didx] if D > 0 else 0.0
                mod = s_xy
                if self.r_xy > 0:
                    # dot(features_xy[ei], v_xy)
                    acc = 0.0
                    for k in range(self.r_xy):
                        acc = acc + self.features_xy[ei, k] * v_xy[k]
                    mod = mod + acc
                angle = mod * base + self.lambda_xy * delta_xy[ei]
                qa = self._alpha_wire(p)
                qb = self._alpha_wire(q)
                qml.SingleExcitation(phi=angle, wires=[qa, qb])
                qa = self._beta_wire(p)
                qb = self._beta_wire(q)
                qml.SingleExcitation(phi=angle, wires=[qa, qb])

            # Paired ZZ layer
            for ei, (p, q) in enumerate(self.edges_main):
                didx = self.edge_to_didx[ei] if len(self.edge_to_didx) > 0 else 0
                base = theta_zz_hat[didx] if D > 0 else 0.0
                mod = s_zz
                if self.r_zz > 0:
                    acc = 0.0
                    for k in range(self.r_zz):
                        acc = acc + self.features_zz[ei, k] * v_zz[k]
                    mod = mod + acc
                angle = mod * base + self.lambda_zz * delta_zz[ei]
                qa = self._alpha_wire(p)
                qb = self._alpha_wire(q)
                # ZZ via PauliRot for broad device support
                qml.PauliRot(theta=angle, pauli_word="ZZ", wires=[qa, qb])
                qa = self._beta_wire(p)
                qb = self._beta_wire(q)
                qml.PauliRot(theta=angle, pauli_word="ZZ", wires=[qa, qb])

            # Pair-exchange (DoubleExcitation)
            if self.include_pairx:
                for ei, (p, q) in enumerate(self.edges_main):
                    didx = self.edge_to_didx[ei] if len(self.edge_to_didx) > 0 else 0
                    base = theta_pex_hat[didx] if D > 0 else 0.0
                    mod = s_pex
                    if self.r_pex > 0:
                        acc = 0.0
                        for k in range(self.r_pex):
                            acc = acc + self.features_pex[ei, k] * v_pex[k]
                        mod = mod + acc
                    angle = mod * base + self.lambda_pex * delta_pex[ei]
                    qa = self._alpha_wire(p)
                    qb = self._beta_wire(p)
                    qc = self._alpha_wire(q)
                    qd = self._beta_wire(q)
                    qml.DoubleExcitation(phi=angle, wires=[qa, qb, qc, qd])

            # Tiny ZZZ layer (tied)
            if self.include_zzz and len(self.triads) > 0:
                tau = s_zzz * tau3_base
                for (i, j, k) in self.triads:
                    wa = self._alpha_wire(i)
                    wb = self._alpha_wire(j)
                    wc = self._alpha_wire(k)
                    qml.PauliRot(theta=tau, pauli_word="ZZZ", wires=[wa, wb, wc])
                    wa = self._beta_wire(i)
                    wb = self._beta_wire(j)
                    wc = self._beta_wire(k)
                    qml.PauliRot(theta=tau, pauli_word="ZZZ", wires=[wa, wb, wc])

            # Per-orbital Z phases (tied α/β)
            for p in range(self.n_spatial):
                phi = params[idx]
                idx += 1
                qa = self._alpha_wire(p)
                qb = self._beta_wire(p)
                qml.RZ(phi=phi, wires=qa)
                qml.RZ(phi=phi, wires=qb)

        return None
