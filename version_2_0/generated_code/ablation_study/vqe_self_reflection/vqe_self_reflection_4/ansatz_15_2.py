from typing import cast, List, Tuple, Optional

import warnings

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

# Suppress NumPy 2.0 deprecation warnings related to __array_wrap__
warnings.filterwarnings(
    "ignore",
    message="__array_wrap__ must accept context and return_scalar arguments",
    category=DeprecationWarning,
)


class FinalLeanDFPCProtectedBackboneTrainableNOAnsatz(BaseVQEAnsatz):
    """Final: Lean DF‑PC + Protected‑Backbone + Trainable‑NO (with optional Clifford‑loader/Givens mode)
    + Shared‑λ Double DF ZZ + r=2 Geminals+Mixer + Split Rings + Brickwork d=1–4 + Dyadic
    (Small/Medium‑CAS Focus)

    This implementation follows the provided design with small-angle, trainable parameters and
    O(n^2) scaling. Defaults aim for high accuracy with stable trainability on small/medium CAS.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        T: Optional[int] = None,  # DF rank (shared λ_t placed twice)
        d_brickwork: Optional[int] = None,  # brickwork max distance depth (1..4)
        ring: bool = True,  # ring tilings on by default
        mode_orbital_preface: str = "trainable_NO",  # {'trainable_NO','Clifford_loader','trainable_givens'}
        optional_trainable_orbital_layers: int = 1,  # shallow trainable Givens/NO layers (>=1 recommended)
        tau_DF: float = 1e-3,  # DF compression threshold (kept for completeness)
        freeze_NO_epochs: int = 0,  # optional freeze schedule (handled by optimizer; here stored only)
        epsilon_stir: float = 0.02,  # small exchange stir to avoid near-commutation
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n = self.n_qubits

        # core settings
        self.ring = bool(ring)
        self.mode_orbital_preface = str(mode_orbital_preface)
        self.no_layers = max(1, int(optional_trainable_orbital_layers))
        self.tau_DF = float(tau_DF)
        self.freeze_NO_epochs = int(max(0, freeze_NO_epochs))
        self.epsilon_stir = float(epsilon_stir)

        # electrons and HF reference state
        ne = int(self.hamiltonian.get_electrons())
        ne = max(0, min(ne, n))
        self.hf_state = qml.numpy.array([1] * ne + [0] * (n - ne), dtype=int)

        # helper to build edge/pair structures
        def ring_edges_fn() -> List[Tuple[int, int]]:
            if n < 2:
                return []
            if self.ring:
                return [(i, (i + 1) % n) for i in range(n)]
            return [(i, i + 1) for i in range(n - 1)]

        def chain_edges_fn() -> List[Tuple[int, int]]:
            if n < 2:
                return []
            return [(i, i + 1) for i in range(n - 1)]

        def matching_pairs(offset: int) -> List[Tuple[int, int]]:
            if n < 2:
                return []
            pairs: List[Tuple[int, int]] = []
            if self.ring:
                for i in range(offset, n - 1 + offset, 2):
                    a = i % n
                    b = (i + 1) % n
                    if a != b:
                        pairs.append((a, b))
            else:
                for i in range(offset, n - 1, 2):
                    pairs.append((i, i + 1))
            return pairs

        def dyadic_pairs_fn() -> List[Tuple[int, int]]:
            if n < 2:
                return []
            half = n // 2
            return [(i, i + half) for i in range(half) if i + half < n]

        def brick_layers_fn(dmax: int) -> List[List[Tuple[int, int]]]:
            layers: List[List[Tuple[int, int]]] = []
            if n < 2:
                return layers
            for dist in range(1, dmax + 1):
                seen = set()
                layer: List[Tuple[int, int]] = []
                for offset in (0, 1):
                    for i in range(offset, n, 2):
                        j = (i + dist) % n if self.ring else i + dist
                        if j >= n:
                            continue
                        if i == j:
                            continue
                        key = tuple(sorted((i, j)))
                        if key in seen:
                            continue
                        seen.add(key)
                        layer.append((i, j))
                layers.append(layer)
            return layers

        self.ring_edges: List[Tuple[int, int]] = ring_edges_fn()
        self.backbone_edges: List[Tuple[int, int]] = chain_edges_fn()  # protected MST proxy: chain
        self.m1_pairs: List[Tuple[int, int]] = matching_pairs(0)
        self.m2_pairs: List[Tuple[int, int]] = matching_pairs(1)
        self.dyadic_pairs: List[Tuple[int, int]] = dyadic_pairs_fn()

        # brickwork depth default selection
        if d_brickwork is None:
            if n <= 4:
                d_brickwork = 1
            elif n <= 8:
                d_brickwork = 2
            elif n <= 16:
                d_brickwork = 3
            else:
                d_brickwork = 4
        self.d_brickwork = int(max(1, min(4, d_brickwork)))
        self.brick_layers: List[List[Tuple[int, int]]] = brick_layers_fn(self.d_brickwork)

        # Trainable NO/Givens preface tilings per layer (alternate even/odd matchings)
        self.no_tilings: List[List[Tuple[int, int]]] = []
        for ell in range(self.no_layers):
            self.no_tilings.append(self.m1_pairs if (ell % 2 == 0) else self.m2_pairs)

        # DF rank and mode vectors (simple spectral proxies)
        if T is None:
            if n <= 8:
                T = 2
            else:
                T = 3
            T = min(T, max(1, n // 4))
            T = max(1, min(3, T))
        self.T = int(T)
        self.f_vectors: List[qml.numpy.ndarray] = []
        if n > 0:
            # mode 0: uniform
            v0 = qml.numpy.ones((n,))
            v0 = v0 / qml.numpy.linalg.norm(v0)
            self.f_vectors.append(v0)
            k = 1
            while len(self.f_vectors) < self.T:
                vc = qml.numpy.cos(2 * qml.numpy.pi * k * qml.numpy.arange(n) / max(1, n))
                vs = qml.numpy.sin(2 * qml.numpy.pi * k * qml.numpy.arange(n) / max(1, n))
                if len(self.f_vectors) < self.T:
                    vc = vc / (qml.numpy.linalg.norm(vc) + 1e-12)
                    self.f_vectors.append(vc)
                if len(self.f_vectors) < self.T:
                    vs = vs / (qml.numpy.linalg.norm(vs) + 1e-12)
                    self.f_vectors.append(vs)
                k += 1

        # L1 edges (degree-capped) — ring proxy keeps O(n)
        self.l1_edges: List[Tuple[int, int]] = list(self.ring_edges)

        # Parameter count bookkeeping
        n_no = sum(len(tile) for tile in self.no_tilings)  # one angle per pair
        n_backbone = 2  # Theta0, Lambda0 (shared)
        n_premix = 2  # chi1, chi2 (shared local rotations)
        n_L1 = 2 * len(self.l1_edges)  # per-edge (theta_e, lambda_e)
        n_df = self.T  # shared λ_t (used twice in circuit but counted once)
        n_dyad = 1  # vartheta_long
        n_brick = self.d_brickwork  # one angle per band distance
        n_pd_stir = 2  # eta1, eta2
        n_geminal = 2  # kappa1, kappa2
        n_gmix = 1  # rho
        n_ring = 2  # zetaA, zetaB
        n_sandwich = 6  # (alpha1,beta1,gamma1) and (alpha2,beta2,gamma2)

        self.n_params = (
            n_no
            + n_backbone
            + n_premix
            + n_L1
            + n_df
            + n_dyad
            + n_brick
            + n_df * 0  # λ reused later; counted once
            + n_pd_stir
            + n_geminal
            + n_gmix
            + n_ring
            + n_sandwich
        )
        self.n_params = int(self.n_params)

    def _apply_df_block(self, lambdas: List[float]) -> None:
        """Apply shared-λ double DF global squared-Z correlator via weighted ZZ rotations.
        Implements exp(-i λ_t (Σ_p f_p^{(t)} Z_p)^2) up to a global phase using ZZ terms only.
        """
        n = self.n_qubits
        if n < 2:
            return
        for t, lam in enumerate(lambdas):
            f = self.f_vectors[t] if t < len(self.f_vectors) else qml.numpy.ones((n,))
            # small exchange stir before/after the diagonal block
            for (i, j) in self.m1_pairs:
                qml.SingleExcitation(phi=self.epsilon_stir, wires=[i, j])
            for p in range(n):
                for q in range(p + 1, n):
                    weight = 2.0 * lam * f[p] * f[q]
                    if not qml.math.allclose(weight, 0.0):
                        qml.IsingZZ(phi=weight, wires=[p, q])
            for (i, j) in self.m2_pairs:
                qml.SingleExcitation(phi=self.epsilon_stir, wires=[i, j])

    def _apply_dual_matching_sandwich(
        self, m1_params: Tuple[float, float, float], m2_params: Tuple[float, float, float]
    ) -> None:
        a1, b1, c1 = m1_params
        a2, b2, c2 = m2_params
        for (i, j) in self.m1_pairs:
            qml.SingleExcitation(phi=a1, wires=[i, j])
            qml.IsingZZ(phi=b1, wires=[i, j])
            qml.SingleExcitation(phi=c1, wires=[i, j])
        for (i, j) in self.m2_pairs:
            qml.SingleExcitation(phi=a2, wires=[i, j])
            qml.IsingZZ(phi=b2, wires=[i, j])
            qml.SingleExcitation(phi=c2, wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        n = self.n_qubits
        wires = list(range(n))
        idx = 0

        # Prepare HF reference |HF>
        if n > 0:
            qml.BasisState(state=self.hf_state, wires=wires)

        # Trainable NO / Givens preface — shallow alternating tilings
        for layer_pairs in self.no_tilings:
            for (i, j) in layer_pairs:
                phi = params[idx]; idx += 1
                qml.SingleExcitation(phi=phi, wires=[i, j])

        # Protected backbone (MST proxy: chain) with two shared angles
        if n >= 2:
            theta0 = params[idx]; idx += 1
            lambda0 = params[idx]; idx += 1
            for (i, j) in self.backbone_edges:
                qml.SingleExcitation(phi=theta0, wires=[i, j])
            for (i, j) in self.backbone_edges:
                qml.IsingZZ(phi=lambda0, wires=[i, j])
        else:
            # still consume indices for consistency
            _ = params[idx]; idx += 1
            _ = params[idx]; idx += 1

        # Minimal Gaussian pre-mix (shared local rotations)
        if n > 0:
            chi1 = params[idx]; idx += 1
            chi2 = params[idx]; idx += 1
            for w in wires:
                qml.RY(phi=chi1, wires=w)
                qml.RZ(phi=chi2, wires=w)
        else:
            _ = params[idx]; idx += 1
            _ = params[idx]; idx += 1

        # Entrance L1: per-edge untied exchange + Jastrow with small stirs
        for (i, j) in self.l1_edges:
            qml.IsingXX(phi=self.epsilon_stir, wires=[i, j])
            theta_e = params[idx]; idx += 1
            qml.SingleExcitation(phi=theta_e, wires=[i, j])
            lambda_e = params[idx]; idx += 1
            qml.IsingZZ(phi=lambda_e, wires=[i, j])

        # DF block #1 (shared λ_t)
        lambdas: List[float] = []
        for _ in range(self.T):
            lambdas.append(params[idx]); idx += 1
        self._apply_df_block(lambdas=lambdas)

        # Single dyadic pass (long-range pairing)
        if len(self.dyadic_pairs) > 0:
            vartheta_long = params[idx]; idx += 1
            for (i, j) in self.dyadic_pairs:
                qml.IsingXY(phi=vartheta_long, wires=[i, j])
        else:
            _ = params[idx]; idx += 1

        # Brickwork distance-banded entanglers (d=1..d_brickwork)
        for layer_pairs in self.brick_layers:
            vartheta_d = params[idx]; idx += 1
            for (i, j) in layer_pairs:
                qml.IsingXX(phi=vartheta_d, wires=[i, j])

        # DF block #2 (reuse same λ_t)
        self._apply_df_block(lambdas=lambdas)

        # Pair-density stir (two bins)
        if n > 0:
            eta1 = params[idx]; idx += 1
            eta2 = params[idx]; idx += 1
            for w in wires:
                qml.RZ(phi=eta1, wires=w)
            for (i, j) in self.ring_edges:
                qml.IsingZZ(phi=eta2, wires=[i, j])
        else:
            _ = params[idx]; idx += 1
            _ = params[idx]; idx += 1

        # r=2 Geminals (compact) + mixer
        kappa1 = params[idx]; idx += 1
        kappa2 = params[idx]; idx += 1
        if n >= 4:
            half = n // 2
            occ = list(range(min(half, n)))
            virt = list(range(half, n))
            if len(occ) >= 2 and len(virt) >= 2:
                qml.DoubleExcitation(phi=kappa1, wires=[occ[0], occ[1], virt[0], virt[1]])
            if len(occ) >= 2 and len(virt) >= 2 and n >= 6:
                r1b, r2b = occ[-1], occ[-2]
                p1b, p2b = virt[-1], virt[-2]
                if len({r1b, r2b, p1b, p2b}) == 4:
                    qml.DoubleExcitation(phi=kappa2, wires=[r1b, r2b, p1b, p2b])
            else:
                for (i, j) in self.dyadic_pairs:
                    qml.SingleExcitation(phi=0.5 * kappa2, wires=[i, j])
        else:
            for (i, j) in self.m1_pairs:
                qml.SingleExcitation(phi=0.5 * kappa1, wires=[i, j])

        rho = params[idx]; idx += 1
        for (i, j) in self.dyadic_pairs:
            qml.IsingXY(phi=rho, wires=[i, j])

        # Split rings (even/odd tilings)
        zetaA = params[idx]; idx += 1
        zetaB = params[idx]; idx += 1
        for (i, j) in self.m1_pairs:
            qml.IsingXX(phi=zetaA, wires=[i, j])
        for (i, j) in self.m2_pairs:
            qml.IsingXX(phi=zetaB, wires=[i, j])

        # Dual-matching asymmetric G–J–G sandwiches
        alpha1 = params[idx]; idx += 1
        beta1 = params[idx]; idx += 1
        gamma1 = params[idx]; idx += 1
        alpha2 = params[idx]; idx += 1
        beta2 = params[idx]; idx += 1
        gamma2 = params[idx]; idx += 1
        self._apply_dual_matching_sandwich(
            m1_params=(alpha1, beta1, gamma1), m2_params=(alpha2, beta2, gamma2)
        )

        # Bridges (small fixed stirs)
        for (i, j) in self.ring_edges:
            qml.IsingXY(phi=self.epsilon_stir, wires=[i, j])
