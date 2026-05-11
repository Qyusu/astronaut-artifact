from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ProtectedBackboneDFGeminalBrickworkSandwichAnsatz(BaseVQEAnsatz):
    """Protected-Backbone + Fixed-NO Preface + Shared-λ Double DF Global ZZ + r=2 Geminals+Mixer +
    Split Rings + Brickwork d=1–4 + Single Dyadic + Dual-Matching Sandwich Core (Final)

    This ansatz is number-of-qubits independent and follows the provided design at a high level,
    using symmetry-preserving excitations, diagonal ZZ correlators, geminal channels, ring tilings,
    brickwork entanglers, and a dual-matching sandwich.

    Defaults use near-identity angles and compact structures aimed at stable trainability and
    good initial accuracy. Natural-orbital (NO) preface is included (identity by default) and can
    be supplied via a unitary matrix.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        T: Optional[int] = None,  # DF rank (number of shared λ parameters, placed twice)
        d_brickwork: Optional[int] = None,  # brickwork max distance depth (1..4)
        ring: bool = True,  # use ring couplings by default
        use_no_preface: bool = True,  # apply a fixed natural-orbital basis rotation preface
        no_matrix: Optional["qml.numpy.ndarray"] = None,  # unitary for NO preface; identity if None
        epsilon_stir: float = 0.02,  # small fixed stir to avoid near-commutation
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        n = self.n_qubits

        # Basic wire set
        self.wires: List[int] = list(range(n))

        # HF reference state preparation (fill first Ne spin-orbitals)
        n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, min(n_elec, n))
        hf = [1] * n_elec + [0] * (n - n_elec)
        self.hf_state = qml.numpy.array(hf, dtype=int)

        # Natural-orbital preface unitary (fixed); default to identity
        self.use_no_preface = bool(use_no_preface)
        if no_matrix is None:
            self.no_matrix = qml.numpy.eye(n) if n > 0 else None
        else:
            self.no_matrix = no_matrix

        # Hyperparameters
        self.ring = bool(ring)
        self.epsilon_stir = float(epsilon_stir)

        # DF rank selection default: small T in {2,3}; cap at 5
        if T is None:
            # heuristic: more qubits allow slightly higher T, but keep small
            T_sel = 2 if n <= 6 else 3
            T = min(max(1, T_sel), 5)
        self.T = int(T)

        # Brickwork depth default 1..4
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

        # Precompute edge/pair structures
        def ring_edges_fn() -> List[Tuple[int, int]]:
            if n < 2:
                return []
            if self.ring:
                return [(i, (i + 1) % n) for i in range(n)]
            else:
                return [(i, i + 1) for i in range(n - 1)]

        def chain_edges_fn() -> List[Tuple[int, int]]:
            if n < 2:
                return []
            return [(i, i + 1) for i in range(n - 1)]

        def matching_pairs(offset: int) -> List[Tuple[int, int]]:
            if n < 2:
                return []
            pairs = []
            if self.ring:
                # disjoint pairs with wrap-around, parity shifted by offset
                for i in range(offset, n - 1 + offset, 2):
                    a = i % n
                    b = (i + 1) % n
                    if a != b and (a, b) not in pairs and (b, a) not in pairs:
                        pairs.append((a, b))
            else:
                for i in range(offset, n - 1, 2):
                    pairs.append((i, i + 1))
            return pairs

        def dyadic_pairs_fn() -> List[Tuple[int, int]]:
            if n < 2:
                return []
            half = n // 2
            pairs = []
            for i in range(half):
                j = i + half
                if j < n:
                    pairs.append((i, j))
            return pairs

        def brick_layers_fn() -> List[List[Tuple[int, int]]]:
            layers: List[List[Tuple[int, int]]] = []
            if n < 2:
                return layers
            for dist in range(1, self.d_brickwork + 1):
                seen = set()
                layer_pairs: List[Tuple[int, int]] = []
                # two parity offsets to avoid edge conflicts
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
                        layer_pairs.append((i, j))
                layers.append(layer_pairs)
            return layers

        self.ring_edges: List[Tuple[int, int]] = ring_edges_fn()
        self.chain_edges: List[Tuple[int, int]] = chain_edges_fn()  # for protected MST backbone
        self.m1_pairs: List[Tuple[int, int]] = matching_pairs(0)
        self.m2_pairs: List[Tuple[int, int]] = matching_pairs(1)
        self.dyadic_pairs: List[Tuple[int, int]] = dyadic_pairs_fn()
        self.brick_layers: List[List[Tuple[int, int]]] = brick_layers_fn()

        # L1 edges (degree-capped): use ring edges by default (O(N))
        self.l1_edges: List[Tuple[int, int]] = list(self.ring_edges)

        # DF f-vectors (fixed, normalized) — simple spectral proxies
        self.f_vectors = []  # shape: (T, n)
        if n > 0:
            # mode 0: uniform
            v0 = qml.numpy.ones((n,))
            v0 = v0 / qml.numpy.linalg.norm(v0)
            self.f_vectors.append(v0)
            # subsequent modes: low-frequency cosine/sine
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
        else:
            self.f_vectors = []

        # Protected backbone uses a minimal spanning chain (chain_edges)
        self.backbone_edges: List[Tuple[int, int]] = list(self.chain_edges)

        # Parameter bookkeeping (trainable params only)
        n_backbone = 2  # Theta0, Lambda0
        n_premix = 2  # chi1, chi2
        n_L1 = 2 * len(self.l1_edges)  # per-edge theta_e, lambda_e
        n_df = self.T  # shared lambdas
        n_dyad = 1  # vartheta_long
        n_brick = self.d_brickwork  # one shared angle per brickwork distance layer
        n_pd_stir = 2  # eta1, eta2
        n_geminal = 2  # kappa1, kappa2
        n_gmix = 1  # rho
        n_ring = 2  # zetaA, zetaB
        n_sandwich = 6  # (alpha1,beta,alpha2) for M1 and (alpha1b,betab,alpha2b) for M2

        self.n_params = (
            n_backbone
            + n_premix
            + n_L1
            + n_df
            + n_dyad
            + n_brick
            + n_df  # reused λ's but counted once; here we count only once
            + n_pd_stir
            + n_geminal
            + n_gmix
            + n_ring
            + n_sandwich
        )

    def _apply_df_block(self, lambdas: List[float]) -> None:
        """Apply shared-λ double DF global squared-Z correlator (diagonal ZZ expansion).
        For each t, apply exp(-i λ_t (Σ_p f_p^{(t)} Z_p)^2 / 2) up to a global phase by ZZ terms only.
        Implemented via IsingZZ with angles φ = 2 λ_t f_p f_q.
        """
        n = self.n_qubits
        if n < 2 or len(lambdas) == 0:
            return
        for t, lam in enumerate(lambdas):
            f = self.f_vectors[t] if t < len(self.f_vectors) else qml.numpy.ones((n,))
            # optional small exchange stirs around DF
            for (i, j) in self.m1_pairs:
                qml.SingleExcitation(phi=self.epsilon_stir, wires=[i, j])
            for p in range(n):
                for q in range(p + 1, n):
                    coeff = 2.0 * lam * f[p] * f[q]
                    qml.IsingZZ(phi=coeff, wires=[p, q])
            for (i, j) in self.m2_pairs:
                qml.SingleExcitation(phi=self.epsilon_stir, wires=[i, j])

    def _apply_dual_matching_sandwich(
        self,
        m1_params: Tuple[float, float, float],
        m2_params: Tuple[float, float, float],
    ) -> None:
        """Apply dual-matching asymmetric G–J–G sandwiches over M1 and M2 disjoint pairings."""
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
        """Define the ansatz circuit following the specified architecture.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        n = self.n_qubits
        wires = self.wires
        idx = 0

        # Prepare HF reference |HF>
        if n > 0:
            qml.BasisState(state=self.hf_state, wires=wires)

        # Fixed NO preface (non-trainable); defaults to identity
        if self.use_no_preface and n >= 2 and self.no_matrix is not None:
            qml.BasisRotation(wires=wires, unitary_matrix=self.no_matrix, check=False)

        # Protected backbone (shared angles on MST backbone edges)
        if n >= 2:
            theta0 = params[idx]; idx += 1
            lambda0 = params[idx]; idx += 1
            for (i, j) in self.backbone_edges:
                qml.SingleExcitation(phi=theta0, wires=[i, j])
            for (i, j) in self.backbone_edges:
                qml.IsingZZ(phi=lambda0, wires=[i, j])
        else:
            # still advance indices consistently if n<2
            theta0 = params[idx]; idx += 1
            lambda0 = params[idx]; idx += 1

        # Minimal Gaussian pre-mix (local rotations)
        if n > 0:
            chi1 = params[idx]; idx += 1
            chi2 = params[idx]; idx += 1
            for w in wires:
                qml.RY(phi=chi1, wires=w)
                qml.RZ(phi=chi2, wires=w)
        else:
            chi1 = params[idx]; idx += 1
            chi2 = params[idx]; idx += 1

        # Entrance L1: untied Givens (SingleExcitation) + Jastrow (ZZ) per retained edge with micro-stirs
        for (i, j) in self.l1_edges:
            qml.IsingXX(phi=self.epsilon_stir, wires=[i, j])
            theta_e = params[idx]; idx += 1
            qml.SingleExcitation(phi=theta_e, wires=[i, j])
            lambda_e = params[idx]; idx += 1
            qml.IsingZZ(phi=lambda_e, wires=[i, j])

        # Shared-λ DF global ZZ correlator #1 (diagonal, commuting)
        lambdas: List[float] = []
        for _ in range(self.T):
            lambdas.append(params[idx]); idx += 1
        self._apply_df_block(lambdas=lambdas)

        # Single dyadic pass (long-range pairing i with i+floor(n/2))
        if len(self.dyadic_pairs) > 0:
            vartheta_long = params[idx]; idx += 1
            for (i, j) in self.dyadic_pairs:
                qml.IsingXY(phi=vartheta_long, wires=[i, j])
        else:
            vartheta_long = params[idx]; idx += 1

        # Brickwork distance-banded entanglers (d=1..d_brickwork)
        for d, layer_pairs in enumerate(self.brick_layers, start=1):
            vartheta_d = params[idx]; idx += 1
            for (i, j) in layer_pairs:
                qml.IsingXX(phi=vartheta_d, wires=[i, j])

        # Shared-λ DF global ZZ correlator #2 (reuse same λ's)
        self._apply_df_block(lambdas=lambdas)

        # Pair-density stir (global local Z field + nearest-neighbor ZZ)
        if n > 0:
            eta1 = params[idx]; idx += 1
            eta2 = params[idx]; idx += 1
            for w in wires:
                qml.RZ(phi=eta1, wires=w)
            for (i, j) in self.ring_edges:
                qml.IsingZZ(phi=eta2, wires=[i, j])
        else:
            eta1 = params[idx]; idx += 1
            eta2 = params[idx]; idx += 1

        # r=2 Geminal channels (compact)
        kappa1 = params[idx]; idx += 1
        kappa2 = params[idx]; idx += 1
        # Construct up to two geminal 4-wire groups if possible
        if n >= 4:
            half = n // 2
            occ = list(range(min(half, n)))
            virt = list(range(half, n))
            # geminal 1
            if len(occ) >= 2 and len(virt) >= 2:
                r1, r2 = occ[0], occ[1]
                p1, p2 = virt[0], virt[1]
                qml.DoubleExcitation(phi=kappa1, wires=[r1, r2, p1, p2])
            # geminal 2 (next available if any)
            if len(occ) >= 2 and len(virt) >= 2 and n >= 6:
                r1b, r2b = occ[-1], occ[-2]
                p1b, p2b = virt[-1], virt[-2]
                if len({r1b, r2b, p1b, p2b}) == 4:
                    qml.DoubleExcitation(phi=kappa2, wires=[r1b, r2b, p1b, p2b])
            else:
                # fallback: use SingleExcitation across dyadic pairs
                for (i, j) in self.dyadic_pairs:
                    qml.SingleExcitation(phi=0.5 * kappa2, wires=[i, j])
        else:
            # too small; gentle local mixing as fallback
            for (i, j) in self.m1_pairs:
                qml.SingleExcitation(phi=0.5 * kappa1, wires=[i, j])

        # Geminal-mode mixer (ρ) across dyadic pairs
        rho = params[idx]; idx += 1
        for (i, j) in self.dyadic_pairs:
            qml.IsingXY(phi=rho, wires=[i, j])

        # Split rings (even/odd tilings) using shared angles ζA, ζB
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

        # Bridges (small fixed stirs to couple structures)
        for (i, j) in self.ring_edges:
            qml.IsingXY(phi=self.epsilon_stir, wires=[i, j])
