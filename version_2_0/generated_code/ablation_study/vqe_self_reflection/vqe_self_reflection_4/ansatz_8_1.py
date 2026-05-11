from typing import Optional, List, Tuple, cast
import math

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DualMatchingSandwichLRGeminalRank3ZZBrickworkRingRefinedV2(BaseVQEAnsatz):
    """Dual-Matching Sandwich Core + Low-Rank Geminal (r<=2) + Rank-3 Global Density ZZ +
    Brickwork d=1..4 + Sparse Ring-Exchange (disjoint) — Refined v2.

    Size-agnostic constant-depth motifs with shared angles per sweep.

    Hyperparameters are set to robust defaults; parameters to be optimized are provided via `params`.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        d_bw: int = 3,
        L_dualSand: Optional[int] = None,
        r_gem: int = 1,
        include_ring: bool = True,
        share_angles: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Resolve device wires to avoid mismatches with the underlying device
        # Prefer device.wires if available; otherwise fall back to a contiguous range
        dev_wires = None
        try:
            # Case: self.device is a PennyLane Device
            dev_wires = list(self.device.wires)  # type: ignore[attr-defined]
        except Exception:
            try:
                # Case: wrapper exposing the underlying qml device as `device`
                dev_wires = list(self.device.device.wires)  # type: ignore[attr-defined]
            except Exception:
                dev_wires = None
        if dev_wires is None:
            dev_wires = list(range(self.n_qubits))
        # Align class qubit count to the available device wires to prevent out-of-range indices
        if len(dev_wires) < self.n_qubits:
            self.n_qubits = len(dev_wires)
        self._wires: List = list(dev_wires[: self.n_qubits])

        # Basic derived quantities
        self.n_so = self.hamiltonian.get_spin_orbitals()
        self.n_e = self.hamiltonian.get_electrons()
        self.n_spatial = max(1, self.n_so // 2)
        # Cap spatial orbitals so that 2*n_spatial does not exceed available wires
        self.n_spatial = min(self.n_spatial, self.n_qubits // 2)
        self.n_occ_spatial = min(self.n_spatial, (self.n_e + 1) // 2)  # robust even/odd

        # Defaults per idea
        self.d_bw = max(0, min(d_bw, 4))
        if L_dualSand is None:
            self.L_dualSand = min(3, max(0, math.ceil(0.12 * self.n_spatial)))
        else:
            self.L_dualSand = max(0, L_dualSand)
        self.r_gem = max(0, min(2, r_gem))
        self.include_ring = bool(include_ring)
        self.share_angles = bool(share_angles)

        # Precompute HF reference bitstring in interleaved spin ordering [a0,b0,a1,b1,...]
        self.hf_state = self._build_hf_state()

        # Rank-3 global density vectors v^(t) over spatial orbitals (normalized)
        self.vectors_rank3 = self._build_rank3_vectors()

        # Compute parameter count with guards for small systems
        self.n_params = 0
        m = self.n_spatial

        # Minimal Givens U_G^{min}: two shared angles if m>=2
        if m >= 2:
            self.n_params += 2
        # U_{L1_full}: three shared parameters if m>=2
        if m >= 2:
            self.n_params += 3
        # Brickwork distance sweeps (two per k) if m>=2
        if m >= 2:
            d_eff = min(self.d_bw, max(0, m - 1))
            self._d_eff = d_eff
            self.n_params += 2 * d_eff
        else:
            self._d_eff = 0
        # Rank-3: three scalars always
        self.n_params += 3
        # Geminal r<=2 (available if at least one occ and one virt exist)
        if self.n_occ_spatial >= 1 and (m - self.n_occ_spatial) >= 1:
            self.n_params += self.r_gem
        else:
            self.r_gem = 0
        # Sparse disjoint ring exchange: one shared angle if at least 4 spatial orbitals
        if self.include_ring and m >= 4:
            self.n_params += 1
            self._use_ring = True
        else:
            self._use_ring = False
        # Dual-matching sandwich layers: three shared params per layer if m>=2
        if m >= 2 and self.L_dualSand > 0:
            self.n_params += 3 * self.L_dualSand
        else:
            self.L_dualSand = 0

    def _label(self, i: int):
        # Map an integer wire index to the actual device wire label
        return self._wires[i]

    def _build_hf_state(self) -> List[int]:
        # Interleaved spin: fill lowest spatial orbitals with up to 2 electrons each
        bits = [0] * self.n_qubits
        e_left = self.n_e
        for p in range(self.n_spatial):
            if e_left <= 0:
                break
            # alpha
            bits[2 * p] = 1
            e_left -= 1
            if e_left <= 0:
                break
            # beta
            bits[2 * p + 1] = 1
            e_left -= 1
        return bits

    def _norm(self, vec: List[float]) -> List[float]:
        s = math.sqrt(sum(x * x for x in vec)) if vec else 1.0
        if s == 0:
            return vec
        return [x / s for x in vec]

    def _build_rank3_vectors(self) -> List[List[float]]:
        m = self.n_spatial
        if m <= 0:
            return [[1.0], [1.0], [1.0]]
        # v^(0): uniform
        v0 = self._norm([1.0] * m)
        # v^(1): alternating along chain
        v1 = self._norm([1.0 if (i % 2 == 0) else -1.0 for i in range(m)])
        # v^(2): occupancy-informed (+1 for occupied; -1 for virtual)
        v2 = [1.0 if i < self.n_occ_spatial else -1.0 for i in range(m)]
        v2 = self._norm(v2)
        return [v0, v1, v2]

    # Edge constructors on spatial orbitals (0..m-1)
    def _edges_even(self, m: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(0, m - 1, 2)]

    def _edges_odd(self, m: int) -> List[Tuple[int, int]]:
        return [(i, i + 1) for i in range(1, m - 1, 2)]

    def _edges_distance(self, m: int, k: int, parity: int) -> List[Tuple[int, int]]:
        # Non-overlapping pairs (i, i+k) with starting index parity
        pairs: List[Tuple[int, int]] = []
        for i in range(parity, m - k, 2):
            j = i + k
            if j < m:
                pairs.append((i, j))
        return pairs

    def _orbital_wires(self, p: int, q: int) -> List[int]:
        # Interleaved spin wires for two spatial orbitals p and q
        return [self._label(2 * p), self._label(2 * p + 1), self._label(2 * q), self._label(2 * q + 1)]

    def _apply_orbital_rotation_sweep(self, phi: float, edges: List[Tuple[int, int]]) -> None:
        # Spin-adapted Givens via OrbitalRotation for each spatial-edge
        for (p, q) in edges:
            qml.OrbitalRotation(phi=phi, wires=self._orbital_wires(p, q))

    def _apply_jastrow_edges(self, lam: float, edges: List[Tuple[int, int]]) -> None:
        # Density-density ZZ phases across spin combinations for each spatial edge
        # Uses IsingZZ(phi) = exp(-i phi/2 Z⊗Z). Angle scaling absorbed in lam.
        if lam == 0.0:
            return
        for (p, q) in edges:
            wa0, wb0 = self._label(2 * p), self._label(2 * p + 1)
            wa1, wb1 = self._label(2 * q), self._label(2 * q + 1)
            qml.IsingZZ(phi=lam, wires=[wa0, wa1])
            qml.IsingZZ(phi=lam, wires=[wa0, wb1])
            qml.IsingZZ(phi=lam, wires=[wb0, wa1])
            qml.IsingZZ(phi=lam, wires=[wb0, wb1])

    def _apply_intra_orbital_zz(self, lam: float) -> None:
        # ZZ within each spatial orbital between alpha and beta
        if lam == 0.0:
            return
        for p in range(self.n_spatial):
            qml.IsingZZ(phi=lam, wires=[self._label(2 * p), self._label(2 * p + 1)])

    def _apply_rank3_global_density(self, lambdas: List[float]) -> None:
        # Approximate compilation: intra-orbital ZZ plus neighbor ZZ with weights from v vectors.
        m = self.n_spatial
        if m <= 0:
            return
        v0, v1, v2 = self.vectors_rank3
        for t, v in enumerate([v0, v1, v2]):
            lam = float(lambdas[t])
            if lam == 0.0:
                continue
            # Intra-orbital contribution ~ v_p^2; compiled as ZZ on (alpha,beta)
            for p in range(m):
                wt_intra = lam * (v[p] * v[p])
                if wt_intra != 0.0:
                    qml.IsingZZ(phi=wt_intra, wires=[self._label(2 * p), self._label(2 * p + 1)])
            # Neighbor ZZ on two parallel matchings with weights ~ v_p v_q
            for edges in (self._edges_even(m), self._edges_odd(m)):
                for (p, q) in edges:
                    w = lam * (v[p] * v[q])
                    if w == 0.0:
                        continue
                    wa0, wb0 = self._label(2 * p), self._label(2 * p + 1)
                    wa1, wb1 = self._label(2 * q), self._label(2 * q + 1)
                    qml.IsingZZ(phi=w, wires=[wa0, wa1])
                    qml.IsingZZ(phi=w, wires=[wa0, wb1])
                    qml.IsingZZ(phi=w, wires=[wb0, wa1])
                    qml.IsingZZ(phi=w, wires=[wb0, wb1])

    def _apply_geminal(self, kappas: List[float]) -> None:
        # Low-rank geminal transfer using spin-adapted double-excitation(s)
        if self.r_gem <= 0:
            return
        m = self.n_spatial
        i0 = self.n_occ_spatial - 1
        a0 = self.n_occ_spatial
        pairs: List[Tuple[int, int]] = []
        if i0 >= 0 and a0 < m:
            pairs.append((i0, a0))
        if self.r_gem >= 2 and self.n_occ_spatial - 2 >= 0 and self.n_occ_spatial + 1 < m:
            pairs.append((self.n_occ_spatial - 2, self.n_occ_spatial + 1))
        for s, (i, a) in enumerate(pairs):
            if s >= len(kappas):
                break
            ia, ib, aa, ab = self._label(2 * i), self._label(2 * i + 1), self._label(2 * a), self._label(2 * a + 1)
            qml.DoubleExcitation(phi=float(kappas[s]), wires=[ia, ib, aa, ab])

    def _apply_ring_exchange(self, chi: float) -> None:
        # Disjoint 4-site rings across spatial orbitals: (p,p+1,p+2,p+3)
        # Compile via IsingXY on alpha and beta spins over non-overlapping edges.
        if not self._use_ring:
            return
        m = self.n_spatial
        for p in range(0, m - 3, 4):
            a = p
            b = p + 1
            c = p + 2
            d = p + 3
            # First sweep: (a,b) and (c,d)
            for w0, w1 in [
                (self._label(2 * a), self._label(2 * b)),
                (self._label(2 * a + 1), self._label(2 * b + 1)),
                (self._label(2 * c), self._label(2 * d)),
                (self._label(2 * c + 1), self._label(2 * d + 1)),
            ]:
                qml.IsingXY(phi=chi, wires=[w0, w1])
            # Second sweep: (b,c) only (disjoint rings by construction)
            for w0, w1 in [
                (self._label(2 * b), self._label(2 * c)),
                (self._label(2 * b + 1), self._label(2 * c + 1)),
            ]:
                qml.IsingXY(phi=-chi, wires=[w0, w1])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit. Parameters are shared per parallel sweep to keep depth constant.

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of shape (n_params,).
        """
        # Prepare HF reference state
        qml.BasisEmbedding(features=self.hf_state, wires=self._wires)

        m = self.n_spatial
        idx = 0

        # U_G^{min} — minimal Givens ladders (two parallel matchings)
        if m >= 2:
            theta_even = float(params[idx]); idx += 1
            theta_odd = float(params[idx]); idx += 1
            self._apply_orbital_rotation_sweep(phi=theta_even, edges=self._edges_even(m))
            self._apply_orbital_rotation_sweep(phi=theta_odd, edges=self._edges_odd(m))

        # U_{L1_full} — exchange + jastrow + exchange on nearest-neighbor matchings
        if m >= 2:
            theta_L1_A = float(params[idx]); idx += 1
            lambda_L1 = float(params[idx]); idx += 1
            theta_L1_B = float(params[idx]); idx += 1
            self._apply_orbital_rotation_sweep(phi=theta_L1_A, edges=self._edges_even(m))
            # Jastrow on both matchings for better coverage in constant depth
            self._apply_jastrow_edges(lam=lambda_L1, edges=self._edges_even(m))
            self._apply_jastrow_edges(lam=lambda_L1, edges=self._edges_odd(m))
            self._apply_orbital_rotation_sweep(phi=theta_L1_B, edges=self._edges_odd(m))

        # U_{BW(d=1..d_eff)} — brickwork at distances 1..d_bw with two sweeps per distance
        if m >= 2 and self._d_eff > 0:
            for k in range(1, self._d_eff + 1):
                theta_ke = float(params[idx]); idx += 1
                theta_ko = float(params[idx]); idx += 1
                self._apply_orbital_rotation_sweep(phi=theta_ke, edges=self._edges_distance(m, k, parity=0))
                self._apply_orbital_rotation_sweep(phi=theta_ko, edges=self._edges_distance(m, k, parity=1))

        # U_{rank3} — compact global density Jastrow (approx. compilation)
        lam_rank0 = float(params[idx]); idx += 1
        lam_rank1 = float(params[idx]); idx += 1
        lam_rank2 = float(params[idx]); idx += 1
        self._apply_rank3_global_density(lambdas=[lam_rank0, lam_rank1, lam_rank2])

        # U_{gem}^{(r)} — low-rank geminal pair transfer(s)
        if self.r_gem > 0:
            kappas: List[float] = []
            for _ in range(self.r_gem):
                kappas.append(float(params[idx])); idx += 1
            self._apply_geminal(kappas=kappas)

        # U_{ring} — sparse disjoint ring-exchange (shared angle)
        if self._use_ring:
            chi = float(params[idx]); idx += 1
            self._apply_ring_exchange(chi=chi)

        # Product of dual-matching sandwich layers (each: M1 Givens, ZZ, M2 Givens)
        if m >= 2 and self.L_dualSand > 0:
            for _layer in range(self.L_dualSand):
                theta_A = float(params[idx]); idx += 1
                lam = float(params[idx]); idx += 1
                theta_B = float(params[idx]); idx += 1
                self._apply_orbital_rotation_sweep(phi=theta_A, edges=self._edges_even(m))
                self._apply_jastrow_edges(lam=lam, edges=self._edges_even(m))
                self._apply_jastrow_edges(lam=lam, edges=self._edges_odd(m))
                self._apply_orbital_rotation_sweep(phi=theta_B, edges=self._edges_odd(m))

        # All operations defined; no measurements here.
        return
