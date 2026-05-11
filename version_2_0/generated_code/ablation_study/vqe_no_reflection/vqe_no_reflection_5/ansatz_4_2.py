from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as _np
from math import ceil as _ceil, sqrt as _sqrt, log2 as _log2


class AGPHybAltTie(BaseVQEAnsatz):
    """Restored Backbone + Alternating-Matching Hybrid with Layer-Tied Gaussians (AGP-Hyb-AltTie).

    Per layer ℓ (applied right-to-left): U^(ℓ) = U_XY_B^(shared) · U_XY_A^(shared) · U_hyb^(ℓ) · U_ZZ^(ℓ) · U_pair^(ℓ).

    Defaults are auto-configured from device-independent proxies, use only allowed MolecularHamiltonian getters,
    and scale with the number of spatial orbitals.

    Args:
        device (BaseDevice): Target device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian (restricted accessor API).
        L (int | None): Number of macro-layers. Default: auto (2, or 3 if hybrid enabled and N_spatial≥6).
        R_g (int | None): Geminal rank (2–4). Default: auto via ≥95% spectral coverage of M_pair proxy.
        R (int | None): XY_A rank (2–4). Default: auto via ≥95% spectral coverage of F proxy.
        B (int | None): ZZ feature count. Default: min(5, ceil(sqrt(N_spatial))).
        M (int | None): XY_B feature-bin count. Default: min(6, ceil(log2 N_spatial)).
        enable_hybrid (bool | None): Enable DAH+Comm hybrid. Default auto: True if R_g>2 else False.
        share_gaussian (bool): If True, share XY_A/XY_B parameters across layers. Default: True.
        delta (float): δ (Eh) for hybrid weights. Default: 0.1.
        tau (float): τ (Eh) floor for hybrid weights. Default: 0.02.
        coverage (float): Spectral coverage threshold for auto ranks. Default: 0.95.
        seed (int | None): Random seed placeholder (not used here).

    Notes:
        - HF reference prepared by filling first N_e spin orbitals.
        - Wires map: spatial p -> alpha=2p, beta=2p+1.
        - No measurements are performed in this circuit; expectation evaluation is external.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int | None = None,
        R_g: int | None = None,
        R: int | None = None,
        B: int | None = None,
        M: int | None = None,
        enable_hybrid: bool | None = None,
        share_gaussian: bool = True,
        delta: float = 0.1,
        tau: float = 0.02,
        coverage: float = 0.95,
        seed: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_spin_orb: int = int(self.hamiltonian.get_spin_orbitals())
        if self.n_qubits != n_spin_orb:
            n_spin_orb = self.n_qubits
        self.n_spatial: int = max(1, n_spin_orb // 2)

        ne_act = int(self.hamiltonian.get_active_electrons())
        self.n_electrons: int = ne_act if ne_act > 0 else int(self.hamiltonian.get_electrons())
        self.n_electrons = max(0, min(self.n_electrons, self.n_qubits))

        # Wire mapping
        self._alpha = lambda p: 2 * p
        self._beta = lambda p: 2 * p + 1

        # Spatial pairs p<q
        self.pairs_spatial: list[tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]
        self.n_pairs_spatial: int = len(self.pairs_spatial)

        # Proxies for integrals/energies (device independent)
        # M_pair ~ |J-K| proxy decaying with distance |p-q|
        self.M_pair = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    self.M_pair[p, q] = 0.0
                else:
                    self.M_pair[p, q] = 1.0 / (1.0 + abs(p - q))

        # F proxy for XY_A spectral modes
        self.F_proxy = _np.zeros((self.n_spatial, self.n_spatial), dtype=float)
        for p in range(self.n_spatial):
            for q in range(self.n_spatial):
                if p == q:
                    self.F_proxy[p, q] = 0.0
                else:
                    d = abs(p - q)
                    self.F_proxy[p, q] = 1.0 / (1.0 + 0.5 * (d ** 2))

        # Auto ranks via spectral coverage
        def _auto_rank(mat: _np.ndarray, min_r: int = 2, max_r: int = 4) -> int:
            if mat.size == 0:
                return min_r
            w, _ = _np.linalg.eigh((mat + mat.T) / 2.0)
            w = _np.abs(w)[::-1]
            tot = _np.sum(w) + 1e-12
            acc = 0.0
            r = 0
            for val in w:
                acc += val
                r += 1
                if acc / tot >= coverage or r >= max_r:
                    break
            return max(min_r, min(max_r, r))

        self.R_g: int = int(R_g) if R_g is not None else _auto_rank(self.M_pair)
        self.R_g = max(2, min(4, self.R_g))
        self.R: int = int(R) if R is not None else _auto_rank(self.F_proxy)
        self.R = max(2, min(4, self.R))

        # B and M defaults
        default_B = int(min(5, _ceil(_sqrt(self.n_spatial)))) if self.n_spatial > 1 else 1
        default_M = int(min(6, _ceil(_log2(self.n_spatial + 1)))) if self.n_spatial > 1 else 1
        self.B: int = int(B) if B is not None else default_B
        self.M: int = int(M) if M is not None else default_M
        self.B = max(1, self.B)
        self.M = max(1, self.M)

        # Hybrid toggle heuristic
        self.enable_hybrid: bool = bool(enable_hybrid) if enable_hybrid is not None else (self.R_g > 2)
        self.delta: float = float(delta)
        self.tau: float = float(tau)
        self.share_gaussian: bool = bool(share_gaussian)

        # Layers
        if L is None:
            self.L: int = 3 if (self.enable_hybrid and self.n_spatial >= 6) else 2
        else:
            self.L = max(1, int(L))

        # Spectral modes u_k for geminals (from M_pair)
        wg, Ug = _np.linalg.eigh((self.M_pair + self.M_pair.T) / 2.0)
        idxg = _np.argsort(_np.abs(wg))[::-1][: self.R_g]
        Ug = Ug[:, idxg]
        self.u_modes = Ug.T.copy()  # [R_g, N_spatial]
        # Precompute u_k(p)u_k(q) over pairs
        self.gem_pair_prods = _np.zeros((self.R_g, self.n_pairs_spatial), dtype=float)
        for k in range(self.R_g):
            for idx, (p, q) in enumerate(self.pairs_spatial):
                self.gem_pair_prods[k, idx] = float(self.u_modes[k, p] * self.u_modes[k, q])

        # XY_A spectral modes from F proxy
        wa, Ua = _np.linalg.eigh((self.F_proxy + self.F_proxy.T) / 2.0)
        idxa = _np.argsort(_np.abs(wa))[::-1][: self.R]
        Ua = Ua[:, idxa]
        self.xyA_modes = Ua.T.copy()  # [R, N_spatial]
        self.xyA_pair_weights = _np.zeros((self.R, self.n_pairs_spatial), dtype=float)
        for k in range(self.R):
            for idx, (p, q) in enumerate(self.pairs_spatial):
                self.xyA_pair_weights[k, idx] = float(self.xyA_modes[k, p] * self.xyA_modes[k, q])

        # ZZ features Phi_b(dist, dE) using distance and index-based energy proxy
        mid = 0.5 * (self.n_spatial - 1)
        max_d = max(1, self.n_spatial - 1)
        centers = _np.linspace(0.0, float(max_d), num=self.B)
        width = 0.5 + 0.2 * max_d
        self.zz_features = _np.zeros((self.B, self.n_pairs_spatial), dtype=float)
        for b in range(self.B):
            c = centers[b]
            for idx, (p, q) in enumerate(self.pairs_spatial):
                dist = abs(p - q)
                dE = abs(p - mid) + abs(q - mid)
                self.zz_features[b, idx] = float(_np.exp(-((dist - c) ** 2) / (2.0 * (width ** 2))) * (1.0 / (1.0 + 0.2 * dE)))

        # XY_B bin features over distance buckets
        bin_edges = _np.linspace(1.0, float(max_d), num=self.M + 1) if max_d >= 1 else _np.array([0.0, 1.0])
        self.xyB_features = _np.zeros((self.M, self.n_pairs_spatial), dtype=float)
        for m in range(self.M):
            lo = bin_edges[m]
            hi = bin_edges[m + 1]
            for idx, (p, q) in enumerate(self.pairs_spatial):
                dist = float(abs(p - q))
                self.xyB_features[m, idx] = 1.0 if (dist >= lo and dist < hi) else 0.0
            if _np.sum(self.xyB_features[m]) == 0 and self.n_pairs_spatial > 0:
                self.xyB_features[m, :] = 1.0 / float(self.n_pairs_spatial)

        # Alternating maximum-weight matchings P*(1), P*(2)
        # Energy proxy eps_p ~ (p-mid)
        eps = _np.array([p - mid for p in range(self.n_spatial)], dtype=float)
        w_p = _np.array([1.0 / max(self.delta + abs(e), self.tau) for e in eps], dtype=float)
        edge_list = []
        for p, q in self.pairs_spatial:
            S_pq = abs(self.M_pair[p, q]) * w_p[p] * w_p[q]
            edge_list.append((S_pq, p, q))
        edge_list.sort(reverse=True, key=lambda x: x[0])
        # First matching (greedy MW)
        used_v = set()
        P1 = []
        for _, p, q in edge_list:
            if p not in used_v and q not in used_v:
                P1.append((p, q))
                used_v.add(p)
                used_v.add(q)
        # Second matching: greedy over remaining edges, excluding those identical to P1
        P1_set = set(P1)
        used_v2 = set()
        P2 = []
        for _, p, q in edge_list:
            if (p, q) in P1_set or (q, p) in P1_set:
                continue
            if p not in used_v2 and q not in used_v2:
                P2.append((p, q))
                used_v2.add(p)
                used_v2.add(q)
        self.Pstars = [P1, P2]

        # Parameter bookkeeping
        per_layer_counts = {
            "s": self.R_g,
            "t": self.R_g,
            "gamma": self.B,
            "hyb": 3 if self.enable_hybrid else 0,
        }
        self._per_layer_keys = ["s", "t", "gamma", "hyb"]
        self._per_layer_sizes = [per_layer_counts[k] for k in self._per_layer_keys]
        self.per_layer_block = sum(self._per_layer_sizes)

        if self.share_gaussian:
            self.shared_sizes = {"beta_A": self.R, "beta_B": self.M}
            self.shared_total = self.R + self.M
            self.n_params = self.L * self.per_layer_block + self.shared_total
        else:
            # add beta_A and beta_B to each layer
            self.shared_sizes = {"beta_A": 0, "beta_B": 0}
            self.per_layer_block += (self.R + self.M)
            self.n_params = self.L * self.per_layer_block

        # Build offsets
        # Per-layer offsets within a layer block
        self._layer_offsets: dict[str, tuple[int, int]] = {}
        off = 0
        for key, size in zip(self._per_layer_keys, self._per_layer_sizes):
            self._layer_offsets[key] = (off, off + size)
            off += size
        if not self.share_gaussian:
            self._layer_offsets["beta_A"] = (off, off + self.R)
            off += self.R
            self._layer_offsets["beta_B"] = (off, off + self.M)
            off += self.M
        # Shared offsets at the end of the whole vector
        if self.share_gaussian:
            start_shared = self.L * self.per_layer_block
            self._shared_offsets = {
                "beta_A": (start_shared, start_shared + self.R),
                "beta_B": (start_shared + self.R, start_shared + self.R + self.M),
            }
        else:
            self._shared_offsets = {"beta_A": (0, 0), "beta_B": (0, 0)}

    # --------------- helpers ---------------
    def _apply_xy(self, theta: float, w1: int, w2: int) -> None:
        # Implements exp(i theta/2 (XX+YY)) as IsingXX(-theta) * IsingYY(-theta)
        qml.IsingXX(phi=-theta, wires=[w1, w2])
        qml.IsingYY(phi=-theta, wires=[w1, w2])

    def _apply_zz(self, phi: float, w1: int, w2: int) -> None:
        # Implements exp(i phi/4 ZZ) as IsingZZ(phi_pl) with phi_pl = -phi/2
        qml.IsingZZ(phi=-(phi / 2.0), wires=[w1, w2])

    def _prepare_hf(self) -> None:
        occ = _np.zeros(self.n_qubits, dtype=int)
        occ[: self.n_electrons] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """AGP-Hyb-AltTie circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length self.n_params.
        """
        self._prepare_hf()
        if self.n_pairs_spatial == 0:
            return

        # Shared Gaussian parameters (if any)
        if self.share_gaussian:
            a0, a1 = self._shared_offsets["beta_A"]
            b0, b1 = self._shared_offsets["beta_B"]
            betaA_shared = params[a0:a1]
            betaB_shared = params[b0:b1]
        else:
            betaA_shared = None
            betaB_shared = None

        # Loop over layers
        for layer in range(self.L):
            base = layer * self.per_layer_block
            # Slices inside the layer block
            sb, se = self._layer_offsets["s"]
            tb, te = self._layer_offsets["t"]
            gb, ge = self._layer_offsets["gamma"]
            hb, he = self._layer_offsets["hyb"]

            s_seg = params[base + sb : base + se]
            t_seg = params[base + tb : base + te]
            gamma_seg = params[base + gb : base + ge]
            if he > hb:
                xi = params[base + hb + 0]
                a_comm = params[base + hb + 1]
                b_comm = params[base + hb + 2]
            else:
                xi = 0.0
                a_comm = 0.0
                b_comm = 0.0

            if self.share_gaussian:
                betaA_seg = betaA_shared
                betaB_seg = betaB_shared
            else:
                ab, ae = self._layer_offsets["beta_A"]
                bb, be = self._layer_offsets["beta_B"]
                betaA_seg = params[base + ab : base + ae]
                betaB_seg = params[base + bb : base + be]

            # ---------------- U_pair (layer) ----------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                kappa = 0.0
                lam = 0.0
                for k in range(self.R_g):
                    prod = self.gem_pair_prods[k, idx]
                    kappa = kappa + s_seg[k] * prod
                    lam = lam + t_seg[k] * prod
                self._apply_xy(theta=kappa, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_xy(theta=kappa, w1=self._beta(p), w2=self._beta(q))
                self._apply_zz(phi=lam, w1=self._alpha(p), w2=self._beta(p))
                self._apply_zz(phi=lam, w1=self._alpha(q), w2=self._beta(q))
                self._apply_zz(phi=-lam, w1=self._alpha(p), w2=self._beta(q))
                self._apply_zz(phi=-lam, w1=self._beta(p), w2=self._alpha(q))

            # ---------------- U_ZZ (layer) ----------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                phi_pq = 0.0
                for b in range(self.B):
                    phi_pq = phi_pq + gamma_seg[b] * self.zz_features[b, idx]
                self._apply_zz(phi=phi_pq, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_zz(phi=phi_pq, w1=self._beta(p), w2=self._beta(q))
                self._apply_zz(phi=phi_pq, w1=self._alpha(p), w2=self._beta(q))
                self._apply_zz(phi=phi_pq, w1=self._beta(p), w2=self._alpha(q))

            # ---------------- U_hyb (layer ℓ uses P*(ℓ)) ----------------
            if self.enable_hybrid and len(self.Pstars) > 0:
                Pstar = self.Pstars[layer % len(self.Pstars)]
                # DAH factor approx: XY per spin with shared xi
                for (p, q) in Pstar:
                    self._apply_xy(theta=xi, w1=self._alpha(p), w2=self._alpha(q))
                    self._apply_xy(theta=xi, w1=self._beta(p), w2=self._beta(q))
                # Comm sandwich: exp(i a A) exp(i b B) exp(-i a A)
                if abs(a_comm) > 0:
                    for (p, q) in Pstar:
                        self._apply_zz(phi=a_comm, w1=self._alpha(p), w2=self._alpha(q))
                        self._apply_zz(phi=a_comm, w1=self._alpha(p), w2=self._beta(q))
                        self._apply_zz(phi=a_comm, w1=self._beta(p), w2=self._alpha(q))
                        self._apply_zz(phi=a_comm, w1=self._beta(p), w2=self._beta(q))
                if abs(b_comm) > 0:
                    for (p, q) in Pstar:
                        self._apply_xy(theta=b_comm, w1=self._alpha(p), w2=self._alpha(q))
                        self._apply_xy(theta=b_comm, w1=self._beta(p), w2=self._beta(q))
                if abs(a_comm) > 0:
                    for (p, q) in Pstar:
                        self._apply_zz(phi=-a_comm, w1=self._alpha(p), w2=self._alpha(q))
                        self._apply_zz(phi=-a_comm, w1=self._alpha(p), w2=self._beta(q))
                        self._apply_zz(phi=-a_comm, w1=self._beta(p), w2=self._alpha(q))
                        self._apply_zz(phi=-a_comm, w1=self._beta(p), w2=self._beta(q))

            # ---------------- U_XY_A (shared) ----------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                theta_A = 0.0
                for k in range(self.R):
                    theta_A = theta_A + betaA_seg[k] * self.xyA_pair_weights[k, idx]
                self._apply_xy(theta=theta_A, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_xy(theta=theta_A, w1=self._beta(p), w2=self._beta(q))

            # ---------------- U_XY_B (shared) ----------------
            for idx, (p, q) in enumerate(self.pairs_spatial):
                theta_B = 0.0
                for m in range(self.M):
                    theta_B = theta_B + betaB_seg[m] * self.xyB_features[m, idx]
                self._apply_xy(theta=theta_B, w1=self._alpha(p), w2=self._alpha(q))
                self._apply_xy(theta=theta_B, w1=self._beta(p), w2=self._beta(q))
