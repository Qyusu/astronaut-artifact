from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ERMEcDAnsatz(BaseVQEAnsatz):
    """EchoRevert with Micro‑Echoed Diagonals and Conditional Minimal Dimer (ER‑ME‑cD).

    Macro-layer per layer ℓ: UB(φℓ) → UJ(λ) → Upair2(ηℓ,ζℓ, two shells) → Ubridge(ΘP,ΛP) → [Udimer if active] → UA(θℓ) → UJ(λ).

    Default behavior:
    - Spin-restricted XY (same angle on alpha/beta wires) using qml.SingleExcitation.
    - Diagonal density via qml.IsingZZ.
    - CAS window chosen around HOMO/LUMO using counts only; two shells: nearest and next-nearest spatial pairs.
    - Bridges from each CAS orbital to kbridge nearest environment orbitals with normalized weights.
    - Jastrow pairs binned by spatial distance into BJ bins; lambdas shared across layers.
    - Micro-echo wraps diagonal ZZ terms with conjugating XY using host angles within the same layer (no extra params).
    - Conditional minimal dimer is enabled when electrons <= 2 or CAS spatial size <= 2.

    Args:
        device: quantum device
        hamiltonian: MolecularHamiltonian
        L: number of layers (default 3)
        BJ: number of Jastrow distance bins (default 3)
        Kref: number of reference geminal O–V pairs (default 2)
        kbridge: number of environment neighbors per CAS orbital (default 3)
        sigma_bridge: bridge decay length for weights (default 2.0)
        enable_conditional_dimer: whether to enable conditional minimal dimer (default True)
        cas_spatial: override number of spatial orbitals in CAS; if None, choose automatically (default None)
        micro_echo: enable micro-echo wrapping of diagonals (default True)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        BJ: int = 3,
        Kref: int = 2,
        kbridge: int = 3,
        sigma_bridge: float = 2.0,
        enable_conditional_dimer: bool = True,
        cas_spatial: Optional[int] = None,
        micro_echo: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes from allowed API
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        self.n_electrons: int = self.hamiltonian.get_electrons()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.BJ: int = max(1, int(BJ))
        self.Kref: int = max(0, int(Kref))
        self.kbridge: int = max(0, int(kbridge))
        self.sigma_bridge: float = float(sigma_bridge)
        self.micro_echo: bool = bool(micro_echo)

        # Spatial index helpers (assume standard ordering: (alpha,beta) adjacent)
        self._alpha = lambda s: 2 * s
        self._beta = lambda s: 2 * s + 1

        # Occupation counts for RHF reference
        self.n_occ_spin: int = max(0, min(self.n_spin_orb, int(self.n_electrons)))
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_occ_spin // 2))

        # Choose CAS window around HOMO/LUMO using only counts. Ensure at least 1 for tiny systems.
        if cas_spatial is None:
            if self.n_spatial <= 2:
                cas_m = 1
            else:
                # Between 4 and floor(m/2) when possible
                upper = max(1, self.n_spatial // 2)
                base = max(4, self.n_spatial // 3)
                cas_m = max(1, min(base, upper))
        else:
            cas_m = max(1, min(int(cas_spatial), self.n_spatial))
        # Center CAS around HOMO/LUMO
        start_cas = max(0, min(self.n_spatial - cas_m, self.n_occ_spatial - cas_m // 2))
        self.cas_orbs: List[int] = list(range(start_cas, start_cas + cas_m))
        self.mCAS: int = len(self.cas_orbs)
        self.env_orbs: List[int] = [s for s in range(self.n_spatial) if s not in self.cas_orbs]

        # Two shells inside CAS: nearest and next-nearest neighbors (by spatial index)
        self.shell1_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in self.cas_orbs if s + 1 in self.cas_orbs]
        self.shell2_pairs: List[Tuple[int, int]] = [(s, s + 2) for s in self.cas_orbs if s + 2 in self.cas_orbs]

        # Bridge neighbors and weights (per CAS orbital)
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_orbs:
            # sort environment by increasing chain distance
            candidates = sorted(self.env_orbs, key=lambda q: abs(q - P))
            chosen = candidates[: self.kbridge] if self.kbridge > 0 else []
            weights = []
            for Q in chosen:
                d = abs(P - Q)
                w = (1.0 / (d + 1.0)) + 0.3 * math.exp(-float(d) / max(1e-12, self.sigma_bridge))
                weights.append(w)
            wsum = sum(weights) if weights else 1.0
            normalized = [(q, (w / wsum)) for q, w in zip(chosen, weights)]
            self.bridge_neighbors[P] = normalized

        # Jastrow pairs over entire chain, binned by spatial distance
        self.jastrow_pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {}
        max_dist = max(1, self.n_spatial - 1)
        bin_w = max(1, math.ceil(max_dist / self.BJ))
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                d = q - p
                b = min(self.BJ - 1, (d - 1) // bin_w)
                self.jastrow_pairs_by_bin.setdefault(b, []).append((p, q))

        # Conditional minimal dimer trigger
        self.use_dimer: bool = bool(enable_conditional_dimer) and (
            self.n_electrons <= 2 or self.mCAS <= 2
        )
        # Dimer orbitals (O,V) chosen at HOMO/LUMO
        self.dimer_pair: Optional[Tuple[int, int]] = None
        if self.use_dimer and self.n_spatial >= 2:
            o = max(0, self.n_occ_spatial - 1)
            v = min(self.n_spatial - 1, self.n_occ_spatial)
            if o != v:
                self.dimer_pair = (min(o, v), max(o, v))

        # Precompute XY matchings for UB and UA (even/odd)
        self.even_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in range(0, self.n_spatial - 1, 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in range(1, self.n_spatial - 1, 2)]

        # Parameter layout and total count
        self._layout = self._build_param_layout()
        self.n_params: int = self._layout["n_params"]

    def _build_param_layout(self) -> Dict[str, object]:
        idx = 0
        layout: Dict[str, object] = {}

        # UB(φ) per layer: even + odd matchings
        phi_slices: List[Dict[str, Tuple[int, int]]] = []
        for _ in range(self.L):
            sl_even = (idx, len(self.even_pairs))
            idx += len(self.even_pairs)
            sl_odd = (idx, len(self.odd_pairs))
            idx += len(self.odd_pairs)
            phi_slices.append({"even": sl_even, "odd": sl_odd})
        layout["phi_slices"] = phi_slices

        # Jastrow lambdas (shared across layers)
        lambda_slice = (idx, self.BJ)
        idx += self.BJ
        layout["lambda_slice"] = lambda_slice

        # Upair2 per layer: eta1, zeta1, eta2, zeta2
        pair2_slices: List[Dict[str, int]] = []
        for _ in range(self.L):
            eta1 = idx
            zeta1 = idx + 1
            eta2 = idx + 2
            zeta2 = idx + 3
            idx += 4
            pair2_slices.append({"eta1": eta1, "zeta1": zeta1, "eta2": eta2, "zeta2": zeta2})
        layout["pair2_slices"] = pair2_slices

        # Bridges per CAS orbital P: Theta_P, Lambda_P (shared across layers)
        bridge_indices: Dict[int, Dict[str, int]] = {}
        for P in self.cas_orbs:
            theta_idx = idx
            lambda_idx = idx + 1
            idx += 2
            bridge_indices[P] = {"Theta": theta_idx, "Lambda": lambda_idx}
        layout["bridge_indices"] = bridge_indices

        # UA(θ) per layer: even + odd matchings
        theta_slices: List[Dict[str, Tuple[int, int]]] = []
        for _ in range(self.L):
            sl_even = (idx, len(self.even_pairs))
            idx += len(self.even_pairs)
            sl_odd = (idx, len(self.odd_pairs))
            idx += len(self.odd_pairs)
            theta_slices.append({"even": sl_even, "odd": sl_odd})
        layout["theta_slices"] = theta_slices

        # Optional dimer per layer: chi, nu
        dimer_slices: List[Optional[Dict[str, int]]] = []
        if self.use_dimer and self.dimer_pair is not None:
            for _ in range(self.L):
                chi = idx
                nu = idx + 1
                idx += 2
                dimer_slices.append({"chi": chi, "nu": nu})
        else:
            dimer_slices = [None for _ in range(self.L)]
        layout["dimer_slices"] = dimer_slices

        # Geminal reference pairs (gamma_k, delta_k)
        geminal_slices: List[Dict[str, int]] = []
        for _ in range(self.Kref):
            gamma = idx
            delta = idx + 1
            idx += 2
            geminal_slices.append({"gamma": gamma, "delta": delta})
        layout["geminal_slices"] = geminal_slices

        layout["n_params"] = idx
        return layout

    # ---------- low-level gate helpers ----------
    def _xy_spin_restricted(self, angle: float, p: int, q: int) -> None:
        # apply same angle on alpha and beta spins
        qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _zz_spin_restricted(self, phi: float, p: int, q: int) -> None:
        qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _zz_intra_orbital(self, phi: float, P: int) -> None:
        # density-density on same spatial orbital (alpha-beta)
        qml.IsingZZ(phi=phi, wires=[self._alpha(P), self._beta(P)])

    def _apply_xy_matching(self, pairs: List[Tuple[int, int]], angles: List[float]) -> Dict[Tuple[int, int], float]:
        host: Dict[Tuple[int, int], float] = {}
        for (p, q), a in zip(pairs, angles):
            self._xy_spin_restricted(angle=a, p=p, q=q)
            host[(min(p, q), max(p, q))] = a  # keep as tensor-like; avoid casting to float
        return host

    def _apply_micro_echo(self, host_pair: Tuple[int, int], theta_host: float, body: callable) -> None:
        # Always apply wrapping when micro_echo is enabled; zero angles act as identity.
        if self.micro_echo:
            p, q = host_pair
            self._xy_spin_restricted(angle=-0.5 * theta_host, p=p, q=q)
            body()
            self._xy_spin_restricted(angle=+0.5 * theta_host, p=p, q=q)
        else:
            body()

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define ER‑ME‑cD ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # Prepare RHF reference |111..1000..0> based on electron count
        for w in range(self.n_occ_spin):
            qml.X(wires=w)

        # Geminal on Kref O–V pairs
        gem_slices: List[Dict[str, int]] = self._layout["geminal_slices"]  # type: ignore
        # Define frontier spatial indices
        occ_spats = [i for i in range(self.n_occ_spatial)]
        virt_spats = [i for i in range(self.n_occ_spatial, self.n_spatial)]
        for k, sl in enumerate(gem_slices):
            if k < len(occ_spats) and k < len(virt_spats):
                O = occ_spats[max(0, len(occ_spats) - 1 - k)]
                V = virt_spats[min(k, len(virt_spats) - 1)]
                gamma = params[sl["gamma"]]
                delta = params[sl["delta"]]
                # Pair double excitation O -> V (spin-summed)
                qml.DoubleExcitation(phi=gamma, wires=[self._alpha(O), self._beta(O), self._alpha(V), self._beta(V)])
                # Pairing diagonals on O and V (micro-echo not required here)
                self._zz_intra_orbital(phi=delta, P=O)
                self._zz_intra_orbital(phi=delta, P=V)

        phi_slices: List[Dict[str, Tuple[int, int]]] = self._layout["phi_slices"]  # type: ignore
        theta_slices: List[Dict[str, Tuple[int, int]]] = self._layout["theta_slices"]  # type: ignore
        pair2_slices: List[Dict[str, int]] = self._layout["pair2_slices"]  # type: ignore
        lambda_slice: Tuple[int, int] = self._layout["lambda_slice"]  # type: ignore
        bridge_indices: Dict[int, Dict[str, int]] = self._layout["bridge_indices"]  # type: ignore
        dimer_slices: List[Optional[Dict[str, int]]] = self._layout["dimer_slices"]  # type: ignore

        lam_start, lam_count = lambda_slice
        lambdas = [params[lam_start + i] for i in range(lam_count)]

        # Per-layer application
        for ell in range(self.L):
            # UB(φℓ): even then odd
            ub_map: Dict[Tuple[int, int], float] = {}
            start_e, cnt_e = phi_slices[ell]["even"]
            phi_even = [params[start_e + i] for i in range(cnt_e)]
            ub_map.update(self._apply_xy_matching(self.even_pairs, phi_even))
            start_o, cnt_o = phi_slices[ell]["odd"]
            phi_odd = [params[start_o + i] for i in range(cnt_o)]
            ub_map.update(self._apply_xy_matching(self.odd_pairs, phi_odd))

            # First Jastrow with micro-echo hosts from UB/UA/CAS
            self._apply_jastrow_layer(lambdas=lambdas, ub_map=ub_map, ua_map=None, ell=ell, params=params)

            # Upair2 (two shells), with micro-echo on diagonals
            eta1 = params[pair2_slices[ell]["eta1"]]
            zeta1 = params[pair2_slices[ell]["zeta1"]]
            eta2 = params[pair2_slices[ell]["eta2"]]
            zeta2 = params[pair2_slices[ell]["zeta2"]]
            # Shell 1
            for (P, Q) in self.shell1_pairs:
                # Off-diagonal paired XY
                self._xy_spin_restricted(angle=-eta1, p=P, q=Q)
                # Diagonal with micro-echo using the same host XY angle eta1
                def diag_s1(P_=P, Q_=Q, z1=zeta1):
                    self._zz_intra_orbital(phi=z1, P=P_)
                    self._zz_intra_orbital(phi=z1, P=Q_)

                self._apply_micro_echo((P, Q), eta1, lambda P=P, Q=Q: diag_s1(P, Q))
            # Shell 2
            for (P, Q) in self.shell2_pairs:
                self._xy_spin_restricted(angle=-eta2, p=P, q=Q)
                def diag_s2(P_=P, Q_=Q, z2=zeta2):
                    self._zz_intra_orbital(phi=z2, P=P_)
                    self._zz_intra_orbital(phi=z2, P=Q_)

                self._apply_micro_echo((P, Q), eta2, lambda P=P, Q=Q: diag_s2(P, Q))

            # Ubridge per CAS orbital with weights
            for P in self.cas_orbs:
                ThetaP = params[bridge_indices[P]["Theta"]]
                LambdaP = params[bridge_indices[P]["Lambda"]]
                for (Q, w_hat) in self.bridge_neighbors.get(P, []):
                    angle_host = ThetaP * w_hat
                    # Off-diagonal bridge XY
                    self._xy_spin_restricted(angle=-angle_host, p=P, q=Q)
                    # Diagonal density with micro-echo
                    def diag_bridge(P_=P, Q_=Q, lam=LambdaP, wh=w_hat):
                        self._zz_spin_restricted(phi=lam * wh, p=P_, q=Q_)

                    self._apply_micro_echo((P, Q), angle_host, lambda P=P, Q=Q: diag_bridge(P, Q))

            # Optional Udimer before UA
            if dimer_slices[ell] is not None and self.dimer_pair is not None:
                a, b = self.dimer_pair
                chi = params[dimer_slices[ell]["chi"]]  # type: ignore
                nu = params[dimer_slices[ell]["nu"]]  # type: ignore
                # e^{-i (chi/2) Σ_s (XbXa+YbYa)} ≈ spin-restricted XY with angle chi/2
                self._xy_spin_restricted(angle=-0.5 * chi, p=a, q=b)
                # e^{i nu (n_b↑n_b↓ + n_a↑n_a↓)} via ZZ within orbitals
                self._zz_intra_orbital(phi=nu, P=a)
                self._zz_intra_orbital(phi=nu, P=b)

            # UA(θℓ): even then odd
            ua_map: Dict[Tuple[int, int], float] = {}
            t_start_e, t_cnt_e = theta_slices[ell]["even"]
            theta_even = [params[t_start_e + i] for i in range(t_cnt_e)]
            ua_map.update(self._apply_xy_matching(self.even_pairs, theta_even))
            t_start_o, t_cnt_o = theta_slices[ell]["odd"]
            theta_odd = [params[t_start_o + i] for i in range(t_cnt_o)]
            ua_map.update(self._apply_xy_matching(self.odd_pairs, theta_odd))

            # Second Jastrow in the same layer
            self._apply_jastrow_layer(lambdas=lambdas, ub_map=ub_map, ua_map=ua_map, ell=ell, params=params)

    # ---------- subroutines ----------
    def _apply_jastrow_layer(
        self,
        lambdas: List[float],
        ub_map: Optional[Dict[Tuple[int, int], float]],
        ua_map: Optional[Dict[Tuple[int, int], float]],
        ell: int,
        params: qml.numpy.ndarray,
    ) -> None:
        # Priority host selection: UB -> UA -> if CAS shell pair -> use eta1/eta2
        # Retrieve current layer shell etas for fallback
        pair2_slices: List[Dict[str, int]] = self._layout["pair2_slices"]  # type: ignore
        eta1 = params[pair2_slices[ell]["eta1"]]
        eta2 = params[pair2_slices[ell]["eta2"]]
        shell1_set = {tuple(sorted(x)) for x in self.shell1_pairs}
        shell2_set = {tuple(sorted(x)) for x in self.shell2_pairs}

        for b in range(self.BJ):
            lam_b = lambdas[b]
            for (p, q) in self.jastrow_pairs_by_bin.get(b, []):
                pair_key = (min(p, q), max(p, q))
                host_pair: Optional[Tuple[int, int]] = None
                host_theta = 0.0
                if ub_map is not None and pair_key in ub_map:
                    host_pair = pair_key
                    host_theta = ub_map[pair_key]
                elif ua_map is not None and pair_key in ua_map:
                    host_pair = pair_key
                    host_theta = ua_map[pair_key]
                elif pair_key in shell1_set:
                    host_pair = pair_key
                    host_theta = eta1
                elif pair_key in shell2_set:
                    host_pair = pair_key
                    host_theta = eta2

                def diag_j(p_=p, q_=q, lb=lam_b):
                    self._zz_spin_restricted(phi=lb, p=p_, q=q_)

                if host_pair is not None:
                    self._apply_micro_echo(host_pair, host_theta, lambda p=p, q=q: diag_j(p, q))
                else:
                    # bare ZZ if no host available in this layer
                    diag_j(p, q)
