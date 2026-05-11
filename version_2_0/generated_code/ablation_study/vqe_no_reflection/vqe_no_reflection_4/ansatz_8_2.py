from typing import Dict, List, Optional, Tuple, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ERDMENDAnsatz(BaseVQEAnsatz):
    """EchoRevert with Dual‑Anchored Micro‑Echoes (CAS‑anchored and Exchange‑anchored), No Dimers by Default.

    Per layer: UB(φℓ) → UJ(λ, anchored to UB) → Upair2(ηℓ,ζℓ; two shells, CAS‑anchored echoes) →
    Ubridge(ΘP,ΛP; CAS‑anchored echoes) → UA(θℓ) → UJ(λ, anchored to UA). Prepend Ugem.

    Defaults target robust accuracy on typical molecules while keeping identity at zero angles.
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
        enable_conditional_dimer: bool = False,
        cas_spatial: Optional[int] = None,
        micro_echo: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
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

        # Spin indexing helpers (alpha then beta for each spatial orbital)
        self._alpha = lambda s: 2 * s
        self._beta = lambda s: 2 * s + 1

        # RHF electron counts
        self.n_occ_spin: int = max(0, min(self.n_spin_orb, int(self.n_electrons)))
        self.n_occ_spatial: int = max(0, min(self.n_spatial, self.n_occ_spin // 2))

        # CAS selection by counts (window around HOMO/LUMO)
        if cas_spatial is None:
            if self.n_spatial <= 2:
                cas_m = 1
            else:
                upper = max(1, self.n_spatial // 2)
                base = max(4, self.n_spatial // 3)
                cas_m = max(1, min(base, upper))
        else:
            cas_m = max(1, min(int(cas_spatial), self.n_spatial))
        start_cas = max(0, min(self.n_spatial - cas_m, self.n_occ_spatial - cas_m // 2))
        self.cas_orbs: List[int] = list(range(start_cas, start_cas + cas_m))
        self.mCAS: int = len(self.cas_orbs)
        self.env_orbs: List[int] = [s for s in range(self.n_spatial) if s not in self.cas_orbs]

        # CAS shells (nearest and next-nearest by index)
        self.shell1_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in self.cas_orbs if s + 1 in self.cas_orbs]
        self.shell2_pairs: List[Tuple[int, int]] = [(s, s + 2) for s in self.cas_orbs if s + 2 in self.cas_orbs]

        # Bridge neighbors per CAS orbital, distance-weighted and normalized
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        for P in self.cas_orbs:
            cand = sorted(self.env_orbs, key=lambda q: abs(q - P))
            chosen = cand[: self.kbridge] if self.kbridge > 0 else []
            ws = []
            for Q in chosen:
                d = abs(P - Q)
                w = (1.0 / (d + 1.0)) + 0.3 * math.exp(-float(d) / max(1e-12, self.sigma_bridge))
                ws.append(w)
            s = sum(ws) if ws else 1.0
            self.bridge_neighbors[P] = [(q, (w / s)) for q, w in zip(chosen, ws)]

        # Jastrow pair set across chain, binned by distance
        self.jastrow_pairs_by_bin: Dict[int, List[Tuple[int, int]]] = {}
        max_dist = max(1, self.n_spatial - 1)
        bin_w = max(1, math.ceil(max_dist / self.BJ))
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                d = q - p
                b = min(self.BJ - 1, (d - 1) // bin_w)
                self.jastrow_pairs_by_bin.setdefault(b, []).append((p, q))

        # Dimers disabled by default; trigger only if enabled and strict small-CAS
        self.use_dimer: bool = bool(enable_conditional_dimer) and (
            self.n_electrons <= 2 or self.mCAS == 1
        )
        self.dimer_pair: Optional[Tuple[int, int]] = None
        if self.use_dimer and self.n_spatial >= 2:
            o = max(0, self.n_occ_spatial - 1)
            v = min(self.n_spatial - 1, self.n_occ_spatial)
            if o != v:
                self.dimer_pair = (min(o, v), max(o, v))

        # Even/odd matchings for UB/UA
        self.even_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in range(0, self.n_spatial - 1, 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in range(1, self.n_spatial - 1, 2)]

        # Parameter layout
        self._layout = self._build_param_layout()
        self.n_params: int = self._layout["n_params"]  # number of trainable parameters

    def _build_param_layout(self) -> Dict[str, object]:
        idx = 0
        layout: Dict[str, object] = {}

        # UB(φ) per layer
        phi_slices: List[Dict[str, Tuple[int, int]]] = []
        for _ in range(self.L):
            sl_e = (idx, len(self.even_pairs))
            idx += len(self.even_pairs)
            sl_o = (idx, len(self.odd_pairs))
            idx += len(self.odd_pairs)
            phi_slices.append({"even": sl_e, "odd": sl_o})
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

        # Bridges per CAS orbital: Theta_P, Lambda_P (shared across layers)
        bridge_indices: Dict[int, Dict[str, int]] = {}
        for P in self.cas_orbs:
            Theta = idx
            Lambda = idx + 1
            idx += 2
            bridge_indices[P] = {"Theta": Theta, "Lambda": Lambda}
        layout["bridge_indices"] = bridge_indices

        # UA(θ) per layer
        theta_slices: List[Dict[str, Tuple[int, int]]] = []
        for _ in range(self.L):
            sl_e = (idx, len(self.even_pairs))
            idx += len(self.even_pairs)
            sl_o = (idx, len(self.odd_pairs))
            idx += len(self.odd_pairs)
            theta_slices.append({"even": sl_e, "odd": sl_o})
        layout["theta_slices"] = theta_slices

        # Optional dimer per layer (chi, nu)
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

        # Geminal Kref pairs: (gamma, delta)
        geminal_slices: List[Dict[str, int]] = []
        for _ in range(self.Kref):
            gamma = idx
            delta = idx + 1
            idx += 2
            geminal_slices.append({"gamma": gamma, "delta": delta})
        layout["geminal_slices"] = geminal_slices

        layout["n_params"] = idx
        return layout

    # ----- gate helpers -----
    def _xy_spin_restricted(self, angle: float, p: int, q: int) -> None:
        qml.SingleExcitation(phi=angle, wires=[self._alpha(p), self._alpha(q)])
        qml.SingleExcitation(phi=angle, wires=[self._beta(p), self._beta(q)])

    def _zz_spin_restricted(self, phi: float, p: int, q: int) -> None:
        qml.IsingZZ(phi=phi, wires=[self._alpha(p), self._alpha(q)])
        qml.IsingZZ(phi=phi, wires=[self._beta(p), self._beta(q)])

    def _zz_intra_orbital(self, phi: float, P: int) -> None:
        qml.IsingZZ(phi=phi, wires=[self._alpha(P), self._beta(P)])

    def _apply_xy_matching(self, pairs: List[Tuple[int, int]], angles: List[float]) -> Dict[Tuple[int, int], float]:
        host: Dict[Tuple[int, int], float] = {}
        for (p, q), a in zip(pairs, angles):
            self._xy_spin_restricted(angle=a, p=p, q=q)
            host[(min(p, q), max(p, q))] = a  # avoid casting to float to keep autograd compatibility
        return host

    def _apply_micro_echo(self, host_pair: Tuple[int, int], theta_host, body: callable) -> None:
        # Always perform echo when enabled to avoid dtype/ArrayBox issues in conditionals
        if self.micro_echo:
            p, q = host_pair
            self._xy_spin_restricted(angle=-0.5 * theta_host, p=p, q=q)
            body()
            self._xy_spin_restricted(angle=+0.5 * theta_host, p=p, q=q)
        else:
            body()

    # ----- circuit -----
    def circuit(self, params: qml.numpy.ndarray) -> None:
        # RHF reference
        for w in range(self.n_occ_spin):
            qml.X(wires=w)

        # Unitary geminal seed Ugem on frontier O–V pairs
        gem_slices: List[Dict[str, int]] = self._layout["geminal_slices"]  # type: ignore
        occ_spats = [i for i in range(self.n_occ_spatial)]
        virt_spats = [i for i in range(self.n_occ_spatial, self.n_spatial)]
        for k, sl in enumerate(gem_slices):
            if k < len(occ_spats) and k < len(virt_spats):
                O = occ_spats[max(0, len(occ_spats) - 1 - k)]
                V = virt_spats[min(k, len(virt_spats) - 1)]
                gamma = params[sl["gamma"]]
                delta = params[sl["delta"]]
                qml.DoubleExcitation(phi=gamma, wires=[self._alpha(O), self._beta(O), self._alpha(V), self._beta(V)])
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

        for ell in range(self.L):
            # UB(φℓ): even then odd
            ub_map: Dict[Tuple[int, int], float] = {}
            s, c = phi_slices[ell]["even"]
            ub_map.update(self._apply_xy_matching(self.even_pairs, [params[s + i] for i in range(c)]))
            s, c = phi_slices[ell]["odd"]
            ub_map.update(self._apply_xy_matching(self.odd_pairs, [params[s + i] for i in range(c)]))

            # First Jastrow, exchange-anchored to UB
            self._apply_jastrow_anchor(lambdas=lambdas, host_map=ub_map)

            # Upair2 with CAS-anchored micro-echoes
            eta1 = params[pair2_slices[ell]["eta1"]]
            zeta1 = params[pair2_slices[ell]["zeta1"]]
            eta2 = params[pair2_slices[ell]["eta2"]]
            zeta2 = params[pair2_slices[ell]["zeta2"]]
            for (P, Q) in self.shell1_pairs:
                # off-diagonal XY
                self._xy_spin_restricted(angle=-eta1, p=P, q=Q)
                # echoed diagonal on P and Q
                def diag_s1(P_=P, Q_=Q, z=zeta1):
                    self._zz_intra_orbital(phi=z, P=P_)
                    self._zz_intra_orbital(phi=z, P=Q_)
                self._apply_micro_echo((P, Q), eta1, lambda P=P, Q=Q: diag_s1(P, Q))
            for (P, Q) in self.shell2_pairs:
                self._xy_spin_restricted(angle=-eta2, p=P, q=Q)
                def diag_s2(P_=P, Q_=Q, z=zeta2):
                    self._zz_intra_orbital(phi=z, P=P_)
                    self._zz_intra_orbital(phi=z, P=Q_)
                self._apply_micro_echo((P, Q), eta2, lambda P=P, Q=Q: diag_s2(P, Q))

            # Ubridge with CAS-anchored micro-echoes
            for P in self.cas_orbs:
                ThetaP = params[bridge_indices[P]["Theta"]]
                LambdaP = params[bridge_indices[P]["Lambda"]]
                for (Q, w_hat) in self.bridge_neighbors.get(P, []):
                    host_angle = ThetaP * w_hat
                    # off-diagonal XY
                    self._xy_spin_restricted(angle=-host_angle, p=P, q=Q)
                    # echoed ZZ density
                    def diag_bridge(P_=P, Q_=Q, lam=LambdaP, wh=w_hat):
                        self._zz_spin_restricted(phi=lam * wh, p=P_, q=Q_)
                    self._apply_micro_echo((P, Q), host_angle, lambda P=P, Q=Q: diag_bridge(P, Q))

            # Optional dimers (disabled by default)
            if dimer_slices[ell] is not None and self.dimer_pair is not None:
                a, b = self.dimer_pair
                chi = params[dimer_slices[ell]["chi"]]  # type: ignore
                nu = params[dimer_slices[ell]["nu"]]  # type: ignore
                self._xy_spin_restricted(angle=-0.5 * chi, p=a, q=b)
                self._zz_intra_orbital(phi=nu, P=a)
                self._zz_intra_orbital(phi=nu, P=b)

            # UA(θℓ): even then odd
            ua_map: Dict[Tuple[int, int], float] = {}
            s, c = theta_slices[ell]["even"]
            ua_map.update(self._apply_xy_matching(self.even_pairs, [params[s + i] for i in range(c)]))
            s, c = theta_slices[ell]["odd"]
            ua_map.update(self._apply_xy_matching(self.odd_pairs, [params[s + i] for i in range(c)]))

            # Second Jastrow, exchange-anchored to UA
            self._apply_jastrow_anchor(lambdas=lambdas, host_map=ua_map)

    # ----- subroutine -----
    def _apply_jastrow_anchor(
        self,
        lambdas: List[float],
        host_map: Dict[Tuple[int, int], float],
    ) -> None:
        for b in range(self.BJ):
            lam_b = lambdas[b]
            for (p, q) in self.jastrow_pairs_by_bin.get(b, []):
                key = (min(p, q), max(p, q))
                def body(p_=p, q_=q, lb=lam_b):
                    self._zz_spin_restricted(phi=lb, p=p_, q=q_)
                if key in host_map:
                    theta_host = host_map[key]
                    self._apply_micro_echo(key, theta_host, lambda p=p, q=q: body(p, q))
                else:
                    body(p, q)
