from typing import cast, List, Tuple, Optional

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class PCOVSGHEXJMGJRing(BaseVQEAnsatz):
    """PC-OVS-GH-EXJ-MGJ-Ring: Parameter-Compressed Global-Shared Nonlocal with OV-Guarded Seed and EX–J Echo.

    Two-qubit primitives use IsingXY (XY exchange). Alpha/beta spins are tied.

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        L (int, optional): number of echoed layers. Default 2.
        d_exp (Optional[int], optional): nonlocal expander degree. If None, d_exp = min(4, ceil(log2 N)).
        deg_ex (Optional[int], optional): exchange degree cap for shared EX edges. If None, deg_ex = 2 if N<=12 else min(4, max(1, floor(0.1*N))).
        k_gem (int, optional): geminal graph distance cap. Default min(ceil(0.5*N_virt), 6) computed if <0.
        alpha_OV (float, optional): global OV pool budget fraction. Default 0.2.
        K_OV_total (Optional[int], optional): explicit OV seed cap. If None, uses ceil(alpha_OV*N).
        beta_spb (float, optional): ring size fraction for SPB occupied pairs. Default 0.6.
        mixer (str, optional): 'auto'|'expander'|'bf'. Default 'auto'.
        share_mixer_angles (bool, optional): share mixer angles across layers. Default True.
        share_global (bool, optional): share EXJ/MGJ/PairZ across layers. Default True.
        use_beta_phase (bool, optional): include a global beta phase for the nonlocal XY mixer. Default True.
        ov_pairs (Optional[List[Tuple[int,int]]], optional): explicit (occ,virt) spatial pairs for OV seed.
        spb_pairs (Optional[List[Tuple[int,int]]], optional): explicit occupied-pair indices for SPB ring.
        geminal_edges (Optional[List[Tuple[int,int]]], optional): explicit spatial geminal edges.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        d_exp: Optional[int] = None,
        deg_ex: Optional[int] = None,
        k_gem: int = -1,
        alpha_OV: float = 0.2,
        K_OV_total: Optional[int] = None,
        beta_spb: float = 0.6,
        mixer: str = "auto",
        share_mixer_angles: bool = True,
        share_global: bool = True,
        use_beta_phase: bool = True,
        ov_pairs: Optional[List[Tuple[int, int]]] = None,
        spb_pairs: Optional[List[Tuple[int, int]]] = None,
        geminal_edges: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spatial: int = max(0, self.n_qubits // 2)
        nelec: int = self.hamiltonian.get_electrons()
        self.n_occ_spatial: int = min(self.n_spatial, max(0, nelec // 2))
        self.n_virt_spatial: int = max(0, self.n_spatial - self.n_occ_spatial)

        # hyperparameters
        self.L: int = max(1, int(L))
        N = self.n_spatial
        if d_exp is None:
            self.d_exp: int = min(4, int(math.ceil(math.log2(max(2, N))))) if N > 0 else 0
        else:
            self.d_exp = max(0, int(d_exp))
        if deg_ex is None:
            if N <= 12:
                self.deg_ex = 2 if N >= 2 else 0
            else:
                self.deg_ex = min(4, max(1, int(math.floor(0.1 * N))))
        else:
            self.deg_ex = max(0, int(deg_ex))
        if k_gem < 0:
            self.k_gem = min(max(0, int(math.ceil(0.5 * self.n_virt_spatial))), 6)
        else:
            self.k_gem = max(0, int(k_gem))
        self.alpha_OV: float = max(0.0, float(alpha_OV))
        self.beta_spb: float = max(0.0, min(1.0, float(beta_spb)))
        self.mixer_type: str = mixer if mixer in {"auto", "expander", "bf"} else "auto"
        self.share_mixer_angles: bool = bool(share_mixer_angles)
        self.share_global: bool = bool(share_global)
        self.use_beta_phase: bool = bool(use_beta_phase)

        if self.mixer_type == "auto":
            # simple rule: use butterfly above ~12 orbitals
            self.mixer_type = "expander" if N <= 12 else "bf"

        # topology construction
        self.ov_pairs: List[Tuple[int, int]] = (
            ov_pairs if ov_pairs is not None else self._build_default_ov_pairs(K_OV_total)
        )
        self.geminal_edges: List[Tuple[int, int]] = (
            geminal_edges if geminal_edges is not None else self._build_default_geminal_edges()
        )
        self.ex_edges: List[Tuple[int, int]] = self._build_ex_edges()
        self.nn_pairs: List[Tuple[int, int]] = [(s, s + 1) for s in range(max(0, N - 1))]
        self.spb_pairs: List[Tuple[int, int]] = (
            spb_pairs if spb_pairs is not None else self._build_default_spb_pairs()
        )
        self.mixer_edges: List[Tuple[int, int]] = self._build_mixer_edges()

        # parameter indexing (flat vector)
        # order: [seed_OV] [g_pre] [mixer_phi,(beta)] [EXJ(theta,chi)] [MGJ(g,chi)] [pairZ xi] [SPB lambdas]
        p = 0
        self._idx_seed: Optional[Tuple[int, int]] = None
        self._idx_gpre: Optional[int] = None
        self._idx_mixer: Optional[Tuple[int, int]] = None
        self._idx_exj: Optional[Tuple[int, int]] = None
        self._idx_mgj: Optional[Tuple[int, int]] = None
        self._idx_pairz: Optional[Tuple[int, int]] = None
        self._idx_spb: Optional[Tuple[int, int]] = None

        # seed OV
        if len(self.ov_pairs) > 0:
            self._idx_seed = (p, p + len(self.ov_pairs))
            p += len(self.ov_pairs)

        # pre-geminal shared angle
        if len(self.geminal_edges) > 0:
            self._idx_gpre = p
            p += 1

        # mixer parameters
        mix_count = 0
        if len(self.mixer_edges) > 0:
            if self.mixer_type == "expander":
                mix_units = 1  # phi
            else:
                mix_units = 2  # psi1, psi2
            if self.share_mixer_angles:
                mix_count = mix_units
                if self.use_beta_phase:
                    mix_count += 1  # single global beta
            else:
                mix_count = mix_units * self.L
                if self.use_beta_phase:
                    mix_count += self.L
        if mix_count > 0:
            self._idx_mixer = (p, p + mix_count)
            p += mix_count

        # EXJ params
        if len(self.ex_edges) > 0 or len(self.nn_pairs) > 0:
            exj_count = 2 if self.share_global else 2 * self.L
            self._idx_exj = (p, p + exj_count)
            p += exj_count

        # MGJ params
        if len(self.geminal_edges) > 0 or len(self.nn_pairs) > 0:
            mgj_count = 2 if self.share_global else 2 * self.L
            self._idx_mgj = (p, p + mgj_count)
            p += mgj_count

        # Pair-Z
        if self.n_spatial > 0:
            pairz_count = 1 if self.share_global else self.L
            self._idx_pairz = (p, p + pairz_count)
            p += pairz_count

        # SPB lambdas
        if len(self.spb_pairs) > 0:
            self._idx_spb = (p, p + len(self.spb_pairs))
            p += len(self.spb_pairs)

        self.n_params = max(1, p)

    # -------------------- topology helpers --------------------
    def _build_default_ov_pairs(self, K_OV_total: Optional[int]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if self.n_occ_spatial == 0 or self.n_virt_spatial == 0:
            return pairs
        cap = (
            int(math.ceil(self.alpha_OV * self.n_spatial))
            if K_OV_total is None
            else int(max(0, min(self.n_spatial, K_OV_total)))
        )
        # 1 per occupied first
        for o in range(self.n_occ_spatial):
            if len(pairs) >= cap:
                break
            v = self.n_occ_spatial + (o % self.n_virt_spatial)
            pairs.append((o, v))
        # add a few second-choices if room remains
        remaining = max(0, cap - len(pairs))
        if remaining > 0 and self.n_virt_spatial > 1:
            for o in range(self.n_occ_spatial):
                if len(pairs) >= cap:
                    break
                v2 = self.n_occ_spatial + ((o + 1) % self.n_virt_spatial)
                if (o, v2) not in pairs:
                    pairs.append((o, v2))
        return pairs

    def _build_default_geminal_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        N = self.n_spatial
        if N < 2 or self.k_gem <= 0:
            return edges
        seen = set()
        for d in range(1, self.k_gem + 1):
            for s in range(N):
                t = (s + d) % N
                a, b = (s, t) if s < t else (t, s)
                if a != b and (a, b) not in seen:
                    edges.append((a, b))
                    seen.add((a, b))
        return edges

    def _build_ex_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        N = self.n_spatial
        if N < 2 or self.deg_ex <= 0:
            return edges
        seen = set()
        for d in range(1, self.deg_ex + 1):
            for s in range(N):
                t = (s + d) % N
                a, b = (s, t) if s < t else (t, s)
                if a != b and (a, b) not in seen:
                    edges.append((a, b))
                    seen.add((a, b))
        return edges

    def _build_default_spb_pairs(self) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        M = self.n_occ_spatial
        if M < 2:
            return pairs
        K_ring = min(int(math.ceil(1.2 * M / 2.0)), M - 1)
        for i in range(K_ring):
            pairs.append((i, i + 1))
        return pairs

    def _build_mixer_edges(self) -> List[Tuple[int, int]]:
        N = self.n_spatial
        if N < 2:
            return []
        if self.mixer_type == "expander":
            edges: List[Tuple[int, int]] = []
            seen = set()
            for d in range(1, max(1, self.d_exp) + 1):
                for s in range(N):
                    t = (s + d) % N
                    a, b = (s, t) if s < t else (t, s)
                    if a != b and (a, b) not in seen:
                        edges.append((a, b))
                        seen.add((a, b))
            return edges
        else:  # butterfly
            first = [(s, s + 1) for s in range(0, N - 1, 2)]
            second = [(s, s + 1) for s in range(1, N - 1, 2)]
            return list({tuple(sorted(e)) for e in (first + second)})

    # -------------------- wire helpers --------------------
    def _a(self, s: int) -> Optional[int]:
        w = 2 * s
        return w if w < self.n_qubits else None

    def _b(self, s: int) -> Optional[int]:
        w = 2 * s + 1
        return w if w < self.n_qubits else None

    # -------------------- primitives --------------------
    def _xy_beta(self, w1: Optional[int], w2: Optional[int], theta: float, beta: float) -> None:
        if w1 is None or w2 is None:
            return
        if abs(beta) > 0.0:
            qml.RZ(phi=+0.5 * beta, wires=w1)
            qml.RZ(phi=-0.5 * beta, wires=w2)
        qml.IsingXY(phi=theta, wires=[w1, w2])
        if abs(beta) > 0.0:
            qml.RZ(phi=-0.5 * beta, wires=w1)
            qml.RZ(phi=+0.5 * beta, wires=w2)

    def _xy_same_spin(self, s: int, t: int, theta: float, beta: float = 0.0) -> None:
        self._xy_beta(self._a(s), self._a(t), theta, beta)
        self._xy_beta(self._b(s), self._b(t), theta, beta)

    def _zz_same_spin(self, s: int, t: int, chi: float) -> None:
        wa, wb = self._a(s), self._a(t)
        if wa is not None and wb is not None:
            qml.IsingZZ(phi=chi, wires=[wa, wb])
        wa, wb = self._b(s), self._b(t)
        if wa is not None and wb is not None:
            qml.IsingZZ(phi=chi, wires=[wa, wb])

    def _pairZ(self, xi: float) -> None:
        for p in range(self.n_spatial):
            wa, wb = self._a(p), self._b(p)
            if wa is not None and wb is not None:
                qml.IsingZZ(phi=xi, wires=[wa, wb])

    # -------------------- composite blocks --------------------
    def _Jastrow(self, chi: float) -> None:
        for (s, t) in self.nn_pairs:
            self._zz_same_spin(s, t, chi)

    def _EX_shared(self, theta: float) -> None:
        for (s, t) in self.ex_edges:
            self._xy_same_spin(s, t, theta, 0.0)

    def _Geminal(self, g: float) -> None:
        for (p, q) in self.geminal_edges:
            self._xy_same_spin(p, q, g, 0.0)

    def _EXJ_echo(self, theta: float, chi: float) -> None:
        self._EX_shared(theta * 0.5)
        self._Jastrow(chi * 0.5)
        self._EX_shared(-theta)
        self._Jastrow(chi * 0.5)
        self._EX_shared(theta * 0.5)

    def _MGJ_echo(self, g: float, chi: float) -> None:
        self._Geminal(g * 0.5)
        self._Jastrow(chi * 0.5)
        self._Geminal(-g)
        self._Jastrow(chi * 0.5)
        self._Geminal(g * 0.5)

    def _Mixer(self, angles: Tuple[float, ...], beta: float) -> None:
        if len(self.mixer_edges) == 0:
            return
        if self.mixer_type == "expander":
            phi = angles[0]
            for (s, t) in self.mixer_edges:
                self._xy_same_spin(s, t, phi, beta)
        else:
            psi1, psi2 = angles
            first = [(s, s + 1) for s in range(0, self.n_spatial - 1, 2)]
            second = [(s, s + 1) for s in range(1, self.n_spatial - 1, 2)]
            for (s, t) in first:
                self._xy_same_spin(s, t, psi1, beta)
            for (s, t) in second:
                self._xy_same_spin(s, t, psi2, beta)

    def _SPB_ring(self, lambdas: List[float]) -> None:
        for idx, (i, j) in enumerate(self.spb_pairs):
            lam = lambdas[idx] if idx < len(lambdas) else 0.0
            self._xy_same_spin(i, j, lam, 0.0)

    # -------------------- HF + guarded seed --------------------
    def _prepare_hf(self) -> None:
        # closed-shell HF fill
        for o in range(self.n_occ_spatial):
            wa, wb = self._a(o), self._b(o)
            if wa is not None:
                qml.X(wires=wa)
            if wb is not None:
                qml.X(wires=wb)
        # if odd total electron, place one extra alpha
        filled = 2 * self.n_occ_spatial
        nelec = self.hamiltonian.get_electrons()
        if nelec > filled and 2 * self.n_occ_spatial < self.n_qubits:
            qml.X(wires=2 * self.n_occ_spatial)
        # OV-guard: small fixed odd-even then even-odd matchings (non-trainable)
        if self.n_spatial >= 2:
            s1 = 0.05 * math.pi
            s2 = 0.03 * math.pi
            for s in range(0, self.n_spatial - 1, 2):
                self._xy_same_spin(s, s + 1, s1, 0.0)
            for s in range(1, self.n_spatial - 1, 2):
                self._xy_same_spin(s, s + 1, s2, 0.0)

    # -------------------- parameter accessors --------------------
    def _get_mixer_tuple(self, params: qml.numpy.ndarray, ell: int) -> Tuple[Tuple[float, ...], float]:
        if self._idx_mixer is None:
            return (tuple(), 0.0)
        s, _ = self._idx_mixer
        if self.mixer_type == "expander":
            if self.share_mixer_angles:
                phi = params[s]
                beta = params[s + 1] if self.use_beta_phase else 0.0
                return ((phi,), beta)
            else:
                base = s + ell * (1 + (1 if self.use_beta_phase else 0))
                phi = params[base]
                beta = params[base + 1] if self.use_beta_phase else 0.0
                return ((phi,), beta)
        else:  # bf
            if self.share_mixer_angles:
                psi1 = params[s]
                psi2 = params[s + 1]
                beta = params[s + 2] if self.use_beta_phase else 0.0
                return ((psi1, psi2), beta)
            else:
                base = s + ell * (2 + (1 if self.use_beta_phase else 0))
                psi1 = params[base]
                psi2 = params[base + 1]
                beta = params[base + 2] if self.use_beta_phase else 0.0
                return ((psi1, psi2), beta)

    def _get_exj(self, params: qml.numpy.ndarray, ell: int) -> Tuple[float, float]:
        if self._idx_exj is None:
            return (0.0, 0.0)
        s, _ = self._idx_exj
        if self.share_global:
            return (params[s], params[s + 1])
        base = s + 2 * ell
        return (params[base], params[base + 1])

    def _get_mgj(self, params: qml.numpy.ndarray, ell: int) -> Tuple[float, float]:
        if self._idx_mgj is None:
            return (0.0, 0.0)
        s, _ = self._idx_mgj
        if self.share_global:
            return (params[s], params[s + 1])
        base = s + 2 * ell
        return (params[base], params[base + 1])

    def _get_pairz(self, params: qml.numpy.ndarray, ell: int) -> float:
        if self._idx_pairz is None:
            return 0.0
        s, _ = self._idx_pairz
        if self.share_global:
            return params[s]
        return params[s + ell]

    # -------------------- main circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        self._prepare_hf()

        # Seed OV movers
        if self._idx_seed is not None:
            s, e = self._idx_seed
            for k, (o, v) in enumerate(self.ov_pairs):
                theta = params[s + k]
                self._xy_same_spin(o, v, theta, 0.0)

        # Pre-geminal half sweep
        if self._idx_gpre is not None and len(self.geminal_edges) > 0:
            g = params[self._idx_gpre] * 0.5
            self._Geminal(g)

        # Layers
        for ell in range(self.L):
            angles, beta = self._get_mixer_tuple(params, ell)
            if len(angles) > 0:
                self._Mixer(angles, beta)

            theta_ex, chi_ex = self._get_exj(params, ell)
            if len(self.ex_edges) > 0 or len(self.nn_pairs) > 0:
                self._EXJ_echo(theta_ex * 0.5, chi_ex)
                self._EXJ_echo(theta_ex, chi_ex)

            g_mgj, chi_mgj = self._get_mgj(params, ell)
            if len(self.geminal_edges) > 0 or len(self.nn_pairs) > 0:
                self._MGJ_echo(g_mgj, chi_mgj)

            xi = self._get_pairz(params, ell)
            if self.n_spatial > 0:
                self._pairZ(xi)

            if self._idx_spb is not None and len(self.spb_pairs) > 0:
                s_spb, _ = self._idx_spb
                lambdas = [params[s_spb + i] for i in range(len(self.spb_pairs))]
                self._SPB_ring(lambdas)

            if len(self.ex_edges) > 0 or len(self.nn_pairs) > 0:
                self._EXJ_echo(-theta_ex * 0.5, chi_ex)

        # Post-geminal half sweep (palindrome close)
        if self._idx_gpre is not None and len(self.geminal_edges) > 0:
            g = params[self._idx_gpre] * 0.5
            self._Geminal(g)
