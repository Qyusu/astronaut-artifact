import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class PCCZTriMixFeatureMap(BaseFeatureMap):
    """PCCZ-TriMix feature map.

    Device-agnostic, number-theoretic CZ/ZZ/CCZ TriMix with linear data upload and
    deterministic projection alternation.

    Args:
        n_qubits (int): number of qubits
        k (int, optional): number of Paley steps per A/C layer. Defaults to 3.
        gamma_zz (float, optional): ZZ strength parameter (radians). Defaults to np.pi/8.
        theta_ccz (float, optional): CCZ phase parameter (radians). Defaults to np.pi/8.
        tau_max (float, optional): maximum CCZ triple density (fraction of Q). Defaults to 1/6.
        lambda_att (float, optional): depth attenuation factor per upload block. Defaults to 0.99.
        M_ccz (int, optional): inject CCZ every M blocks. Defaults to 2.
        alpha_x (float, optional): RX scale for X-pass. Defaults to np.pi/2.
        beta_x (float, optional): RZ scale for X-pass. Defaults to np.pi/2.
        alpha_y (float, optional): RY scale for Y-pass. Defaults to np.pi/np.sqrt(2).
        beta_y (float, optional): RZ scale for Y-pass. Defaults to np.pi/np.sqrt(3).
        epsilon (float, optional): Legendre micro-dither amplitude. Defaults to 0.125.
    """

    def __init__(
        self,
        n_qubits: int,
        k: int = 3,
        gamma_zz: float = float(np.pi / 8.0),
        theta_ccz: float = float(np.pi / 8.0),
        tau_max: float = 1.0 / 6.0,
        lambda_att: float = 0.99,
        M_ccz: int = 2,
        alpha_x: float = float(np.pi / 2.0),
        beta_x: float = float(np.pi / 2.0),
        alpha_y: float = float(np.pi / np.sqrt(2.0)),
        beta_y: float = float(np.pi / np.sqrt(3.0)),
        epsilon: float = 0.125,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # Hyperparameters
        self.k: int = int(k)
        self.gamma_zz: float = float(gamma_zz)
        self.theta_ccz: float = float(theta_ccz)
        self.tau_max: float = float(tau_max)
        self.lambda_att: float = float(lambda_att)
        self.M_ccz: int = int(M_ccz)
        self.alpha_x: float = float(alpha_x)
        self.beta_x: float = float(beta_x)
        self.alpha_y: float = float(alpha_y)
        self.beta_y: float = float(beta_y)
        self.epsilon: float = float(epsilon)

        # Fixed global constants (device-agnostic)
        self.P0: int = 4999  # large prime, 1 mod 4
        self.PZ: int = 227   # Legendre symbol prime for Z dither
        self.PR: int = 229   # Legendre symbol prime for R dither
        self.shift_A: int = 1
        self.shift_C: int = 2
        # Alternating affine projection parameters (independent of Q)
        self.affine_params_odd: Tuple[int, int] = (3, 1)
        self.affine_params_even: Tuple[int, int] = (5, 7)
        # XY mixer strength (brickwork)
        self.xy_theta: float = float(np.pi / 8.0)

        # Precompute Paley residues/non-residues and spaced selections
        qr_list, nqr_list = self._compute_quadratic_residue_lists(p=self.P0)
        self.S_A: List[int] = self._spaced_select(lst=qr_list, k=self.k, shift=self.shift_A)
        self.S_C: List[int] = self._spaced_select(lst=nqr_list, k=self.k, shift=self.shift_C)
        # CCZ step seeds: spaced picks from union (conservative small set size = 2)
        union_list = qr_list  # deterministic base
        self.S_T_base: List[int] = self._spaced_select(lst=union_list, k=min(2, max(1, self.k)), shift=3)

    # ---------------------------- helpers ---------------------------------
    def _compute_quadratic_residue_lists(self, p: int) -> Tuple[List[int], List[int]]:
        # QR and NQR modulo p (exclude 0), sorted ascending
        residues = set()
        for r in range(1, p):
            residues.add((r * r) % p)
        if 0 in residues:
            residues.remove(0)
        qr = sorted(list(residues))
        all_nonzero = set(range(1, p))
        nqr = sorted(list(all_nonzero - residues))
        return qr, nqr

    def _spaced_select(self, lst: List[int], k: int, shift: int) -> List[int]:
        if k <= 0:
            return []
        n = len(lst)
        out: List[int] = []
        for m in range(k):
            idx = int(round(m * n / k + shift)) % n
            out.append(lst[idx])
        # ensure uniqueness
        dedup = []
        seen = set()
        for s in out:
            if s not in seen:
                dedup.append(s)
                seen.add(s)
        return dedup

    def _legendre(self, a: int, p: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 1
        val = pow(a_mod, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _apply_all_h(self) -> None:
        for w in range(self.n_qubits):
            qml.H(wires=w)

    def _xy_brickwork(self) -> None:
        # First sublayer: even pairs (0,1), (2,3), ...
        for j in range(0, self.n_qubits - 1, 2):
            qml.IsingXX(phi=2 * self.xy_theta, wires=[j, j + 1])
            qml.IsingYY(phi=2 * self.xy_theta, wires=[j, j + 1])
        # Second sublayer: odd pairs (1,2), (3,4), ...
        for j in range(1, self.n_qubits - 1, 2):
            qml.IsingXX(phi=2 * self.xy_theta, wires=[j, j + 1])
            qml.IsingYY(phi=2 * self.xy_theta, wires=[j, j + 1])

    def _paley_pairs(self, steps: List[int], affine: Tuple[int, int]) -> List[Tuple[int, int]]:
        # Deterministic pair set from Paley steps projected to Q wires with affine per-wire offset
        c, d = affine
        pairs = []
        seen = set()
        Q = self.n_qubits
        delta = [(c * j + d) % self.P0 % Q for j in range(Q)]
        for s in steps:
            s_mod = s % Q
            if s_mod == 0:
                continue
            for j in range(Q):
                k = (j + (s_mod + delta[j]) % Q) % Q
                if k == j:
                    continue
                a, b = (j, k) if j < k else (k, j)
                if a == b:
                    continue
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                pairs.append((a, b))
        return pairs

    def _apply_UA(self, affine: Tuple[int, int]) -> None:
        for (a, b) in self._paley_pairs(self.S_A, affine):
            qml.CZ(wires=[a, b])

    def _apply_UC(self, affine: Tuple[int, int], att: float) -> None:
        phi = 2.0 * att * self.gamma_zz
        for (a, b) in self._paley_pairs(self.S_C, affine):
            qml.IsingZZ(phi=phi, wires=[a, b])

    def _pack_ccz_triples(self, steps: List[int]) -> List[Tuple[int, int, int]]:
        Q = self.n_qubits
        cap = int(np.floor(self.tau_max * Q))
        if cap <= 0:
            return []
        used = set()
        triples: List[Tuple[int, int, int]] = []
        for s in steps:
            step = s % Q
            if step == 0:
                continue
            for j in range(Q):
                a = j
                b = (j + step) % Q
                c = (j + 2 * step) % Q
                if len({a, b, c}) < 3:
                    continue
                if a in used or b in used or c in used:
                    continue
                triples.append((a, b, c))
                used.update([a, b, c])
                if len(triples) >= cap:
                    return triples
        return triples

    def _apply_param_ccz_phase(self, triple: Tuple[int, int, int], theta: float) -> None:
        # Implements exp(-i theta |111><111|) on wires (a,b,c)
        a, b, c = triple
        # Single-qubit Z terms: e^{+i theta/8 Z} => RZ(-theta/4)
        rz_single = -theta / 4.0
        qml.RZ(phi=rz_single, wires=a)
        qml.RZ(phi=rz_single, wires=b)
        qml.RZ(phi=rz_single, wires=c)
        # Pairwise ZZ terms: e^{-i theta/8 Z_i Z_j} => IsingZZ(phi=theta/4)
        zz_phi = theta / 4.0
        qml.IsingZZ(phi=zz_phi, wires=[a, b])
        qml.IsingZZ(phi=zz_phi, wires=[a, c])
        qml.IsingZZ(phi=zz_phi, wires=[b, c])
        # 3-body term: e^{+i theta/8 Z_a Z_b Z_c} => via parity collection on c and RZ(-theta/4)
        qml.CNOT(wires=[a, c])
        qml.CNOT(wires=[b, c])
        qml.RZ(phi=-theta / 4.0, wires=c)
        qml.CNOT(wires=[b, c])
        qml.CNOT(wires=[a, c])
        # Global phase e^{-i theta/8} ignored

    def _apply_UCCZ(self, att: float) -> None:
        theta_eff = att * self.theta_ccz
        triples = self._pack_ccz_triples(self.S_T_base)
        for tri in triples:
            self._apply_param_ccz_phase(triple=tri, theta=theta_eff)

    def _upload_pass(self, x: np.ndarray, pass_type: str, L: int, block_offset: int) -> int:
        # Returns updated global block count (incremented by L)
        F = int(len(x))
        Q = self.n_qubits
        block_idx_global = block_offset
        for layer in range(L):
            # Data upload (linear, with deterministic Legendre micro-dither)
            for j in range(Q):
                f = layer * Q + j
                if f >= F:
                    continue
                # Legendre micro-dither symbols in {+1, -1}
                sZ = self._legendre(a=f, p=self.PZ)
                sR = self._legendre(a=f, p=self.PR)
                if pass_type == 'X':
                    qml.RZ(phi=self.beta_x * (1.0 + self.epsilon * sZ) * float(x[f]), wires=j)
                    qml.RX(phi=self.alpha_x * (1.0 + self.epsilon * sR) * float(x[f]), wires=j)
                else:  # 'Y'
                    qml.RZ(phi=self.beta_y * (1.0 + self.epsilon * sZ) * float(x[f]), wires=j)
                    qml.RY(phi=self.alpha_y * (1.0 + self.epsilon * sR) * float(x[f]), wires=j)
                # S/T scrambler on uploaded wires
                if (j % 2) == 0:
                    qml.S(wires=j)
                else:
                    qml.T(wires=j)

            # Projection alternation parameters for this block
            affine = self.affine_params_odd if ((block_idx_global + 1) % 2 == 1) else self.affine_params_even
            att = self.lambda_att ** (block_idx_global)  # depth attenuation

            # TriMix sequence: A -> H -> B -> H -> C(att) -> H -> [CCZ(att) every M blocks] -> H
            self._apply_UA(affine=affine)
            self._apply_all_h()
            self._xy_brickwork()
            self._apply_all_h()
            self._apply_UC(affine=affine, att=att)
            self._apply_all_h()
            if self.M_ccz > 0 and ((block_idx_global + 1) % self.M_ccz == 0):
                self._apply_UCCZ(att=att)
                self._apply_all_h()

            block_idx_global += 1
        return block_idx_global

    # ---------------------------- main API ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PCCZ-TriMix quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (F,), F can be any positive integer.
        """
        x = np.asarray(x).ravel()
        F = int(len(x))
        Q = self.n_qubits
        if Q <= 0:
            return
        L = int(np.ceil(F / Q))  # layers per pass (X and Y)

        # Two-pass upload: X then Y
        block_idx = 0
        block_idx = self._upload_pass(x=x, pass_type='X', L=L, block_offset=block_idx)
        _ = self._upload_pass(x=x, pass_type='Y', L=L, block_offset=block_idx)
