"""Single exciton-biexciton quantum dot - gold nanospheroid hybrid.

Units: time in ps, rates and Rabi frequencies in ps^-1, lengths in nm.
State vector (real, length 8):
    [Re r12, Im r12, Re r23, Im r23, Re r13, Im r13, r11, r22]
Local field at the dot (rotating frame): Om_t = Om + G * P,  P = r21 + r32.
"""
import numpy as np
from scipy.integrate import quad

# ---------------------------------------------------------------- constants
E_CHARGE = 1.602176634e-19
HBAR = 1.054571817e-34
EPS0 = 8.8541878128e-12

# Johnson & Christy (1972), gold at 0.4959 um (hbar*omega = 2.50 eV): n=1.04, k=1.833
N_AU, K_AU = 1.04, 1.833
EPS_AU = (N_AU + 1j * K_AU) ** 2          # relative permittivity


# ---------------------------------------------------------------- geometry
def depol_polar(q):
    """Depolarization factor along the polar (symmetry) axis of a spheroid with
    aspect ratio q = a/b (a polar, b equatorial semiaxis)."""
    a, b = q, 1.0
    f = lambda s: 1.0 / ((s + a * a) ** 1.5 * (s + b * b))
    val, _ = quad(f, 0, np.inf, limit=200)
    return 0.5 * a * b * b * val


def depol(q, orientation):
    """orientation = 'par': polar axis parallel to the field (and hybrid axis);
    'perp': polar axis perpendicular to the field."""
    xp = depol_polar(q)
    return xp if orientation == "par" else 0.5 * (1.0 - xp)


def gamma_factor(xi, eps_m=EPS_AU, eps_env=1.0):
    return (eps_m - eps_env) / (3 * xi * eps_m + 3 * (1 - xi) * eps_env)


# ---------------------------------------------------------------- parameters
class Params:
    """Material, geometric and optical parameters of one hybrid."""

    def __init__(self, q=1.5, orientation="par", b=7.5, R=13.0,
                 mu_enm=0.65, eps_S=6.0, eps_env=1.0, s_alpha=2.0,
                 Delta=0.0, EB=0.0, gam12=1/300, gam23=1/300, gam13=1/300,
                 Gam21=1/800, Gam32=1/800):
        self.q, self.orientation, self.b, self.R = q, orientation, b, R
        self.a = q * b
        self.Delta, self.EB = Delta, EB                 # EB means E_B/hbar in ps^-1
        self.gam12, self.gam23, self.gam13 = gam12, gam23, gam13
        self.Gam21, self.Gam32 = Gam21, Gam32
        self.eps_env, self.s_alpha = eps_env, s_alpha
        self.xi = depol(q, orientation)
        self.gamma = gamma_factor(self.xi, eps_env=eps_env)
        self.eps_effS = (2 * eps_env + eps_S) / (3 * eps_env)
        mu = mu_enm * E_CHARGE * 1e-9                   # C m
        vol = self.a * b * b                            # nm^3 (a b^2)
        self.eta = s_alpha * self.gamma * vol / R ** 3
        # self-action constant G (s^-1 -> ps^-1)
        G_si = (s_alpha ** 2 * self.gamma * vol * 1e-27 * mu ** 2
                / (4 * np.pi * EPS0 * eps_env * HBAR * self.eps_effS ** 2 * (R * 1e-9) ** 6))
        self.G = G_si * 1e-12
        self._mu = mu

    def kappa(self, r0):
        """Dot-dot dipolar constant (ps^-1) for reference distance r0 (nm)."""
        k_si = self._mu ** 2 / (4 * np.pi * EPS0 * self.eps_env * HBAR
                                * self.eps_effS ** 2 * (r0 * 1e-9) ** 3)
        return k_si * 1e-12

    def c(self, r0):
        """Complex inter-hybrid coupling prefactor c = kappa (1+eta)^2."""
        return self.kappa(r0) * (1 + self.eta) ** 2


# ---------------------------------------------------------------- dynamics
def rhs(y, Om_t, p):
    """Right-hand side of the density-matrix equations at given local field Om_t.
    y may have shape (8,) or (8, N) with Om_t of shape () or (N,)."""
    r12 = y[0] + 1j * y[1]
    r23 = y[2] + 1j * y[3]
    r13 = y[4] + 1j * y[5]
    r11, r22 = y[6], y[7]
    Oc = np.conj(Om_t)
    d12 = 1j * p.Delta * r12 - 1j * Oc * (r11 - r22) - 1j * Om_t * r13 - p.gam12 * r12
    d23 = (1j * (p.Delta + p.EB) * r23 - 1j * Oc * (2 * r22 + r11 - 1)
           + 1j * Om_t * r13 - p.gam23 * r23)
    d13 = 1j * (2 * p.Delta + p.EB) * r13 + 1j * Oc * (r23 - r12) - p.gam13 * r13
    d11 = np.real(1j * Oc * np.conj(r12) - 1j * Om_t * r12) + p.Gam21 * r22
    d22 = (np.real(1j * Oc * (np.conj(r23) - np.conj(r12)) - 1j * Om_t * (r23 - r12))
           + p.Gam32 * (1 - r11 - r22) - p.Gam21 * r22)
    return np.array([d12.real, d12.imag, d23.real, d23.imag,
                     d13.real, d13.imag, d11, d22])


def polarization(y):
    """P = r21 + r32 = conj(r12 + r23)."""
    return (y[0] - 1j * y[1]) + (y[2] - 1j * y[3])


def linear_parts(Om_t, p):
    """For fixed Om_t the rhs is affine: rhs(y) = A y + c0. Return (A, c0)."""
    c0 = rhs(np.zeros(8), Om_t, p)
    A = np.empty((8, 8))
    for k in range(8):
        e = np.zeros(8); e[k] = 1.0
        A[:, k] = rhs(e, Om_t, p) - c0
    return A, c0


def steady_state(Om_t, p):
    """Steady state of the dot driven by a fixed local field Om_t."""
    A, c0 = linear_parts(Om_t, p)
    return np.linalg.solve(A, -c0), A


def response(Om_t, p):
    """F(Om_t): stationary polarization P at fixed local field."""
    y, _ = steady_state(Om_t, p)
    return polarization(y)


def B_matrix(z, y, Om_t, p, h=1e-7):
    """Real 8x8 matrix B(z): effect on rhs of a polarization change multiplied by z."""
    D = np.empty((8, 2))                       # d rhs / d(Re Om_t, Im Om_t)
    D[:, 0] = (rhs(y, Om_t + h, p) - rhs(y, Om_t - h, p)) / (2 * h)
    D[:, 1] = (rhs(y, Om_t + 1j * h, p) - rhs(y, Om_t - 1j * h, p)) / (2 * h)
    Z = np.array([[z.real, -z.imag], [z.imag, z.real]])
    Q = np.zeros((2, 8))                       # d(Re P, Im P)/dy
    Q[0, 0] = Q[0, 2] = 1.0
    Q[1, 1] = Q[1, 3] = -1.0
    return D @ Z @ Q


def growth_rate(z, y, Om_t, A, p):
    """Lambda(z) = max Re spec[A + B(z)] at the given steady state."""
    return np.max(np.linalg.eigvals(A + B_matrix(z, y, Om_t, p)).real)


# ---------------------------------------------------------------- S-curve
def s_curve(p, x_grid, G_eff=None):
    """Parametric steady-state curve of a single hybrid (or of a homogeneous
    lattice state with renormalized feedback G_eff = G + c*sigma).
    The equations are U(1)-covariant, so F(x e^{i phi}) = e^{i phi} F(x) and the
    local field can be taken real, Om_t = x > 0.
    Returns |Om_0|(x) and the stability growth rate along the curve."""
    Geff = p.G if G_eff is None else G_eff
    Om0 = np.empty_like(x_grid)
    lam = np.empty_like(x_grid)
    for n, x in enumerate(x_grid):
        y, A = steady_state(x, p)
        F = polarization(y)
        Om = x - Geff * F                         # external field Om = Om0 (1+eta)
        Om0[n] = abs(Om) / abs(1 + p.eta)
        lam[n] = growth_rate(Geff, y, x, A, p)
    return Om0, lam
