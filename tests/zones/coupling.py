"""Compares coarse/fine coupling variants for i psi_t = -1/2 lap psi + g|psi|^2 psi (RK4, 5-point).

Cell-centred ratio-2 refinement, one square patch, periodic base. The fine ring is wide enough
that the update never has to be fed at stage level: ring = refill * 4 cells for RK4.
Reference: uniform grid at the fine resolution with the fine time step.
"""
import sys
import numpy as np

L = 20.0
G = 1.0


def lap(u, h):
    return (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4 * u) / h**2


def rhs(u, h):
    return 0.5j * lap(u, h) - 1j * G * np.abs(u) ** 2 * u


def rk4(u, h, dt):
    k1 = rhs(u, h)
    k2 = rhs(u + dt / 2 * k1, h)
    k3 = rhs(u + dt / 2 * k2, h)
    k4 = rhs(u + dt * k3, h)
    return u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def weights(order):
    """Lagrange weights at offset -1/4 and +1/4 from the parent cell centre."""
    nodes = {1: [0, 1], 3: [-1, 0, 1, 2], 5: [-2, -1, 0, 1, 2, 3]}[order]
    def lag(x):
        return np.array([np.prod([(x - m) / (n - m) for m in nodes if m != n]) for n in nodes])
    right = lag(0.25)
    return (-np.array(nodes), right), (np.array(nodes), right)


def prolong_axis(a, order, axis):
    (ln, lw), (rn, rw) = weights(order)
    left = sum(w * np.roll(a, -n, axis) for n, w in zip(ln, lw))
    right = sum(w * np.roll(a, -n, axis) for n, w in zip(rn, rw))
    return np.stack([left, right], axis + 1).reshape(
        tuple(2 * s if i == axis else s for i, s in enumerate(a.shape)))


def prolong(u, order):
    return prolong_axis(prolong_axis(u, order, 0), order, 1)


def restrict(f, kind):
    if kind == "mean":
        w = {0: .5, 1: .5}
    else:
        w = {-1: -1 / 16, 0: 9 / 16, 1: 9 / 16, 2: -1 / 16}
    for ax in (0, 1):
        g = sum(c * np.roll(f, -n, ax) for n, c in w.items())
        f = g[::2] if ax == 0 else g[:, ::2]
    return f


def coords(n):
    h = L / n
    return -L / 2 + (np.arange(n) + .5) * h


def init(n, case):
    x = coords(n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    if case == "packet":
        return np.exp(-((X + 5) ** 2 + Y**2) / 2) * np.exp(1j * 2.5 * X)
    r2 = X**2 + Y**2
    return (X + 1j * Y) * np.exp(-r2 / 4)


def run(N, case, T, variant, order=3, rkind="mean", half=3.0, cfl=0.5, twoway=True):
    h = L / N
    steps = int(np.ceil(T / (cfl * h * h)))
    dt = T / steps
    u = init(N, case)
    lo, hi = int(round((L / 2 - half) / h)), int(round((L / 2 + half) / h))
    ring = {"taper": 16, "frozen_new": 4, "frozen_old": 4, "linear": 4}[variant]
    pc = ring // 2
    a, b = lo - pc, hi + pc
    pad = 3
    fine = init(2 * N, case)[2 * a:2 * b, 2 * a:2 * b]
    core = slice(ring, ring + 2 * (hi - lo))
    mask = np.ones(fine.shape, bool)
    mask[core, core] = False

    def fill(f, src):
        p = prolong(src[a - pad:b + pad, a - pad:b + pad], order)[2 * pad:-2 * pad, 2 * pad:-2 * pad]
        f[mask] = p[mask]

    mass0 = None
    for _ in range(steps):
        old = u
        new = rk4(u, h, dt)
        if mass0 is None:
            mass0 = (np.abs(u) ** 2).sum()
        for j in range(4):
            if variant == "taper":
                if j == 0:
                    fill(fine, old)
            elif variant == "frozen_new":
                fill(fine, new)
            elif variant == "frozen_old":
                fill(fine, old)
            else:
                fill(fine, old + (new - old) * (j / 4))
            fine = rk4(fine, h / 2, dt / 4)
        u = new
        if twoway:
            src = fine.copy()
            if rkind != "mean":
                fill(src, new)
            r = restrict(src, rkind)
            u[lo:hi, lo:hi] = r[pc:pc + hi - lo, pc:pc + hi - lo]
    mass = (np.abs(u) ** 2).sum() / mass0 - 1
    return u, fine[core, core], (lo, hi), mass, steps


def reference(N, case, T, cfl=0.5):
    h = L / (2 * N)
    steps = int(np.ceil(T / (cfl * h * h)))
    v = init(2 * N, case)
    for _ in range(steps):
        v = rk4(v, h, T / steps)
    return v


def rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


if __name__ == "__main__":
    for case, T in (("packet", 4.0), ("vortex", 2.0)):
        for N in (80, 160):
            ref = reference(N, case, T)
            coarse = init(N, case)
            h = L / N
            n = int(np.ceil(T / (.5 * h * h)))
            for _ in range(n):
                coarse = rk4(coarse, h, T / n)
            full = restrict(ref, "o4")
            print(f"== {case} N={N} steps={n}: base only, global err {rel(coarse, full):.3e}", flush=True)
            for variant, order, rk in (("frozen_new", 1, "mean"), ("frozen_new", 3, "mean"), ("linear", 3, "mean"),
                                       ("taper", 3, "mean"), ("taper", 5, "mean"), ("linear", 3, "o4"), ("taper", 3, "o4"), ("taper", 5, "o4")):
                u, f, (lo, hi), m, _ = run(N, case, T, variant, order, rk)
                rf = ref[2 * lo:2 * hi, 2 * lo:2 * hi]
                print(f"  {variant:10s} P{order} R={rk:4s} core err {rel(f, rf):.3e}  global err {rel(u, full):.3e}  mass {m:+.2e}", flush=True)
