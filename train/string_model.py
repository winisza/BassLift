"""Fizyczny model struny basowej: różnice skończone dla sztywnej, tłumionej struny.

Cała fraza na jednej strunie to jedna ciągła symulacja, więc techniki wychodzą z fizyki,
a nie z efektów doklejanych do próbki:
  - slap / pop: struna uderza o progi (bariera pod struną),
  - hammer-on / pull-off / slide: punkt podparcia zmienia się w trakcie drgania,
  - martwa nuta i palm mute: dodatkowe tłumienie na odcinku struny,
  - flażolet: chwilowe dotknięcie węzła.
Schemat za S. Bilbao, „Numerical Sound Synthesis”, rozdz. 7. ~20 ms liczenia na sekundę dźwięku.
"""
import numpy as np
from numba import njit

SR = 32000
LENGTH = 0.864          # m — menzura 34"
ACTION = 1.0            # wysokość struny nad progami = jednostka wychylenia
N_FRETS = 24

# zdarzenia: rodzaj wzbudzenia
PLUCK, PICK, SLAP, POP, HAMMER, PULL, SLIDE, DEAD = range(8)


def grid(f_open, inharm, s0, s1):
    """Najmniejszy stabilny krok siatki dla pustej struny i współczynniki schematu."""
    k = 1.0 / SR
    c = 2 * LENGTH * f_open
    kappa = np.sqrt(inharm) * c * LENGTH / np.pi
    a = c * c * k * k + 4 * s1 * k
    h = np.sqrt((a + np.sqrt(a * a + 16 * kappa ** 2 * k ** 2)) / 2)
    n = int(LENGTH / h)
    h = LENGTH / n
    return n, (c * k / h) ** 2, (kappa * k / h ** 2) ** 2, s0 * k, 2 * s1 * k / h ** 2


@njit(cache=True, fastmath=True)
def _run(n, lam2, mu2, sk, qk, n_samples, ev_t, ev_kind, ev_node, ev_pos, ev_amp, ev_width, ev_damp,
         ev_touch, off_t, fret_nodes, action, pick1, pick2, blend, seed):
    """Zdarzenia posortowane w czasie. ev_node = indeks podparcia (próg), struna drga między nim a mostkiem.
    off_t = chwila wytłumienia nuty (koniec dźwięku)."""
    np.random.seed(seed)
    u = np.zeros(n + 1); u1 = np.zeros(n + 1); u2 = np.zeros(n + 1)
    out = np.zeros(n_samples)
    damp = np.zeros(n + 1)
    e = 0
    ne = len(ev_t)
    stop = 0            # podparcie: węzły <= stop unieruchomione
    muted = True
    touch = -1; touch_until = 0
    off = -1
    ramp_target = 0; ramp_from = 0; ramp_start = 0; ramp_len = 0
    force_t = -1; force_len = 1; force_pos = 0; force_w = 1; force_amp = 0.0; force_kind = 0
    asleep = True       # wygaszona struna: bez liczenia (i bez wolnych liczb zdenormalizowanych)
    for t in range(n_samples):
        while e < ne and ev_t[e] == t:
            kind = ev_kind[e]
            if kind == 6:       # slide: podparcie wędruje do nowego progu
                ramp_from = stop; ramp_target = ev_node[e]; ramp_start = t; ramp_len = max(1, int(ev_width[e]))
            else:
                ramp_len = 0
                new = ev_node[e]
                if kind == 4 or kind == 5:   # hammer / pull: drganie trwa dalej, tylko zmienia długość
                    stop = new
                else:
                    stop = new
                    # palec prawej ręki zatrzymuje strunę przed szarpnięciem
                    for i in range(n + 1):
                        u1[i] *= 0.15; u2[i] *= 0.15
                force_t = t; force_kind = kind; force_amp = ev_amp[e]
                force_pos = int(new + (n - new) * ev_pos[e])
                if kind == 4: force_pos = min(new + 2, n - 2)
                force_w = max(1, int(ev_width[e]))
                force_len = 1
                if kind <= 1 or kind == 5 or kind == 3:
                    # wychylenie trójkątne puszczone w chwili 0
                    p = max(new + 2, min(n - 2, force_pos))
                    for i in range(new + 1, n):
                        x = (i - new) / (p - new) if i <= p else (n - i) / (n - p)
                        v = force_amp * x
                        u1[i] += v; u2[i] += v
                    if force_w > 1:   # wygładzenie (palec miękki, kostka twarda)
                        for _ in range(force_w):
                            prev = u1[new]
                            for i in range(new + 1, n):
                                cur = u1[i]
                                nv = 0.25 * prev + 0.5 * cur + 0.25 * u1[i + 1]
                                prev = cur
                                u1[i] = nv; u2[i] = nv
                elif kind == 2 or kind == 7 or kind == 4:
                    # uderzenie: prędkość początkowa w dół na szerokości kciuka / palca
                    for i in range(max(new + 1, force_pos - 3 * force_w), min(n, force_pos + 3 * force_w + 1)):
                        g = np.exp(-0.5 * ((i - force_pos) / force_w) ** 2)
                        u2[i] += force_amp * g        # u2 = u(t-2): prędkość w dół
            for i in range(n + 1):
                damp[i] = 0.0
            if ev_damp[e] > 0:                    # palm mute przy mostku / martwa nuta na gryfie
                if kind == 7:
                    for i in range(stop, min(n, stop + n // 5)):
                        damp[i] = ev_damp[e]
                else:
                    for i in range(int(n * 0.93), n):
                        damp[i] = ev_damp[e]
            if ev_touch[e] > 0:
                touch = int(stop + (n - stop) * ev_touch[e]); touch_until = t + int(0.09 * 32000)
            else:
                touch = -1
            off = off_t[e]
            muted = False
            asleep = False
            e += 1
        if off >= 0 and t == off:
            for i in range(stop, n):
                damp[i] = max(damp[i], 0.01)
            muted = True
        if asleep:
            continue
        if muted and t % 256 == 0:
            top = 0.0
            for i in range(n + 1):
                top = max(top, abs(u1[i]))
            if top < 1e-6:
                for i in range(n + 1):
                    u[i] = 0.0; u1[i] = 0.0; u2[i] = 0.0
                asleep = True
                continue
        if ramp_len > 0:
            fr = min(1.0, (t - ramp_start) / ramp_len)
            pos = ramp_from + (ramp_target - ramp_from) * fr
            # palec sunie po progach: podparcie skacze na najbliższy próg
            best = fret_nodes[0]
            for q in fret_nodes:
                if abs(q - pos) < abs(best - pos):
                    best = q
            stop = best
            if fr >= 1.0:
                stop = ramp_target; ramp_len = 0
        for i in range(max(stop + 1, 1), n):
            um2 = -u1[i] if i - 2 < stop else u1[i - 2]
            up2 = -u1[i] if i + 2 > n else u1[i + 2]
            lap = u1[i + 1] - 2 * u1[i] + u1[i - 1]
            lap2 = u2[i + 1] - 2 * u2[i] + u2[i - 1]
            bih = up2 - 4 * u1[i + 1] + 6 * u1[i] - 4 * u1[i - 1] + um2
            s = sk + damp[i]
            if i == touch and t < touch_until:   # lekkie dotknięcie: tłumi mody bez węzła w tym punkcie
                s += 0.3
            v = (2 * u1[i] - (1 - s) * u2[i] + lam2 * lap - mu2 * bih + qk * (lap - lap2) + 1e-22) / (1 + s)
            u[i] = v
        for i in range(0, stop + 1):
            u[i] = 0.0
        u[n] = 0.0
        for q in fret_nodes:                      # progi: struna nie przechodzi przez podstrunnicę
            if q > stop and u[q] < -action:
                u[q] = -action
        out[t] = (1 - blend) * (u[pick1] - u2[pick1]) + blend * (u[pick2] - u2[pick2])
        u2, u1, u = u1, u, u2
    return out


def simulate(events, n_samples, f_open, rng, bright=1.0, action=ACTION):
    """Fraza na jednej strunie. events: słowniki {t, off (próbki SR), kind, fret, pos, amp, width,
    damp, touch}. Zwraca sygnał przetwornika (bez wzmacniacza)."""
    inharm = rng.uniform(0.6e-4, 2.5e-4)
    s0 = rng.uniform(0.35, 1.1)
    s1 = rng.uniform(1.5e-3, 6e-3) / bright
    n, lam2, mu2, sk, qk = grid(f_open, inharm, s0, s1)
    node = lambda fret: int(round(n * (1 - 2 ** (-fret / 12))))
    frets = np.array([node(f) for f in range(0, N_FRETS + 1)], np.int64)
    ev = sorted(events, key=lambda e: e["t"])
    arr = lambda key, dtype: np.array([e[key] for e in ev], dtype)
    p1 = int(n * (1 - rng.uniform(0.16, 0.30)))   # przetwornik przy gryfie
    p2 = int(n * (1 - rng.uniform(0.06, 0.12)))   # przy mostku
    return _run(n, lam2, mu2, sk, qk, n_samples, arr("t", np.int64), arr("kind", np.int64),
                np.array([node(e["fret"]) for e in ev], np.int64), arr("pos", float), arr("amp", float),
                arr("width", np.int64), arr("damp", float), arr("touch", float), arr("off", np.int64),
                frets, float(action), p1, p2, float(rng.uniform(0, 1)), int(rng.integers(1 << 30)))
