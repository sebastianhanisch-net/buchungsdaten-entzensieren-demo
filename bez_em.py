"""Entzensieren mit einer zensierten Normalverteilung: EM und Projection Detruncation (Original der Linie „Revenue Management und Preise“).

Daten sind Histogramme auf den ganzzahligen Werten 0, 1, ..., V-1 (letzte Achse; davor beliebig viele Achsen, etwa unabhängige Läufe):
  hu[..., v]  Zahl der vollständig beobachteten Werte v (Nachfrage = v),
  hz[..., c]  Zahl der zensierten Werte c (nur bekannt: Nachfrage >= c).
Die Zählungen dürfen gebrochen sein. Stetigkeitskorrektur: ein zensierter Wert c bedeutet für die Normalverteilung X > c - 0,5, ein
beobachteter Wert v geht als v ein. Angenommen wird, dass die Zensur nicht von der Nachfrage selbst abhängt (unabhängige Zensur);
die Verteilungsform ist eine Annahme, keine Messung.

Nur numpy und Standardbibliothek, ohne Streamlit und ohne andere Module der Demo: Kopien sind unverändert verwendbar."""

import math

import numpy as np

STETIGKEIT = 0.5      # zensiert bei c heißt X > c - STETIGKEIT
SD_MIN = 0.5          # kleinste zugelassene Streuung (ganzzahlige Daten)
_WURZEL_2PI = math.sqrt(2.0 * math.pi)

# West (2009), „Better approximations to cumulative normal functions“ (Verfahren von Hart): Zähler und Nenner, höchste Potenz zuerst.
_H_ZAEHLER = (3.52624965998911e-02, 0.700383064443688, 6.37396220353165, 33.912866078383, 112.079291497871, 221.213596169931, 220.206867912376)
_H_NENNER = (8.83883476483184e-02, 1.75566716318264, 16.064177579207, 86.7807322029461, 296.564248779674, 637.333633378831, 793.826512519948,
             440.413735824752)
_H_GRENZE = 7.07106781186547


def _horner(x, koeffizienten):
    wert = np.full(np.shape(x), koeffizienten[0])
    for k in koeffizienten[1:]:
        wert *= x
        wert += k
    return wert


def _oben_und_exp(a):
    """(P(Z > a), exp(-a*a/2)) in einem Durchgang."""
    a = np.asarray(a, dtype=float)
    x = np.minimum(np.abs(a), 40.0)
    e = np.exp(-0.5 * x * x)
    oben = e * _horner(x, _H_ZAEHLER) / _horner(x, _H_NENNER)                # P(Z > |a|)
    weit = x >= _H_GRENZE
    if weit.any():
        g = x[weit]
        kette = g + 0.65
        for k in (4.0, 3.0, 2.0, 1.0):
            kette = g + k / kette
        oben = np.array(oben)
        oben[weit] = e[weit] / kette / _WURZEL_2PI
    return np.where(a >= 0, oben, 1.0 - oben), e


def phi_oben(a):
    """P(Z > a) für eine Standardnormalvariable, vektorisiert (absolut etwa 1e-15 genau, weit draußen relativ etwa 1e-8)."""
    return _oben_und_exp(a)[0]


# Wichura (1988), Algorithmus AS241, dieselben Koeffizienten wie in statistics.NormalDist.inv_cdf (höchste Potenz zuerst).
_A = (2.5090809287301226727e+3, 3.3430575583588128105e+4, 6.7265770927008700853e+4, 4.5921953931549871457e+4, 1.3731693765509461125e+4,
      1.9715909503065514427e+3, 1.3314166789178437745e+2, 3.3871328727963666080e+0)
_B = (5.2264952788528545610e+3, 2.8729085735721942674e+4, 3.9307895800092710610e+4, 2.1213794301586595867e+4, 5.3941960214247511077e+3,
      6.8718700749205790830e+2, 4.2313330701600911252e+1, 1.0)
_C = (7.74545014278341407640e-4, 2.27238449892691845833e-2, 2.41780725177450611770e-1, 1.27045825245236838258e+0, 3.64784832476320460504e+0,
      5.76949722146069140550e+0, 4.63033784615654529590e+0, 1.42343711074968357734e+0)
_D = (1.05075007164441684324e-9, 5.47593808499534494600e-4, 1.51986665636164571966e-2, 1.48103976427480074590e-1, 6.89767334985100004550e-1,
      1.67638483018380384940e+0, 2.05319162663775882187e+0, 1.0)
_E = (2.01033439929228813265e-7, 2.71155556874348757815e-5, 1.24266094738807843860e-3, 2.65321895265761230930e-2, 2.96560571828504891230e-1,
      1.78482653991729133580e+0, 5.46378491116411436990e+0, 6.65790464350110377720e+0)
_F = (2.04426310338993978564e-15, 1.42151175831644588870e-7, 1.84631831751005468180e-5, 7.86869131145613259100e-4, 1.48753612908506148525e-2,
      1.36929880922735805310e-1, 5.99832206555887937690e-1, 1.0)


def phi_quantil(p):
    """Quantil der Standardnormalverteilung, vektorisiert; p wird auf (0, 1) mit Abstand 1e-300 bzw. 1e-16 begrenzt."""
    p = np.clip(np.asarray(p, dtype=float), 1e-300, 1.0 - 1e-16)
    q = p - 0.5
    r_mitte = 0.180625 - q * q
    mitte = _horner(r_mitte, _A) * q / _horner(r_mitte, _B)
    r = np.sqrt(-np.log(np.where(q <= 0, p, 1.0 - p)))
    r1 = r - 1.6
    r2 = r - 5.0
    rand = np.where(r <= 5.0, _horner(r1, _C) / _horner(r1, _D), _horner(r2, _E) / _horner(r2, _F))
    return np.where(np.abs(q) <= 0.425, mitte, np.where(q < 0, -rand, rand))


def _hazard(a):
    """phi(a) / P(Z > a); für große a die asymptotische Form a + 1/a."""
    oben, e = _oben_und_exp(a)
    wert = e / _WURZEL_2PI / np.maximum(oben, 1e-300)
    weit = a >= 30.0
    return np.where(weit, a + 1.0 / np.maximum(a, 1.0), wert) if weit.any() else wert


def _grenzen(v_zahl, mu_max, sd_max):
    return (3.0 * (v_zahl - 1) if mu_max is None else mu_max), (max(float(v_zahl - 1), SD_MIN) if sd_max is None else sd_max)


def _schritt(hu, hz, mu, sd, ersatz, mu_max, sd_max):
    """Gemeinsamer Rahmen beider Verfahren: `ersatz(a, oben)` liefert (Ersatzwert, Ersatz-Quadrat) je zensiertem Wert."""
    hu = np.asarray(hu, dtype=float)
    hz = np.asarray(hz, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sd = np.asarray(sd, dtype=float)
    spalten = np.nonzero(hz.reshape(-1, hz.shape[-1]).any(axis=0))[0]             # nur Werte, bei denen überhaupt zensiert wurde
    hz_s = hz[..., spalten]
    v = np.arange(hu.shape[-1], dtype=float)
    n = hu.sum(axis=-1) + hz.sum(axis=-1)
    summe = hu @ v
    quadrate = hu @ (v * v)
    if spalten.size:
        c = spalten.astype(float)
        a = (c - STETIGKEIT - mu[..., None]) / sd[..., None]
        e1, e2 = ersatz(a, c, mu[..., None], sd[..., None])
        summe = summe + (hz_s * e1).sum(axis=-1)
        quadrate = quadrate + (hz_s * e2).sum(axis=-1)
    teiler = np.maximum(n, 1e-300)
    mu_max, sd_max = _grenzen(hu.shape[-1], mu_max, sd_max)
    mu_neu = np.clip(summe / teiler, 0.0, mu_max)
    sd_neu = np.clip(np.sqrt(np.maximum(quadrate / teiler - mu_neu * mu_neu, 0.0)), SD_MIN, sd_max)
    leer = n <= 0
    return np.where(leer, mu, mu_neu), np.where(leer, sd, sd_neu)


def _ersatz_em(a, c, mu, sd):
    """E-Schritt: bedingter Erwartungswert und bedingtes zweites Moment von X unter X > c - 0,5."""
    lam = _hazard(a)
    e1 = mu + sd * lam
    var = sd * sd * np.maximum(1.0 + a * lam - lam * lam, 0.0)
    return e1, e1 * e1 + var


def em_schritt(hu, hz, mu, sd, mu_max=None, sd_max=None):
    """Ein EM-Schritt (E- und M-Schritt) für die zensierte Normalverteilung."""
    return _schritt(hu, hz, mu, sd, _ersatz_em, mu_max, sd_max)


def pd_schritt(hu, hz, mu, sd, tau=0.5, mu_max=None, sd_max=None):
    """Ein Schritt Projection Detruncation: jeder zensierte Wert wird durch das bedingte (1 - tau)-Quantil ersetzt (tau = 0,5: bedingter Median)."""
    def ersatz(a, c, m, s):
        x = np.maximum(m + s * phi_quantil(np.clip(1.0 - tau * phi_oben(a), 1e-12, 1.0 - 1e-12)), c)
        return x, x * x
    return _schritt(hu, hz, mu, sd, ersatz, mu_max, sd_max)


def em_normal(hu, hz, mu0, sd0, iterationen, mu_max=None, sd_max=None):
    """`iterationen` EM-Schritte ab (mu0, sd0). Für fortlaufende Schätzungen mit den letzten Werten warm starten."""
    mu, sd = np.asarray(mu0, dtype=float), np.asarray(sd0, dtype=float)
    for _ in range(iterationen):
        mu, sd = em_schritt(hu, hz, mu, sd, mu_max, sd_max)
    return mu, sd


def projection_detruncation(hu, hz, mu0, sd0, iterationen, tau=0.5, mu_max=None, sd_max=None):
    """`iterationen` Schritte Projection Detruncation ab (mu0, sd0)."""
    mu, sd = np.asarray(mu0, dtype=float), np.asarray(sd0, dtype=float)
    for _ in range(iterationen):
        mu, sd = pd_schritt(hu, hz, mu, sd, tau, mu_max, sd_max)
    return mu, sd


def histogramme(werte, zensiert, v_zahl=None):
    """Aus einer Stichprobe ganzzahliger Werte >= 0 und den Zensur-Zeichen die beiden Histogramme (hu, hz)."""
    w = np.asarray(werte, dtype=np.int64)
    z = np.asarray(zensiert, dtype=bool)
    v_zahl = int(w.max(initial=0)) + 1 if v_zahl is None else v_zahl
    return np.bincount(w[~z], minlength=v_zahl).astype(float), np.bincount(w[z], minlength=v_zahl).astype(float)


def em_normal_stichprobe(werte, zensiert, iterationen=2000, v_zahl=None):
    """(mu, sd) der zensierten Normalverteilung aus einer Stichprobe; Start an Mittel und Streuung der Werte, als wären sie vollständig."""
    hu, hz = histogramme(werte, zensiert, v_zahl)
    if hu.sum() + hz.sum() <= 0:
        raise ValueError("leere Stichprobe")
    w = np.asarray(werte, dtype=float)
    mu, sd = em_normal(hu, hz, w.mean(), max(w.std(), 1.0), iterationen)
    return float(mu), float(sd)
