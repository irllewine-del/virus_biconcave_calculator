# -*- coding: utf-8 -*-
"""
Raspredelenie naprjazhonnosti E vozle poverhnosti ellipsoida vraschenija
(normalnyj eritrocit).

Formuly iz raboty:
  (1)  sigma = D
  (2)  D = eps * eps0 * E
  (3)  q = 4*pi*a*b*c * eps*eps0 * E * sqrt(1/a^2 + 1/b^2 + 1/c^2)
  (4)  E_norm = q / (4*pi*a*b*c * eps*eps0 * sqrt(1/a^2 + 1/b^2 + 1/c^2))

Raspredelenie po poverhnosti provodyaschego ellipsoida:
  sigma(x,y,z) = (q/(4*pi*a*b*c)) / sqrt(x^2/a^4 + y^2/b^4 + z^2/c^4)
  E(x,y,z)    = sigma / (eps*eps0)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# ── Parametry normalnogo eritrocita (iz raboty) ───────────────────────────────
q_norm = 5.93e-14       # Kl  — zaryad normalnogo eritrocita
a_norm = 0.20e-6        # m   — poluos' vrascheniya (malaya, os' z)
b_norm = 3.75e-6        # m   — ekvatorialnaya poluos' x
c_norm = 3.75e-6        # m   — ekvatorialnaya poluos' y (= b, sferooid)
eps0   = 8.85e-12       # F/m — elektricheskaya postoyannaya
eps    = 80.0           # bezrazm. — dielektricheskaya pronicaemost' krovi

# ── E na real'nyh tochkah poverhnosti ─────────────────────────────────────────
# Polyus (0, 0, a): sqrt(0/b^4 + 0/b^4 + a^2/a^4) = 1/a
# => E_pole = q / (4*pi*a*b*c * eps*eps0 * (1/a)) = q / (4*pi*b^2 * eps*eps0)
E0 = q_norm / (4*np.pi * b_norm**2 * eps*eps0)
print("E at pole  (0,0,a) = {:.4e} V/m = {:.4f} kV/m".format(E0, E0*1e-3))

# Ekvator (b, 0, 0): sqrt(b^2/b^4 + 0 + 0) = 1/b
# => E_equator = q / (4*pi*a*b*c * eps*eps0 * (1/b)) = q / (4*pi*a*b * eps*eps0)
E_eq = q_norm / (4*np.pi * a_norm*b_norm * eps*eps0)
print("E at equator (b,0,0) = {:.4e} V/m = {:.4f} MV/m".format(E_eq, E_eq*1e-6))

# ── Raspredelenie sigma i E po poverhnosti ────────────────────────────────────
# Parametrizaciya: teta — polyarnyj ugol ot polyusa (0 = verh, 90 = ekvator)
# Profl' v ploskosti XZ (y=0): x = b*sin(t), z = a*cos(t)
theta = np.linspace(0, np.pi, 1000)

# Ellipsoid: x^2/b^2 + y^2/b^2 + z^2/a^2 = 1
# (z — os' vraschenija, a = 0.20 mkm; x,y — ekvatorialnye, b = c = 3.75 mkm)
# sigma = (q/(4*pi*a*b*c)) / sqrt(x^2/b^4 + y^2/b^4 + z^2/a^4)

# --- vzdol' X ---
x_s = b_norm * np.sin(theta)
z_s = a_norm * np.cos(theta)
denom_x = np.sqrt(x_s**2/b_norm**4 + z_s**2/a_norm**4)
sigma_x  = q_norm / (4*np.pi * a_norm*b_norm*c_norm) / denom_x
E_x      = sigma_x / (eps*eps0)

# --- vzdol' Y (x=0): y = b*sin(t), z = a*cos(t) --- (po simetrii b=c => E_y == E_x)
y_s = b_norm * np.sin(theta)
denom_y  = np.sqrt(y_s**2/b_norm**4 + z_s**2/a_norm**4)
sigma_y  = q_norm / (4*np.pi * a_norm*b_norm*c_norm) / denom_y
E_y      = sigma_y / (eps*eps0)

# Kontrol'nye tochki
idx_pole    = 0
idx_equator = len(theta)//2
E_pole    = E_x[idx_pole]
E_equator = E_x[idx_equator]
print("E at pole    (z=a, x=0) = {:.4e} V/m = {:.4f} kV/m".format(E_pole,    E_pole*1e-3))
print("E at equator (x=b, z=0) = {:.4e} V/m = {:.4f} MV/m".format(E_equator, E_equator*1e-6))

um = 1e6   # m -> mkm

# ── Postroenie grafika ────────────────────────────────────────────────────────
fig = plt.figure(figsize=(16, 10))
fig.patch.set_facecolor('#f5f5f5')
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32)

# ─ (a) E vs x ─────────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(x_s*um, E_x*1e-3, color='#1a6faf', lw=2.4, zorder=3)
ax1.axhline(E0*1e-3, color='crimson', ls='--', lw=1.5,
            label='E pole = {:.1f} kV/m'.format(E0*1e-3))
ax1.scatter([0, b_norm*um], [E_pole*1e-3, E_equator*1e-3],
            s=60, zorder=5, color=['#1a6faf','#d44000'])
ax1.annotate('pole\n{:.0f} kV/m'.format(E_pole*1e-3),
             xy=(0, E_pole*1e-3), xytext=(0.3, E_pole*1e-3*0.85),
             arrowprops=dict(arrowstyle='->', color='black', lw=1.2), fontsize=9)
ax1.annotate('equator\n{:.2f} MV/m'.format(E_equator*1e-6),
             xy=(b_norm*um, E_equator*1e-3),
             xytext=(b_norm*um*0.6, E_equator*1e-3*0.8),
             arrowprops=dict(arrowstyle='->', color='black', lw=1.2), fontsize=9)
ax1.set_xlabel('x, μm', fontsize=12)
ax1.set_ylabel('E, kV/m', fontsize=12)
ax1.set_title('(a) E vs X\n(surface profile, xz-plane)', fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.35)
ax1.set_xlim(0, b_norm*um*1.05)

# ─ (b) E vs y ─────────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(y_s*um, E_y*1e-3, color='#d44000', lw=2.4, zorder=3)
ax2.axhline(E0*1e-3, color='crimson', ls='--', lw=1.5,
            label='E pole = {:.1f} kV/m'.format(E0*1e-3))
ax2.set_xlabel('y, μm', fontsize=12)
ax2.set_ylabel('E, kV/m', fontsize=12)
ax2.set_title('(b) E vs Y\n(surface profile, yz-plane)', fontsize=11)
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.35)
ax2.set_xlim(0, b_norm*um*1.05)

# ─ (c) Karta E na poverhnosti v sechenii XZ ───────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
# polnyj kontur (obe polukruzhnosti, obe storony po x)
x_full = np.concatenate([x_s, x_s, -x_s, -x_s])
z_full = np.concatenate([z_s, -z_s,  z_s, -z_s])
E_full = np.concatenate([E_x, E_x,  E_x,  E_x]) * 1e-3  # kV/m

sc = ax3.scatter(x_full*um, z_full*um, c=E_full, cmap='plasma', s=8, linewidths=0)
cb3 = plt.colorbar(sc, ax=ax3, pad=0.02)
cb3.set_label('E, kV/m', fontsize=10)
ax3.set_xlabel('x, μm', fontsize=12)
ax3.set_ylabel('z, μm', fontsize=12)
ax3.set_title('(c) E map on ellipsoid surface\ncross-section XZ (y = 0)', fontsize=11)
ax3.set_aspect('equal')
ax3.grid(True, alpha=0.25)
ax3.text(0.04, 0.95,
         'a = {:.2f} μm\nb = c = {:.2f} μm'.format(a_norm*um, b_norm*um),
         transform=ax3.transAxes, fontsize=9,
         bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.75))

# ─ (d) E kak funkciya ugla teta ───────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(np.degrees(theta), E_x*1e-3, color='#228b22', lw=2.4, label='E(θ)')
ax4.axvline(90, color='gray', ls=':', lw=1.2)
ax4.set_xlabel('Polar angle θ, deg', fontsize=12)
ax4.set_ylabel('E, kV/m', fontsize=12)
ax4.set_title('(d) E vs polar angle θ\n(θ=0° – pole, θ=90° – equator)', fontsize=11)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.35)
ax4.set_xticks(range(0, 181, 30))

fig.suptitle(
    'E-field distribution near surface of normal erythrocyte\n'
    'Oblate spheroid: a = {:.2f} μm, b = c = {:.2f} μm,  '
    'q = {:.2e} C,  ε = {:.0f}'.format(
        a_norm*um, b_norm*um, q_norm, eps),
    fontsize=13, fontweight='bold', y=1.01
)

out_path = (r"C:\Users\levin\OneDrive\Рабочий стол\ЛЕВИН"
            r"\Проект моделирования эритроцита\E_distribution_ellipsoid.png")
plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor=fig.get_facecolor())
print("Graph saved: " + out_path)

# ── Tablitsa znachenij ────────────────────────────────────────────────────────
print("\n" + "-"*55)
print("{:<35} {:>18}".format("Parameter", "Value"))
print("-"*55)
print("{:<35} {:>18.2e}".format("q_norm, C",     q_norm))
print("{:<35} {:>18.4f}".format("a (z-axis), um",  a_norm*1e6))
print("{:<35} {:>18.4f}".format("b=c (equator), um", b_norm*1e6))
print("{:<35} {:>18.1f}".format("eps (blood)",    eps))
print("{:<35} {:>18.4f}".format("E at pole (0,0,a), kV/m",    E0*1e-3))
print("{:<35} {:>18.4f}".format("E at equator (b,0,0), MV/m", E_eq*1e-6))
print("{:<35} {:>18.4f}".format("E at pole (theta=0), kV/m",  E_pole*1e-3))
print("{:<35} {:>18.4f}".format("E at equator (theta=90), MV/m", E_equator*1e-6))
print("-"*55)
