"""Parametric study: when does third medium contact (TMC) reproduce Hertz, and when not? (Martin, ml)

Runs hertz_contact_2D_TMC_ml.py once for every value of one parameter (all other parameters fixed), collects the
comparison with Hertz at the last load step (summary.json of every run) and plots it against the parameter.

    python hertz_contact_2D_parametric_study_ml.py --param n --values 16 32 64 128
    python hertz_contact_2D_parametric_study_ml.py --param tm_mu --values 1e-8 1e-6 1e-4 1e-2 --base "-n 32"
    python hertz_contact_2D_parametric_study_ml.py --param quad --values gauss lobatto --base "-n 32" --jobs 2

--param: any option of hertz_contact_2D_TMC_ml.py without the dashes (python hertz_contact_2D_TMC_ml.py -h lists them):
    n, grid, quad, shape, R, gap, nu, indenter_mu, tm_mu, tm_lam, alpha, a_max, inc
--base: the other options, the same for all runs (default: the defaults of the script, n = 64).
Results: <folder>/<param>=<value>/ (every run: hertz_tmc.png, summary.json, log), <folder>/<param>.csv and
<folder>/<param>.png. A run whose summary.json exists is not repeated (delete the folder or use --rerun).

What is compared (at the last load step, where the Hertz half-width a_Hertz has just passed --a_max):
    a / a_Hertz - 1      contact half-width (from the moments of the pressure profile)
    p0 / p0_Hertz - 1    peak pressure
    profile error        || p - p_Hertz || / || p_Hertz ||, the whole pressure profile
    pressure outside     largest pressure where Hertz has a gap (|x| > 1.25 a_Hertz), / p0_Hertz
A reasonable "TMC fits Hertz": the first two within 5 %, the profile error below 10 %, the pressure outside below 5 %.

Tasks (start with -n 32 for quick runs, a run takes 10 s to a few minutes)
--------------------------------------------------------------------------
1. Resolution. --param n --values 16 32 64 128. How many elements across the contact half-width (a_Hertz / h, in the
   figure of every run) do you need for 5 %? Does the error decrease steadily with n?
2. Grid. The same with --base "--grid pixel". Look at the pressure profiles: what shape do they have, and why?
   Estimate the width of the flat facet at the tip of the pixel indenter (a circle of radius R cut by a grid of size
   h) and compare it with a_Hertz. When could a pixel grid work?
3. Element quadrature. --param quad --values gauss lobatto, at n = 32 and 64. Where are the quadrature points, and
   where is the pressure measured in each case?
4. Third-medium stiffness. --param tm_mu --values 1e-9 1e-8 1e-7 1e-6 1e-5 1e-4 1e-3. When does the third medium
   carry load where Hertz has a gap (pressure outside)? How does that change a and p0? What happens to the number of
   trust-region iterations and load-step halvings when it gets very soft?
5. Regularization. --param alpha --values 0 1e-8 1e-7 1e-6 1e-5 1e-4. What does the regularization prevent
   (look at the deformed third medium in panel 1 of the run figures)? When does it start to disturb the contact?
6. Gap. --param gap --values 0.03125 0.0625 0.125 (initial gap in units of L, whole rows). Does the result depend on
   how much third medium is squeezed out of the contact?
7. Hertz assumptions. Hertz is for a << R, a half-space and small strains. --param a_max --values 0.03 0.06 0.12 0.2
   (contact size), --param R --values 0.75 1 2 4 (radius, shape arc) and --base "--shape ball" --param R --values
   0.1 0.25 0.5. Which assumption fails first, and how do you see it?
8. Materials. --param indenter_mu --values 1 10 100 1000: does Hertz with the effective modulus E* of both bodies
   still hold? --param nu --values 0 0.3 0.45 0.49: what happens close to incompressibility?

For every task: decide from the plots whether TMC "fits" Hertz, and explain why or why not.
"""
import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, 'hertz_contact_2D_TMC_ml.py')
sys.path.insert(0, HERE)
import hertz_contact_2D_analytical_ml as hz

parser = argparse.ArgumentParser(description='parametric study of TMC against Hertz (see the docstring for tasks)')
parser.add_argument('--param', required=True, help='option of hertz_contact_2D_TMC_ml.py to vary (without dashes)')
parser.add_argument('--values', nargs='+', required=True, help='its values')
parser.add_argument('--base', default='', help='other options for all runs, e.g. "-n 32 --grid pixel"')
parser.add_argument('--folder', default='hertz_study', help='where the runs and the plots go')
parser.add_argument('--jobs', type=int, default=1, help='runs at the same time')
parser.add_argument('--rerun', action='store_true', help='repeat runs that have a summary.json already')
args = parser.parse_args()

flag = {'n': '-n', 'inc': '-inc'}.get(args.param, '--' + args.param)
tag = (args.base.replace(' ', '').replace('--', '_').replace('-', '_').strip('_') + '_') if args.base else ''
os.makedirs(args.folder, exist_ok=True)


def run_one(value):
    out = os.path.join(args.folder, f'{tag}{args.param}={value}')
    if os.path.exists(os.path.join(out, 'summary.json')) and not args.rerun:
        print(f'{args.param} = {value}: done before, {out}')
        return value, out
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, SCRIPT, *shlex.split(args.base), flag, value, '--out', out]
    print(f'{args.param} = {value}: running ({out}/log.txt)', flush=True)
    with open(os.path.join(out, 'log.txt'), 'w') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS=str(
            max(1, (os.cpu_count() or 2) // args.jobs))))
    return value, out


with ThreadPoolExecutor(max_workers=args.jobs) as pool:
    done = list(pool.map(run_one, args.values))

rows, runs = [], []
for value, out in done:
    try:
        with open(os.path.join(out, 'summary.json')) as f:
            s = json.load(f)
    except FileNotFoundError:
        print(f'{args.param} = {value}: FAILED, see {out}/log.txt')
        continue
    ls = s['last_step']
    rows.append(dict(value=value, status=s['status'], a_Hertz_over_h=ls['a_Hertz_over_h'],
                     a_error=ls['a_ratio'] - 1, p0_error=ls['p0_ratio'] - 1, profile_error=ls['profile_error'],
                     pressure_outside=ls['p_outside'], min_J_third_medium=ls['min_J_third_medium'],
                     steps=s['steps'], halvings=s['halvings'], tr_iterations=s['tr_iterations'], time_s=s['time_s']))
    runs.append((value, dict(np.load(os.path.join(out, 'hertz_tmc.npz')))))
if not rows:
    sys.exit('no run finished')

name = os.path.join(args.folder, f'{tag}{args.param}')
with open(name + '.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f'\n{args.param:>12s} | a/aH-1  p0/p0H-1  profile  outside | a_H/h | steps halv. TR its   time | status')
for r in rows:
    print(f'{r["value"]:>12s} | {100 * r["a_error"]:+6.1f}%  {100 * r["p0_error"]:+6.1f}%  {100 * r["profile_error"]:6.1f}%'
          f'  {100 * r["pressure_outside"]:6.1f}% | {r["a_Hertz_over_h"]:5.1f} | {r["steps"]:5d} {r["halvings"]:5d} '
          f'{r["tr_iterations"]:6d} {r["time_s"]:5.0f} s | {r["status"]}')

# ---- plot against the parameter ----------------------------------------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    xv = np.array([float(r['value']) for r in rows])
    numeric = True
except ValueError:
    xv, numeric = np.arange(len(rows)), False
logx = numeric and np.all(xv > 0) and xv.max() / xv.min() > 20
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
ax = axs[0, 0]
ax.axhspan(-5, 5, color='#d9f0d3', alpha=0.6, label='within 5 %')
ax.plot(xv, [100 * r['a_error'] for r in rows], 'o-', label='a / a_Hertz - 1')
ax.plot(xv, [100 * r['p0_error'] for r in rows], 's-', label='p0 / p0_Hertz - 1')
ax.axhline(0, color='k', lw=1)
ax.set(ylabel='%', title='1. contact half-width and peak pressure against Hertz (last step)')
ax = axs[0, 1]
ax.axhspan(0, 10, color='#d9f0d3', alpha=0.6, label='profile error below 10 %')
ax.plot(xv, [100 * r['profile_error'] for r in rows], '^-', label='profile error ||p - p_Hertz|| / ||p_Hertz||')
ax.plot(xv, [100 * r['pressure_outside'] for r in rows], 'v-', label='pressure outside 1.25 a_Hertz / p0_Hertz')
ax.set(ylabel='%', ylim=(0, None), title='2. the whole pressure profile (last step)')
ax = axs[1, 0]
xx = np.linspace(-2, 2, 400)
ax.plot(xx, hz.pressure(xx, 1, 1), 'k-', lw=2.5, label='Hertz')
for j, (value, d) in enumerate(runs):
    k = len(d['load']) - 1
    xs = d['xs'][k] - d['Fm'][k][0, 0] * float(d['L']) / 2
    ax.plot(xs / d['a_H'][k], d['p'][k] / d['p0_H'][k], '.-', ms=3, lw=1,
            color=plt.cm.viridis(j / max(1, len(runs) - 1)), label=f'{args.param} = {value}')
ax.set(xlim=(-2, 2), xlabel='x / a_Hertz', ylabel='p / p0_Hertz', title='3. pressure profiles at the last step, '
       'scaled with Hertz')
ax = axs[1, 1]
ax.plot(xv, [r['tr_iterations'] for r in rows], 'o-', label='trust-region iterations')
ax.plot(xv, [r['halvings'] for r in rows], 's-', label='load-step halvings')
ax.plot(xv, [r['steps'] for r in rows], '^-', label='load steps')
ax.set(ylabel='count', title='4. cost')
for a_ in (axs[0, 0], axs[0, 1], axs[1, 1]):
    a_.set_xlabel(args.param)
    if logx:
        a_.set_xscale('log')
    if not numeric:
        a_.set_xticks(xv, [r['value'] for r in rows])
for a_ in axs.ravel():
    a_.grid(alpha=0.3, which='both'); a_.legend(fontsize=8)
fig.suptitle(f'TMC against Hertz: {args.param} = {", ".join(r["value"] for r in rows)}'
             + (f'  (other options: {args.base})' if args.base else ''), fontsize=12)
fig.tight_layout()
fig.savefig(name + '.png', dpi=110)
print(f'\ntable {name}.csv, figure {name}.png')
