"""Checks of the --geometry hertz port in TR_SRI_2D_homogenization_finite_strain_elasticity_NeoHookean.py.

Test 1 (composite unchanged): the new script with --geometry composite gives the SAME energy, gradient and Hessian as
        the old script (default: the version in git HEAD) at the same state, for pixel / adapted grid, Q2 / Q2-Lobatto /
        Q1, full / SRI, X / Y, k_r with mu / K.
Test 2 (Hertz = Martin): the new script with --geometry hertz gives the same energy, gradient and Hessian as Martin's
        hertz_contact_2D_TMC_ml.py at the same state (mapped / pixel grid, Gauss / Lobatto, arc / ball, soft / stiff
        indenter, nu 0.3 / 0.49).
Test 3 (--full, a few minutes): both scripts run the whole Hertz load path (n = 32); the comparison with Hertz at the
        last step must agree.

How: a copy of each script gets a probe right before its load loop (state: mean compression PROBE_EPS, a random
fluctuation of 1e-3 h, a lateral stretch of 0.001), which saves energy, gradient and Hessian and stops. The copies and
their output folders are deleted afterwards.

Run (in the folder of the scripts):
    python test_hertz_port.py                       tests 1 and 2 (about 5 minutes on a laptop)
    python test_hertz_port.py --full                also test 3
    python test_hertz_port.py --old my_old_copy.py  test 1 against another file instead of git HEAD
    pytest test_hertz_port.py                       tests 1 and 2 as two pytest tests (also: PyCharm's green arrow)
Test 1 compares with git HEAD: run it BEFORE you commit the new script (after the commit HEAD is the new script and
test 1 only compares the new script with itself), or give the previous version with --old.
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
TR = 'TR_SRI_2D_homogenization_finite_strain_elasticity_NeoHookean.py'
MARTIN = 'hertz_contact_2D_TMC_ml.py'
TOL = 1e-12                                                    # relative difference allowed (round-off)

REPO = os.path.abspath(os.path.join(HERE, '..', '..'))   # muFFTTO root: given to the scripts via PYTHONPATH

HOOK_TR = '''import os as _os
if _os.environ.get('PROBE'):
    import scipy.sparse as _sp
    _eps = float(_os.environ.get('PROBE_EPS', '0.03'))
    tr_F_macro[...] = np.eye(dim); tr_F_macro[k, k] = 1 - _eps
    _x = np.random.default_rng(7).standard_normal(nb_u + (1 if LAT_UNKNOWN else 0)) * 1e-3 * h_x
    if LAT_UNKNOWN:
        _x[nb_u] = 0.001 / F_SCALE
    _e, _g = tr_fun(_x)
    np.savez(_os.environ['PROBE'], e=_e, g=to_host(_g), phase=np.asarray(phase_host))
    _sp.save_npz(_os.environ['PROBE'] + '_H.npz', _sp.csr_matrix(tr_hess(_x)))
    sys.exit()
'''
HOOK_MARTIN = '''if os.environ.get('PROBE'):
    import scipy.sparse as _sp
    _eps = float(os.environ.get('PROBE_EPS', '0.03'))
    F_mac = np.eye(2); F_mac[1, 1] = 1 - _eps
    _x = np.random.default_rng(7).standard_normal(nb_u + 1) * 1e-3 * h
    _x[nb_u] = 0.001 / F_SCALE
    _e, _g = fun(_x)
    np.savez(os.environ['PROBE'], e=_e, g=_g, phase=phase)
    _sp.save_npz(os.environ['PROBE'] + '_H.npz', _sp.csr_matrix(hess(_x)))
    sys.exit()
'''
MARK_TR = 'max_step, t_load, inc = 1.0 / ninc, 0.0, 0'
MARK_MARTIN = '# ---- loading: big steps'


def read(path):
    with open(path, encoding='utf-8') as f:                  # utf-8 explicitly (Windows default: cp1252)
        return f.read()


def child_env(**extra):
    """environment of the script runs: this Python's environment + the muFFTTO root on PYTHONPATH"""
    env = dict(os.environ, OMP_NUM_THREADS='1', MPLBACKEND='Agg', PYTHONIOENCODING='utf-8', **extra)
    env['PYTHONPATH'] = os.pathsep.join([REPO] + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else []))
    return env


def probe_copy(text, hook, mark, name):
    assert text.count(mark) == 1, f'{name}: marker not found once: {mark}'
    path = os.path.join(HERE, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text.replace(mark, hook + mark))
    return path


def run(script, argv, probe):
    r = subprocess.run([sys.executable, script] + argv, cwd=HERE, env=child_env(PROBE=probe), capture_output=True,
                       text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0 or not os.path.isfile(probe + '.npz'):
        print(r.stdout[-2000:], r.stderr[-3000:])
        raise RuntimeError(f'{os.path.basename(script)} {" ".join(argv)} failed')
    return np.load(probe + '.npz'), sp.load_npz(probe + '_H.npz')


def compare(label, a, Ha, b, Hb, phase_b_from_a=None):
    pa = a['phase'] if phase_b_from_a is None else phase_b_from_a(a['phase'])
    d_e = abs(float(a['e']) - float(b['e'])) / abs(float(a['e']))
    d_g = np.abs(a['g'] - b['g']).max() / np.abs(a['g']).max()
    d_H = abs(Ha - Hb).max() / abs(Ha).max()
    ok = max(d_e, d_g, d_H) < TOL and np.array_equal(pa, b['phase'])
    print(f'  {"PASS" if ok else "FAIL"}  {label:58s} energy {d_e:.1e}  gradient {d_g:.1e}  Hessian {d_H:.1e}')
    return ok




def make_copies(old=None):
    """probe copies of the old TR_SRI script, the new one and Martin's script (in this folder, deleted afterwards)"""
    new_text = read(os.path.join(HERE, TR))
    if old:
        old_text = read(old)
    else:
        old_text = subprocess.run(['git', 'show', f'HEAD:./{TR}'], cwd=HERE, capture_output=True, text=True,
                                  encoding='utf-8', check=True).stdout
    return [probe_copy(old_text, HOOK_TR, MARK_TR, '_probe_old.py'),
            probe_copy(new_text, HOOK_TR, MARK_TR, '_probe_new.py'),
            probe_copy(read(os.path.join(HERE, MARTIN)), HOOK_MARTIN, MARK_MARTIN, '_probe_martin.py')]


def cleanup(copies, tmp):
    """delete the probe copies and every output folder of the probe runs"""
    for c in copies:
        if os.path.isfile(c):
            os.remove(c)
    shutil.rmtree(tmp, ignore_errors=True)
    for name in ('_probe_old', '_probe_new'):
        for top in ('exp_data', 'figures'):
            shutil.rmtree(os.path.join(HERE, top, name), ignore_errors=True)
    for top in ('exp_data', 'figures'):
        for d in glob.glob(os.path.join(HERE, top, os.path.splitext(TR)[0], 'hertz_*_probe_full')):
            shutil.rmtree(d, ignore_errors=True)


def _check_composite(copies, tmp):
    all_ok = True
    print('Test 1: --geometry composite = the old script (n = 16)')
    common = ['-n', '16', '-inc', '5', '--no-plot_load_cases', '--no-plot_fig4', '--tag', 'probe']
    for label, extra in (('pixel, Q2, full, Y, k_r mu', ['--grid', 'pixel', '--reg_modulus', 'mu']),
                         ('adapted, Q2-Lobatto, SRI, Y, k_r K', ['--grid', 'adapted', '--element',
                                                                 'biquadratic_rectangle_lobatto', '--integration', 'sri',
                                                                 '--reg_modulus', 'K']),
                         ('adapted, Q2, full, X, k_r mu', ['--grid', 'adapted', '--direction', 'X', '--reg_modulus', 'mu']),
                         ('pixel, Q1, SRI, Y', ['--grid', 'pixel', '--element', 'bilinear_rectangle', '--integration',
                                                'sri'])):
        i = len(glob.glob(os.path.join(tmp, '*.npz')))
        a, Ha = run(copies[0], common + extra, os.path.join(tmp, f'old{i}'))
        b, Hb = run(copies[1], common + extra, os.path.join(tmp, f'new{i}'))
        all_ok &= compare(label, a, Ha, b, Hb)

    return all_ok


def _check_hertz(copies, tmp):
    all_ok = True
    print("Test 2: --geometry hertz = Martin's hertz_contact_2D_TMC_ml.py (n = 32)")
    to_mine = lambda ph: np.choose(np.asarray(ph).astype(int), [1, 0, 2])   # Martin 0 TM, 1 substrate, 2 indenter
    hz_common = ['--geometry', 'hertz', '-n', '32', '-inc', '40', '--reg_modulus', 'mu', '--no-plot_load_cases',
                 '--no-plot_fig4', '--tag', 'probe']
    for label, m_args, n_args in (
            ('mapped, Gauss, arc, stiff indenter, nu 0.3', [], ['--grid', 'adapted', '--hz_indenter_mu', '1000']),
            ('mapped, Lobatto, arc, soft indenter, nu 0.49', ['--indenter_mu', '1', '--quad', 'lobatto', '--nu', '0.49'],
             ['--grid', 'adapted', '--hz_indenter_mu', '1', '--element', 'biquadratic_rectangle_lobatto', '--hz_nu', '0.49']),
            ('pixel, Gauss, arc, soft indenter, nu 0.3', ['--indenter_mu', '1', '--grid', 'pixel'],
             ['--grid', 'pixel', '--hz_indenter_mu', '1']),
            ('mapped, Gauss, ball, TM mu 1e-5, alpha 2e-5', ['--shape', 'ball', '--alpha', '2e-5', '--tm_mu', '1e-5'],
             ['--grid', 'adapted', '--hz_indenter_mu', '1000', '--hz_shape', 'ball', '--reg_alpha', '2e-5',
              '--tm_mu', '1e-5'])):
        i = len(glob.glob(os.path.join(tmp, '*.npz')))
        a, Ha = run(copies[2], ['-n', '32', '--no_plot', '--out', os.path.join(tmp, 'martin_out')] + m_args,
                    os.path.join(tmp, f'martin{i}'))
        b, Hb = run(copies[1], hz_common + n_args, os.path.join(tmp, f'hertz{i}'))
        all_ok &= compare(label, a, Ha, b, Hb, to_mine)

    return all_ok


def _check_full(tmp):
    all_ok = True
    print('Test 3: whole Hertz load path, n = 32, stiff indenter (a few minutes)')
    env = child_env()
    subprocess.run([sys.executable, MARTIN, '-n', '32', '--no_plot', '--out', os.path.join(tmp, 'martin_full')],
                   cwd=HERE, env=env, check=True, capture_output=True)
    subprocess.run([sys.executable, TR, '--geometry', 'hertz', '-n', '32', '-inc', '40', '--grid', 'adapted',
                    '--hz_indenter_mu', '1000', '--reg_modulus', 'mu', '--no-plot_load_cases', '--no-plot_fig4',
                    '--tag', 'probe_full'], cwd=HERE, env=env, check=True, capture_output=True)
    m = json.loads(read(os.path.join(tmp, 'martin_full', 'summary.json')))['last_step']
    mine = glob.glob(os.path.join(HERE, 'exp_data', os.path.splitext(TR)[0], 'hertz_*_probe_full', 'summary.json'))
    n_ = json.loads(read(mine[0]))['last_step']
    for key in ('eps', 'P', 'a_ratio', 'p0_ratio', 'profile_error', 'p_outside'):
        d = abs(m[key] - n_[key]) / max(abs(m[key]), 1e-30)
        ok = d < 1e-6
        all_ok &= ok
        print(f'  {"PASS" if ok else "FAIL"}  last step {key:14s} Martin {m[key]:.6g}  this script {n_[key]:.6g}')
    return all_ok


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--old', default=None, help='old TR_SRI script for test 1 (default: git HEAD of this folder)')
    parser.add_argument('--full', action='store_true', help='also run the whole Hertz load path with both scripts')
    parser.add_argument('--keep', action='store_true', help='keep the probe copies and their output (debugging)')
    args = parser.parse_args(argv)
    tmp = os.path.join(HERE, '_probe_tmp')
    os.makedirs(tmp, exist_ok=True)
    copies = make_copies(args.old)
    try:
        all_ok = _check_composite(copies, tmp) & _check_hertz(copies, tmp)
        if args.full:
            all_ok &= _check_full(tmp)
    finally:
        if not args.keep:
            cleanup(copies, tmp)
    print('ALL PASSED' if all_ok else 'SOME CHECKS FAILED')
    return all_ok


# pytest (PyCharm runs test_*.py files with pytest): two tests, each with its own probe copies; test 1 uses git HEAD
def _with_copies(test):
    tmp = os.path.join(HERE, '_probe_tmp')
    os.makedirs(tmp, exist_ok=True)
    copies = make_copies()
    try:
        return test(copies, tmp)
    finally:
        cleanup(copies, tmp)


def test_composite_unchanged():
    assert _with_copies(_check_composite), 'composite mode differs from the old script (git HEAD): see the printed lines'


def test_hertz_equals_martin():
    assert _with_copies(_check_hertz), "Hertz mode differs from Martin's script: see the printed lines"


if __name__ == '__main__':
    sys.exit(0 if main() else 1)