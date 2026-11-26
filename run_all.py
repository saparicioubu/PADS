"""Run the complete numerical reproduction workflow in dependency order."""
import os
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
SCRIPTS = ('reproduce.py','extend.py','remediation.py','holistic.py','advanced.py',
           'grid_check.py','finite_rate.py','benchmark.py','certificates.py',
           'monte_carlo.py','frontier.py')
def main():
    for directory in ('data', 'figures'):
        (ROOT / directory).mkdir(exist_ok=True)
    env = dict(os.environ, MPLBACKEND='Agg', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for script in SCRIPTS:
        print(f'Running {script}', flush=True)
        subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests'], cwd=ROOT, check=True)
if __name__ == '__main__':
    main()
