"""Recompute the published scores and exercise both CPU suites in isolation."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent

def run(folder, *args, capture=False):
    return subprocess.run([sys.executable, '-B', *args], cwd=folder,
                          check=True, stdout=subprocess.PIPE if capture else None).stdout

if __name__ == '__main__':
    evidence = root / 'evidence'
    if not (evidence / "integration.zip").exists() and not (evidence / "previous").exists():
        print("Private evidence absent. Skipping archived score verification.")
    else:
        actual = json.loads(run(evidence, 'verify.py', capture=True))
        if actual != json.loads((evidence / 'audit.json').read_bytes()):
            raise ValueError('Recomputed scores differ from audit.json')
        print('Five chains verified. Recorded benchmark scores reproduced.', flush=True)
    with tempfile.TemporaryDirectory() as temp:
        for name in ['prior', 'integration']:
            folder = Path(temp) / name
            shutil.copytree(root / name, folder, ignore=shutil.ignore_patterns(
                'cpu-143','local','workflows','__pycache__'))
            if name == 'prior':
                run(folder, 'run_ufm_ooe_b7_b12.py')
                run(folder, '-m', 'unittest', '-v', 'test_143')
            else:
                run(folder, 'workflow.py', 'workflows')
                run(folder, 'integrated.py', 'cpu', 'local')
                run(folder, 'tests.py', '-v')
