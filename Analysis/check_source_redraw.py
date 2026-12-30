"""Smoke-test notebook code with only submission workbooks in a temporary tree.

Run `python check_source_redraw.py [Ext9 Figure3 ...]` with the plotting environment.
This checks execution, not pixel equivalence or completeness of submitted data.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BOOKS = HERE.parent / 'data' / 'source_data'
NAMES = [f'Ext{i}' for i in range(2, 15)] + ['Figure3', 'Figure4', 'Figure5']


def execute(name, book):
    import matplotlib.pyplot as plt
    import IPython.display as ipd
    ipd.display = lambda *args, **kwargs: None
    namespace = {'__name__': '__main__', 'display': ipd.display}
    notebook = json.loads(Path(name + '.ipynb').read_bytes())
    opened = set()
    expected = Path(book).resolve()

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.suffix.lower() in {'.xlsx', '.npz', '.npy', '.pkl', '.gz', '.tsv', '.csv'}:
            if path.resolve() != expected:
                raise RuntimeError(f'Unexpected data access: {path}')
            opened.add(expected)

    sys.addaudithook(audit)
    for i, cell in enumerate(notebook['cells']):
        if cell['cell_type'] == 'code':
            code = ''.join(cell['source'])
            exec(compile(code, f'{name} cell {i}', 'exec'), namespace)
    plt.close('all')
    if not opened:
        raise RuntimeError(f'No read of {expected.name}')


def check(name):
    if name not in NAMES:
        raise ValueError(name)
    stem = f'Extended_Data_Fig{int(name[3:]):02}' if name.startswith('Ext') else name.replace('Figure', 'Fig')
    source = BOOKS / f'Source_Data_{stem}.xlsx'
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        analysis = root / 'Analysis'
        book = root / 'data' / 'source_data' / source.name
        book.parent.mkdir(parents=True)
        shutil.copyfile(source, book)
        shutil.copytree(HERE / 'vendor', analysis / 'vendor', ignore=shutil.ignore_patterns('__pycache__'))
        for path in [HERE / f'{name}.ipynb', *HERE.glob('*.py')]:
            shutil.copyfile(path, analysis / path.name)
        result = subprocess.run([sys.executable, '-B', 'check_source_redraw.py', '--worker', name, str(book)],
                                cwd=analysis, capture_output=True, text=True, encoding='utf8', errors='replace',
                                env=dict(os.environ, MPLBACKEND='Agg', PYTHONUTF8='1'))
        if result.returncode:
            print(name, 'FAIL', result.stderr[-1600:], flush=True)
            return False
        if source.read_bytes() != book.read_bytes():
            raise RuntimeError(f'Workbook changed: {book.name}')
        files = [p for p in analysis.rglob('*') if p.suffix.lower() in {'.png', '.pdf', '.svg'} and 'vendor' not in p.parts]
        if not files or any(not p.stat().st_size for p in files):
            print(name, 'FAIL: missing or empty exports', flush=True)
            return False
        old = [(p, HERE / p.relative_to(analysis)) for p in files if p.suffix == '.png']
        same = [p for p, ref in old if ref.exists() and hashlib.sha256(p.read_bytes()).digest() == hashlib.sha256(ref.read_bytes()).digest()]
        print(name, 'OK', len(files), 'exports;', len(same), '/', len(old), 'PNG byte matches;',
              'changed or new:', ', '.join(p.name for p, _ in old if p not in same), flush=True)
        return True


if __name__ == '__main__':
    if sys.argv[1:2] == ['--worker']:
        execute(*sys.argv[2:])
    else:
        results = [check(n) for n in (sys.argv[1:] or NAMES)]
        sys.exit(0 if all(results) else 1)
