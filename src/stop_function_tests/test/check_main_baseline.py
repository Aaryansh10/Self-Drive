#!/usr/bin/env python3
"""Verify that branch-specific changes do not alter main-owned files outside StopActionServer."""
from pathlib import Path
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
BASELINE = sys.argv[1] if len(sys.argv) > 1 else 'origin/main'
ALLOWED = {'src/stop_action_ws/stop_action/src/stop_action.cpp'}


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT).decode()


objects = {}
for line in git('ls-tree', '-r', BASELINE).splitlines():
    metadata, path = line.split('\t', 1)
    objects[path] = metadata.split()[2]
candidates = set(git('diff', '--no-renames', '--name-only', 'HEAD', BASELINE).splitlines())
candidates.update(git('diff', '--no-renames', '--name-only', 'HEAD').splitlines())
candidates.update(git('ls-files', '--others', '--exclude-standard').splitlines())
differences = []
for name in sorted(candidates & objects.keys()):
    path = ROOT / name
    if not path.is_file():
        differences.append(name)
        continue
    data = path.read_bytes()
    blob = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    if blob != objects[name]:
        differences.append(name)
unexpected = set(differences) - ALLOWED
print('Baseline:', BASELINE, git('rev-parse', '--short', BASELINE).strip())
print('Changed main-owned files:', ', '.join(differences) or 'none')
if unexpected:
    raise SystemExit('FAIL: unexpected main-owned changes: ' + ', '.join(sorted(unexpected)))
print('PASS: main-owned files preserved except the allowed stop action implementation')
