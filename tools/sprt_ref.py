"""Build build/sprt_ref: the SPRT harness with the engine as it was at a git
ref as `base` and the current engine as `dev`.

    python tools/sprt_ref.py REF OUT_DIR CXX "CXXFLAGS" ENGINE_OBJ...

Called by `make sprt-ref REF=<ref>`. Steps:

  1. Copy src/ as it is at REF into OUT_DIR/ref_src/, renaming the
     namespace `seq` to `seqref` so both engines link into one binary.
  2. Compile every .cpp there into OUT_DIR/obj/.
  3. Compile tools/sprt.cpp with -DSEQ_REF and link it against the ref
     objects and the current engine objects into build/sprt_ref.

Uncommitted changes are on the `dev` side only: the ref is read from git.
"""
import os
import re
import shlex
import subprocess
import sys


def git(*args):
    return subprocess.run(['git', *args], check=True, capture_output=True).stdout


def run(cmd):
    print(' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    ref, out_dir, cxx, cxxflags = sys.argv[1:5]
    engine_objs = sys.argv[5:]
    flags = shlex.split(cxxflags)

    commit = git('rev-parse', '--short', ref + '^{commit}').decode().strip()
    name = f'{ref} ({commit})' if ref != commit else commit
    name = name.replace('"', '').replace('\\', '')

    src_dir = os.path.join(out_dir, 'ref_src')
    obj_dir = os.path.join(out_dir, 'obj')
    for d in (src_dir, obj_dir):
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(d):
            os.remove(os.path.join(d, f))

    files = git('ls-tree', '--name-only', commit, 'src/').decode().split()
    for path in files:
        text = git('show', f'{commit}:{path}').decode('utf-8')
        text = re.sub(r'\bnamespace seq\b', 'namespace seqref', text)
        text = re.sub(r'::seq::', '::seqref::', text)
        with open(os.path.join(src_dir, os.path.basename(path)), 'w',
                  encoding='utf-8', newline='\n') as f:
            f.write(text)

    objs = []
    for fn in sorted(os.listdir(src_dir)):
        if fn.endswith('.cpp'):
            obj = os.path.join(obj_dir, fn[:-4] + '.o')
            run([cxx, *flags, '-I' + src_dir, '-c', os.path.join(src_dir, fn), '-o', obj])
            objs.append(obj)

    exe = os.path.join('build', 'sprt_ref')
    run([cxx, *flags, '-Isrc', '-I' + out_dir, '-DSEQ_REF',
         f'-DSEQ_REF_NAME="{name}"', 'tools/sprt.cpp', *objs, *engine_objs,
         '-o', exe])
    print(f'built {exe}: base = engine at {name}, dev = working tree')


if __name__ == '__main__':
    main()
