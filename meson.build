project(
    'videoquality',
    version: run_command(
        'sh',
        '-c', '''
        v=$(
            command -v zfr >/dev/null 2>&1 && zfr version 2>/dev/null || true
        )
        if [ -z "$v" ] && [ -f VERSION ]; then
            v=$(head -n1 VERSION | tr -d '\r')
            v=${v#v}
        fi
        if [ -z "$v" ]; then
            v="0.0.0" # FIXED TO 0.0.0, DO NOT MODIFY
        fi
        printf '%s' "$v"
        ''',
        check: false,
    ).stdout().strip(),
    license: 'AGPL-3.0-or-later',
)

project_author = 'Lenik'
project_email = 'videoquality@bodz.net'
project_year = 2026

py = import('python').find_installation('python3')
fs = import('fs')
asciidoctor = find_program('asciidoctor', required: true)

prefix = get_option('prefix')
bindir = prefix / get_option('bindir')
datadir = prefix / get_option('datadir')
localedir = prefix / get_option('localedir')
mandir = prefix / get_option('mandir')
pkgdatadir = datadir / meson.project_name()
pkgdocdir = datadir / 'doc' / meson.project_name()

subdir('po')

videoquality_exe = custom_target(
    'videoquality',
    input: 'src/videoquality.py',
    output: 'videoquality',
    command: [
        py,
        '-c',
        'import os, shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2]); os.chmod(sys.argv[2], 0o755)',
        '@INPUT@',
        '@OUTPUT@',
    ],
    build_by_default: true,
    install: true,
    install_dir: bindir,
)

eval_vmaf_exe = custom_target(
    'eval-vmaf',
    input: 'src/eval_vmaf.py',
    output: 'eval-vmaf',
    command: [
        py,
        '-c',
        'import os, shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2]); os.chmod(sys.argv[2], 0o755)',
        '@INPUT@',
        '@OUTPUT@',
    ],
    build_by_default: true,
    install: true,
    install_dir: bindir,
)

audioquality_exe = custom_target(
    'audioquality',
    input: 'src/audioquality.py',
    output: 'audioquality',
    command: [
        py,
        '-c',
        'import os, shutil, sys; shutil.copyfile(sys.argv[1], sys.argv[2]); os.chmod(sys.argv[2], 0o755)',
        '@INPUT@',
        '@OUTPUT@',
    ],
    build_by_default: true,
    install: true,
    install_dir: bindir,
)

vq_sources = [
    'src/vq/__init__.py',
    'src/vq/fmt.py',
    'src/vq/probe.py',
    'src/vq/health.py',
    'src/vq/spatial.py',
    'src/vq/analyze.py',
    'src/vq/metrics.py',
    'src/vq/progress.py',
    'src/vq/hull.py',
    'src/vq/recommend.py',
    'src/vq/profile.py',
    'src/vq/encode.py',
    'src/vq/batch.py',
    'src/vq/report.py',
    'src/vq/eval.py',
]

aq_sources = [
    'src/aq/__init__.py',
    'src/aq/probe.py',
    'src/aq/dsp.py',
    'src/aq/analyze.py',
    'src/aq/codecs.py',
    'src/aq/metrics.py',
    'src/aq/recommend.py',
    'src/aq/encode.py',
    'src/aq/report.py',
]

vq_build_pkg = custom_target(
    'vq-pkg',
    input: vq_sources,
    output: 'vq',
    command: [
        py,
        '-c',
        'import os, shutil, sys; dst = sys.argv[1]; os.makedirs(dst, exist_ok=True); [shutil.copy2(p, os.path.join(dst, os.path.basename(p))) for p in sys.argv[2:]]',
        '@OUTPUT@',
        '@INPUT@',
    ],
    build_by_default: true,
)

aq_build_pkg = custom_target(
    'aq-pkg',
    input: aq_sources,
    output: 'aq',
    command: [
        py,
        '-c',
        'import os, shutil, sys; dst = sys.argv[1]; os.makedirs(dst, exist_ok=True); [shutil.copy2(p, os.path.join(dst, os.path.basename(p))) for p in sys.argv[2:]]',
        '@OUTPUT@',
        '@INPUT@',
    ],
    build_by_default: true,
)

install_data(
    vq_sources,
    install_dir: pkgdatadir / 'vq',
)

install_data(
    aq_sources,
    install_dir: pkgdatadir / 'aq',
)

install_data(
    'VERSION',
    install_dir: pkgdatadir,
)

install_data(
    'videoquality.bash',
    install_dir: datadir / 'bash-completion' / 'completions',
    rename: 'videoquality',
)

install_data(
    'eval-vmaf.bash',
    install_dir: datadir / 'bash-completion' / 'completions',
    rename: 'eval-vmaf',
)

install_data(
    'audioquality.bash',
    install_dir: datadir / 'bash-completion' / 'completions',
    rename: 'audioquality',
)

install_data(
    [
        'LICENSE',
        'README.md',
        'README-zh_CN.md',
    ],
    install_dir: pkgdocdir,
)

man_asciidoctor_cmd = [
    asciidoctor,
    '-b', 'manpage',
    '-a', 'project-version=' + meson.project_version(),
    '-a', 'project-year=@0@'.format(project_year),
    '-a', 'project-author=' + project_author,
    '-a', 'project-email=' + project_email,
    '-o', '@OUTPUT@',
    '@INPUT@',
]

custom_target(
    'videoquality-man',
    input: 'man/videoquality.adoc',
    output: 'videoquality.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / 'man1',
)

custom_target(
    'eval-vmaf-man',
    input: 'man/eval-vmaf.adoc',
    output: 'eval-vmaf.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / 'man1',
)

custom_target(
    'audioquality-man',
    input: 'man/audioquality.adoc',
    output: 'audioquality.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / 'man1',
)

subdir('man')

test(
    'python-unit',
    py,
    args: ['-m', 'unittest', 'discover', '-s', (meson.project_source_root() / 'tests'), '-p', 'test_*.py'],
    timeout: 120,
    env: [
        'PYTHONPATH=' + (meson.project_source_root() / 'src'),
        'VIDEOQUALITY_LOCALEDIR=' + (meson.project_build_root() / 'po'),
    ],
)

run_target(
    'posync',
    command: [
        find_program('zfr'),
        'translate',
        '--sync',
        '-C', meson.project_source_root(),
    ],
)

run_target(
    'look',
    command: [
        find_program('zfr'),
        'build',
        '--look',
        '-C', meson.project_source_root(),
        '-b', meson.project_build_root(),
    ],
)

run_target(
    'install-symlinks',
    command: [
        'bash',
        '-euc', '''
            prefix="@0@"
            bindir="@1@"
            datadir="@2@"
            mandir="@3@"
            mkdir -p "$bindir" "$datadir/bash-completion/completions" "$mandir/man1"
            sudo ln -sfn "@BUILD_ROOT@/videoquality" "$bindir/videoquality"
            sudo ln -sfn "@BUILD_ROOT@/audioquality" "$bindir/audioquality"
            sudo ln -sfn "@BUILD_ROOT@/eval-vmaf" "$bindir/eval-vmaf"
            sudo ln -sfn "@BUILD_ROOT@/videoquality.1" "$mandir/man1/videoquality.1"
            sudo ln -sfn "@BUILD_ROOT@/audioquality.1" "$mandir/man1/audioquality.1"
            sudo ln -sfn "@BUILD_ROOT@/eval-vmaf.1" "$mandir/man1/eval-vmaf.1"
            sudo ln -sfn "@SOURCE_ROOT@/videoquality.bash" "$datadir/bash-completion/completions/videoquality"
            sudo ln -sfn "@SOURCE_ROOT@/audioquality.bash" "$datadir/bash-completion/completions/audioquality"
            sudo ln -sfn "@SOURCE_ROOT@/eval-vmaf.bash" "$datadir/bash-completion/completions/eval-vmaf"
            printf "Symlinks installed under %s\n" "$prefix"
        '''.format(get_option('prefix'), bindir, datadir, mandir),
    ],
)

run_target(
    'uninstall-symlinks',
    command: [
        'bash',
        '-euc', '''
            prefix="@0@"
            bindir="@1@"
            datadir="@2@"
            mandir="@3@"
            for p in "$bindir/videoquality" "$bindir/audioquality" "$bindir/eval-vmaf" "$mandir/man1/videoquality.1" "$mandir/man1/audioquality.1" "$mandir/man1/eval-vmaf.1" "$datadir/bash-completion/completions/videoquality" "$datadir/bash-completion/completions/audioquality" "$datadir/bash-completion/completions/eval-vmaf"
            do
                if [ -L "$p" ]; then
                    sudo rm -f "$p"
                    printf "Removed %s\n" "$p"
                else
                    printf "Skipped (not a symlink): %s\n" "$p"
                fi
            done
        '''.format(get_option('prefix'), bindir, datadir, mandir),
    ],
)
