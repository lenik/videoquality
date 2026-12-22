custom_target(
    'videoquality-man-' + man_lang,
    input: 'videoquality.adoc',
    output: 'videoquality.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / man_lang / 'man1',
)

custom_target(
    'eval-vmaf-man-' + man_lang,
    input: 'eval-vmaf.adoc',
    output: 'eval-vmaf.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / man_lang / 'man1',
)

custom_target(
    'audioquality-man-' + man_lang,
    input: 'audioquality.adoc',
    output: 'audioquality.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / man_lang / 'man1',
)
