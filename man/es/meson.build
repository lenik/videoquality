custom_target(
    'videoquality-man-' + man_lang,
    input: 'videoquality.adoc',
    output: 'videoquality.1',
    command: man_asciidoctor_cmd,
    build_by_default: true,
    install: true,
    install_dir: mandir / man_lang / 'man1',
)
