# bash completion for audioquality

_audioquality()
{
	local cur prev words cword
	_init_completion || return

	case "$prev" in
		-q|--quality)
			COMPREPLY=($(compgen -W 'high balanced compact' -- "$cur"))
			return
			;;
		-c|--codec)
			COMPREPLY=($(compgen -W 'auto opus aac mp3 flac' -- "$cur"))
			return
			;;
		-o|--output|-p|--profile|--visqol-bin)
			_filedir
			return
			;;
	esac

	if [[ $cur == -* ]]; then
		COMPREPLY=($(compgen -W '--quality -q --codec -c --stream -s --output -o --apply -a --profile -p --recursive -r --keep-surround --verify --visqol-bin --progress --json --ffmpeg-cmd --samples --sample-duration --force --dry-run --verbose -v --quiet --help -h --version' -- "$cur"))
		return
	fi

	_filedir
}

complete -F _audioquality audioquality
