# bash completion for videoquality

_videoquality()
{
	local cur prev words cword
	_init_completion || return

	case "$prev" in
		-q|--quality)
			COMPREPLY=($(compgen -W 'high balanced compact' -- "$cur"))
			return
			;;
		-c|--codec)
			COMPREPLY=($(compgen -W 'h265 h264 av1 vp9' -- "$cur"))
			return
			;;
		--audio-codec)
			COMPREPLY=($(compgen -W 'auto opus aac mp3 flac copy' -- "$cur"))
			return
			;;
		-o|--output|-p|--profile|--vmaf-bin)
			_filedir
			return
			;;
	esac

	if [[ $cur == -* ]]; then
		COMPREPLY=($(compgen -W '--quality -q --min-vmaf --codec -c --audio-codec --no-audio-analyze --keep-surround --preset --output -o --apply -a --profile -p --recursive -r --progress --verify --vmaf-bin --no-vbv --no-purify --json --ffmpeg-cmd --fast --samples --sample-duration --no-crop --force --dry-run --verbose -v --quiet --help -h --version' -- "$cur"))
		return
	fi

	_filedir
}

complete -F _videoquality videoquality
