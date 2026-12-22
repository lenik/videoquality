# bash completion for eval-vmaf

_eval_vmaf()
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
		--out-dir|--samples-dir)
			_filedir -d
			return
			;;
		-r|--ref|--vmaf-bin|--json-out)
			_filedir
			return
			;;
	esac

	if [[ $cur == -* ]]; then
		COMPREPLY=($(compgen -W '--ref -r --compare --quality -q --codec -c --preset --samples --sample-duration --fast --force --no-crop --no-purify --crop --purify --align-fps --subsample --out-dir --keep-outputs --samples-dir --ab-purify --vmaf-bin --json --json-out --progress --verbose -v --quiet --help -h --version' -- "$cur"))
		return
	fi

	_filedir
}

complete -F _eval_vmaf eval-vmaf
