# Version is injected by packaging/rpm/Makefile via `zfr version`.
# RPM Version cannot contain '-'; use `zfr version -r` (hyphens → '_').
# srcversion is the unsanitized Meson/git version and names the tarball.
%{!?version:%global version 0.0.0}
%{!?srcversion:%global srcversion %{version}}
%global debug_package %{nil}

Name:           videoquality
Version:        %{version}
Release:        1%{?dist}
BuildArch:      noarch
Summary:        Analyze actual video and audio quality and recommend optimal encoding settings

License:        AGPL-3.0-or-later
URL:            https://github.com/lenik/videoquality
Packager:       Lenik (谢继雷) <videoquality@bodz.net>
Source0:        %{name}-%{srcversion}.tar.xz

BuildRequires:  meson
BuildRequires:  ninja-build
BuildRequires:  python3
BuildRequires:  gettext
BuildRequires:  asciidoctor

Requires:       python3
Requires:       python3-numpy
Requires:       ffmpeg

%description
videoquality inspects video files using ffprobe, ffmpeg, and NumPy to measure
effective resolution (2D FFT spectral roll-off and round-trip SSIM), true
unique frame rate (duplicate-frame cadence), black-bar crop area, 4-class
source health, and spatial/temporal complexity. It recommends non-wasteful
encoding parameters and can optionally transcode videos directly or in batch.

%prep
%setup -q -n %{name}-%{srcversion}

%build
meson setup build \
    --prefix=%{_prefix} \
    --bindir=%{_bindir} \
    --datadir=%{_datadir} \
    --mandir=%{_mandir} \
    --sysconfdir=%{_sysconfdir} \
    --localstatedir=%{_localstatedir} \
    --buildtype=plain
meson compile -C build

%install
meson install -C build --destdir=%{buildroot}

%files
%{_bindir}/videoquality
%{_bindir}/audioquality
%{_bindir}/eval-vmaf
%{_datadir}/videoquality/
%{_datadir}/bash-completion/completions/videoquality
%{_datadir}/bash-completion/completions/audioquality
%{_datadir}/bash-completion/completions/eval-vmaf
%{_mandir}/man1/videoquality.1*
%{_mandir}/man1/audioquality.1*
%{_mandir}/man1/eval-vmaf.1*
%{_mandir}/*/man1/videoquality.1*
%{_mandir}/*/man1/audioquality.1*
%{_mandir}/*/man1/eval-vmaf.1*
%{_datadir}/doc/%{name}/
%{_datadir}/locale/*/LC_MESSAGES/videoquality.mo

%changelog
* Tue Dec 22 2026 Lenik <videoquality@bodz.net>
- Update dependencies (ffmpeg, python3-numpy), BuildArch: noarch, and Meson %files.
* Thu Aug 20 2026 Lenik <videoquality@bodz.net>
- Align spec with debian/control (Meson, AGPL-3.0-or-later).
- Version comes from `zfr version`, the same method meson.build uses.
