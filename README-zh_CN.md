# videoquality

`videoquality` 使用 `ffprobe`、`ffmpeg` 与 `numpy` 分析视频文件的**真实画面内容质量**，自动推导出不浪费码率的编码参数（黑边裁剪、有效分辨率、真实帧率、编码器与 CRF、码率、音频处理），并支持直接转码或批量原地原子重编码。

## 测量项目

- **黑边裁剪检测**：在多个时间采样窗口运行 `ffmpeg cropdetect` 取共识。
- **有效分辨率检测**：结合 2D FFT 频谱衰减（`numpy.fft.rfft2`）与降采样/升采样往返平均及 10% 最差局部块 SSIM（2160p → 240p），既能识破虚假放大，又保留人脸或局部运动细节。
- **真实帧率（FPS）**：采用 `mpdecimate` 风格 8×8 分块重复帧节拍检测，识别 60 fps 容器中实际只有 15/24/30 fps 的重复帧，同时不误伤平滑摇镜或固定机位画面。
- **ITU-T P.910 SI/TI 与 4 类源视频健康度（`Q_src`）**：检测时域不稳定性（暗光雪花/闪烁）、非自然高频伪影（8×8 DCT 马赛克与振铃）、虚假规格（黑边/伪高分辨率/伪高帧率）及 8-bit 阶梯色带。
- **参考帧净化 + 健康度自适应 VMAF-NEG**：自动构建 `deblock` / `hqdn3d` / `gradfun` 净化滤镜链同步作用于参考帧与编码输入，对存在色带或高噪点的 8-bit 视频自动提升至 10-bit（`yuv420p10le`），并在劣质源上合理放宽目标 VMAF 以避免浪费码率去“保留”噪点与马赛克，采用 `vmaf_v0.6.1neg`（或 SSIM 备选）评分。

## 使用示例

```bash
# 分析视频并打印优化建议与 ffmpeg 命令
videoquality movie.mkv

# 快速启发式模式（跳过 VMAF 试编码标定）
videoquality --fast clip.mp4

# 输出机器可读的 JSON 报告
videoquality --json clip.mp4

# 仅打印推荐的 ffmpeg 命令
videoquality --ffmpeg-cmd -q compact -c av1 clip.mp4

# 分析并直接转码（带进度条）
videoquality --progress clip.mp4 -o clip.optimized.mp4

# 分析一个样本，并将参数递归原地原子重编码到同扩展名文件
videoquality -a -r --progress sample.mp4 ./recordings/
```

### 常用选项

- `-q, --quality {high,balanced,compact}` — 目标画质档位（默认：`balanced`）
- `-c, --codec {h265,h264,av1,vp9}` — 目标视频编码格式（默认：`h265`）
- `--preset PRESET` — 覆盖编码速度预设
- `-o, --output FILE` — 直接转码到 `FILE`（仅限单输入文件）
- `-a, --apply` — 仅分析首个 `SAMPLE` 文件并将参数原子覆盖重编码到所有 `FILES...`（开工前预检可写权限）
- `-r, --recursive` — 与 `-a/--apply` 联用，递归扫描目录中与 `SAMPLE` 同扩展名的文件
- `--progress` — 在 stderr 显示全流程进度条与状态消息
- `--verify` — 使用 VMAF/SSIM 验证转码后画质
- `--no-purify` — 禁用自适应源缺陷净化滤镜
- `--json` — 输出 JSON 报告
- `--ffmpeg-cmd` — 仅输出推荐的 `ffmpeg` 命令
- `--fast` — 跳过试编码 CRF 标定
- `--samples N` / `--sample-duration SEC` — 控制时间轴采样
- `--no-crop` — 禁用黑边裁剪检测
- `--force` / `--dry-run` — 控制转码行为

## 基准评测

可复现的公开样本拉取与 VMAF-NEG 评测脚本位于 `benchmark/` 目录，详见 [`benchmark/README.md`](benchmark/README.md)。

## 构建与测试

### 依赖（Debian 示例）

```bash
sudo apt install meson ninja-build python3 python3-numpy ffmpeg gettext asciidoctor
```

### 配置、构建与测试

```bash
meson setup /build
ninja -C /build
meson test -C /build
```

## 许可证

Copyright (C) 2026 Lenik <videoquality@bodz.net>

采用 **AGPL-3.0-or-later** 许可。  
本项目明确反对 AI 剥削与 AI 霸权，拒绝盲目的 MIT 式许可证和政治上幼稚的 BSD 式许可证。  
完整文本及项目补充条款见 `LICENSE`。
