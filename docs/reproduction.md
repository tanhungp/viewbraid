# Reproducing the historical study

From the root of a fresh checkout, use Python 3.12 and a working FFmpeg and
ffprobe on PATH. First read [data usage](../data/README.md). Allow 10 GB for
the original study and additional space for the new recordings.

```sh
uv sync --frozen
umask 077
export MTMC_CACHE="$PWD/.local/cache"
export MTMC_RUN="$PWD/.local/replication"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --frozen python -m unittest discover -v
uv run --frozen mtmc inputs --download --workers 2
uv run --frozen mtmc inputs
uv run --frozen python -m mtmc.dense --workers 2
uv run --frozen mtmc benchmark
uv run --frozen python -m mtmc.routes --models "$MTMC_RUN/models"
uv run --frozen python -m mtmc.audit
uv run --frozen python -m scripts.check_replay --models "$MTMC_RUN/models"
uv run --frozen python -m scripts.check_review --models "$MTMC_RUN/models"
```

For the short example only, use `mtmc inputs --download --which example`
and `python -m mtmc.dense --example` in the same environment. Then run
`sh examples/search.sh`. Omit `--download` to verify existing inputs offline.
The cache holds sensitive data. Use a new run path for each experiment and
a new cache if the detector, decoder, tracker or input files change.

The original code used Linux x86 with OpenVINO CPU and FFmpeg 7.1.6. Exact
rounding, box coordinates, ties and threshold decisions may differ across
hardware. Pair methods on one index. The original verifier needs the complete
private archive including its media. To verify the imported subset against
its manifest, check out `baseline-v2` in a separate worktree and run
`shasum -a 256 -c IMPORT.sha256` there.

## Minimal local FFmpeg build used for extraction on macOS

The extraction build needs no network or video encoder at run time. Download
the [official 7.1.6 release](https://ffmpeg.org/releases/ffmpeg-7.1.6.tar.xz)
and verify it before use. The observed archive SHA-256 was
`d1406dea139dba8b99409d78222272fe25fe30cc5dad7e11c70874f45e4ed17f`.
In its extracted source directory run the following commands.

```sh
./configure --disable-everything \
  --disable-doc \
  --disable-network \
  --disable-autodetect \
  --disable-debug \
  --disable-ffplay \
  --enable-ffmpeg \
  --enable-ffprobe \
  --enable-decoder=mpeg4,h264,mjpeg,rawvideo \
  --enable-demuxer=avi,mov \
  --enable-parser=mpeg4video,h264 \
  --enable-encoder=rawvideo \
  --enable-protocol=file,pipe \
  --enable-muxer=rawvideo \
  --enable-filter=select,scale,format,trim
make -j3 ffmpeg ffprobe
export PATH="$PWD:$PATH"
```

These two external programs cover the benchmark. They do not rebuild the
historical edited film. No FFmpeg or Intel network binary is redistributed.
