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
uv run --frozen python -m benchmarks.reproduce --out "$MTMC_RUN/differences.json"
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

## Replay on Apple Silicon

I ran the verified archive unchanged against its own 29-stream cache.
The cache kept 004 at the original rate. A second copy of 004 was indexed
at 10 Hz for fitting. Their report boxes, labels, embeddings and report
counts were exactly equal. No trajectories from the release were reused.
All 11 original tests passed. The archive and the reorganized package each
matched the measured midpoint and off-grid rough trials at 268 non-seed
times across six methods, the selected review and both single-rate searches.

The local Python version was 3.12.4 on arm64, versus 3.12.16 on the source
Linux host. Both use FFmpeg 7.1.6 and the same pinned Python model stack.
The aggregate replay differs. No original feature cache was supplied, so
attributing the difference to one decoder or kernel would be speculative.

| Seven-view rough selections | Released | Mac |
| --- | ---: | ---: |
| Timed starts | 48 | 48 |
| Labelled non-seed seconds | 10,932 | 10,932 |
| Seconds with a matching measurement | 9,566 | 9,557 |
| Gallery rank one | 6,974 | 6,994 |
| Gallery top three | 8,013 | 8,036 |
| Gallery top five | 8,449 | 8,488 |
| Returned boxes | 5,526 | 5,539 |
| Incorrect returns | 961 | 962 |
| Matched to a different participant | 436 | 433 |
| Longest continuous rival run, seconds | 106 | 106 |

All 168 aggregate rows changed on at least one field. The largest rank-one
change among rough and midpoint panels was a 6.439 percentage point drop
for gallery10 at four-camera midpoints in 025. The seven-view rough change
was +0.183 points. The 025 seven-view detector-click cohort increased
from 17 to 18. That changes the pooled eligible click denominator from 41
to 42 and prevents a like-for-like comparison on this filtered subset.

The 284 searches and 91,314 non-seed query-seconds count rough selections,
midpoints and all attempted clicks exactly once per layout. The filtered
successful clicks form a subset. Counting them again would inflate the
total. The attempted-click protocol substitutes a label box if no detector
box matches. It measures a different behavior from a user who must always
click a detection.

See the [local summary](../benchmarks/results/replay/summary.csv), [all
differences](../benchmarks/results/replay/differences.json), [IoU
audit](../benchmarks/results/replay/overlap.json) and [alternative
histories](../benchmarks/results/replay/paths.json). The differences file
orders every pair as released value followed by local value. Full aggregates
are independent of the derived tracking methods. Use one common local
extraction for all new paired comparisons.
