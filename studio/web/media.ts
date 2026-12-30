import { findSegment, type Archive, type Segment } from "./archive.js";
import { sameInstant } from "./clock.js";
import { type Box, type Observation, type Query } from "./search.js";
import { icon, one } from "./ui.js";

export const screen = `<div class="screen">
  <video muted playsinline preload="auto" disablepictureinpicture aria-hidden="true"></video>
  <div class="signal"><span>Loading…</span></div>
  <svg class="overlay" aria-hidden="true" hidden></svg>
</div>`;

/** One independently disposable decoder. Never show the last frame across a missing interval. */
export class Player {
  private video: HTMLVideoElement;
  private signal: HTMLElement;
  private overlay: SVGElement;
  private segment?: Segment;
  private url?: string;
  private failed = false;
  private time = 0;
  private running = false;
  private starting = true;
  private speed = 1;
  private target?: {
    boxes: Box[];
    size: { width: number; height: number; ptsUs?: number };
    at: number;
    inspect?: (index: number) => void;
  };
  private presentedUs?: number;
  private frameRequest?: number;
  private pending = false;
  private pausedSeek?: { time: number; attempts: number };
  private retry?: number;

  constructor(
    private root: HTMLElement,
    private archive: Archive,
    readonly camera: string,
  ) {
    this.video = one("video", root);
    this.video.muted = true;
    this.signal = one(".signal", root);
    this.overlay = one(".overlay", root);
    this.video.onloadedmetadata = () => {
      const s = this.segment;
      if (!s) return;
      if (
        !Number.isFinite(this.video.duration) ||
        Math.abs(this.video.duration * 1000 - (s.end - s.start)) > 100
      ) {
        return this.error("Duration mismatch");
      }
      this.sync();
    };
    this.video.onloadeddata = this.video.onseeked = this.video.oncanplay = () => this.paint();
    this.video.onerror = () => {
      if (this.segment) this.error("Cannot decode video");
    };
    this.video.onwaiting = () => {
      if (this.running && !this.failed) this.status("Buffering…");
    };
    this.video.onplaying = () => this.paint();
  }
  private error(message: string) {
    this.failed = true;
    this.video.pause();
    this.status(message, "error");
  }
  private status(message: string, state = "pending") {
    this.root.dataset.signal = state;
    this.signal.hidden = false;
    this.video.style.visibility = "hidden";
    this.overlay.setAttribute("hidden", "");
    this.signal.innerHTML = `${icon(state === "gap" ? "camera" : state === "error" ? "alert" : "clock", 22)}<span>${message}</span>`;
  }
  private watchPresentation(s: Segment) {
    if (!this.archive.analysis || !this.video.requestVideoFrameCallback) return;
    const onFrame: VideoFrameRequestCallback = (_, frame) => {
      if (this.segment !== s) return;
      this.presentedUs = Math.round(frame.mediaTime * 1e6);
      if (!this.running && this.target) this.paint();
      this.frameRequest = this.video.requestVideoFrameCallback(onFrame);
    };
    this.frameRequest = this.video.requestVideoFrameCallback(onFrame);
  }
  private clear() {
    if (this.frameRequest !== undefined) this.video.cancelVideoFrameCallback(this.frameRequest);
    this.frameRequest = undefined;
    this.presentedUs = undefined;
    this.segment = undefined;
    clearTimeout(this.retry);
    this.retry = undefined;
    this.pausedSeek = undefined;
    this.pending = false;
    this.video.pause();
    this.video.removeAttribute("src");
    this.video.load();
    const url = this.url;
    this.url = undefined;
    // WebKit can finish a cancelled range request asynchronously after load().
    // Give the disposed decoder time to drop its reference before revoking.
    if (url) window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  destroy() {
    this.video.onloadedmetadata =
      this.video.onloadeddata =
      this.video.oncanplay =
      this.video.onseeked =
      this.video.onwaiting =
      this.video.onplaying =
      this.video.onerror =
        null;
    this.clear();
  }
  /** Give a measurement its own wall-clock instant, even for an off-grid seed. */
  mark(observation: Observation | undefined, query?: Query, at = 0) {
    this.markBoxes(observation ? [observation.box] : undefined, observation?.sample ?? query, at);
  }
  markBoxes(
    boxes: Box[] | undefined,
    size: { width: number; height: number; ptsUs?: number } | undefined,
    at: number,
    inspect?: (index: number) => void,
  ) {
    this.target = boxes?.length && size ? { boxes, size, at, inspect } : undefined;
    this.paint();
  }
  show(time: number, running = false, speed = 1) {
    if ((running || this.time !== time) && !this.overlay.hasAttribute("hidden"))
      this.overlay.setAttribute("hidden", "");
    this.time = time;
    this.running = running;
    this.speed = speed;
    const s = findSegment(this.archive.lanes.get(this.camera), time);
    if (!s) {
      if (this.segment) this.clear();
      const outside = time < this.archive.from || time >= this.archive.to;
      const message = !this.archive.segments.length
        ? "No video attached"
        : outside
          ? "Outside excerpt"
          : this.archive.historical &&
              time >= (this.archive.lanes.get(this.camera)?.at(-1)?.end ?? Infinity)
            ? "Camera ended"
            : "Recording gap";
      if (this.root.dataset.signal !== "gap" || this.signal.textContent !== message)
        this.status(message, "gap");
      return;
    }
    if (this.segment !== s) {
      this.clear();
      this.failed = false;
      this.segment = s;
      this.watchPresentation(s);
      this.starting = true;
      this.status("Loading…");
      if (typeof s.media === "string") this.video.src = s.media;
      else {
        this.url = URL.createObjectURL(s.media);
        this.video.src = this.url;
      }
    }
    this.sync();
  }
  private sync() {
    const v = this.video,
      s = this.segment;
    if (this.failed || !s || !v.readyState) return;
    if (!this.running) v.pause();
    else this.pausedSeek = undefined;
    const wanted = (this.time - s.start) / 1000;
    // Small container rounding differences pass the metadata check. Never
    // reuse the last decoded frame when the declared segment outlasts its file.
    if (wanted >= v.duration) {
      v.pause();
      this.status("File ended before declared end", "gap");
      return;
    }
    const tolerance = this.running && !this.starting ? 0.12 : 0.0005;
    this.starting = false;
    if (!v.seeking && Math.abs(v.currentTime - wanted) > tolerance) {
      if (!this.running) {
        const attempts = this.pausedSeek?.time === this.time ? this.pausedSeek.attempts + 1 : 1;
        if (attempts > 3) {
          this.status("Exact frame unavailable", "error");
          return;
        }
        this.pausedSeek = { time: this.time, attempts };
        this.status("Seeking…");
      }
      v.currentTime = wanted;
    }
    if (v.playbackRate !== this.speed) v.playbackRate = this.speed;
    if (this.running && v.paused && !v.ended && !this.pending) {
      this.pending = true;
      v.play()
        .catch((err: DOMException) => {
          if (this.segment === s && this.running && err.name !== "AbortError")
            this.error("Playback blocked");
        })
        .finally(() => {
          this.pending = false;
        });
    }
    this.paint();
  }
  private paint() {
    const v = this.video,
      s = this.segment;
    if (!s || v.readyState < 2 || v.seeking || this.failed) return;
    const drift = Math.abs(v.currentTime * 1000 + s.start - this.time);
    if (this.time - s.start >= v.duration * 1000) return;
    if (!this.running && drift >= 1) {
      // A paused scrub can overtake a pending seek. WebKit may also signal
      // canplay at the initial timestamp. Recheck after the decoder settles.
      if (this.retry === undefined && this.root.dataset.signal !== "error") {
        this.status("Seeking…");
        this.retry = window.setTimeout(() => {
          this.retry = undefined;
          if (!this.running) this.sync();
        }, 40);
      }
      return;
    }
    this.pausedSeek = undefined;
    if (this.running && drift > 240) {
      this.status("Synchronizing…");
      return;
    }
    if (!this.signal.hidden) this.signal.hidden = true;
    if (v.style.visibility !== "visible") v.style.visibility = "visible";
    if (this.root.dataset.signal !== "ready") this.root.dataset.signal = "ready";
    const mark = this.target;
    const atFrame = mark && !this.running && sameInstant(this.time, mark.at) && drift < 1;
    if (!atFrame || !mark) {
      if (!this.overlay.hasAttribute("hidden")) this.overlay.setAttribute("hidden", "");
      return;
    }
    const { width, height } = mark.size;
    if (v.videoWidth !== width || v.videoHeight !== height) {
      this.overlay.setAttribute("hidden", "");
      this.root.dataset.signal = "wrong-size";
      this.signal.innerHTML = "<span>Box hidden · different video size</span>";
      this.signal.hidden = false;
      return;
    }
    // A file with a different frame rate can have the same dimensions, duration
    // and currentTime. Use the frame actually presented before drawing local boxes.
    if (
      mark.size.ptsUs !== undefined &&
      (this.presentedUs === undefined || Math.abs(mark.size.ptsUs - this.presentedUs) > 2)
    ) {
      this.overlay.setAttribute("hidden", "");
      this.root.dataset.signal = "unverified";
      this.signal.innerHTML =
        this.presentedUs === undefined
          ? typeof v.requestVideoFrameCallback === "function"
            ? "<span>Box hidden · waiting for frame timing</span>"
            : "<span>Box hidden · frame timing unavailable</span>"
          : "<span>Box hidden · presentation timestamp differs</span>";
      this.signal.hidden = false;
      return;
    }
    this.overlay.setAttribute("aria-hidden", String(!mark.inspect));
    this.overlay.setAttribute("viewBox", `0 0 ${width} ${height}`);
    this.overlay.removeAttribute("hidden");
    this.overlay.innerHTML = mark.boxes
      .map(
        ([left, top, right, bottom]) =>
          `<rect x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" vector-effect="non-scaling-stroke" fill="none" stroke="#adfff4" stroke-width="2" rx="3" />`,
      )
      .join("");
    if (mark.inspect) {
      this.overlay.querySelectorAll("rect").forEach((rect, i) => {
        rect.setAttribute("role", "button");
        rect.setAttribute("tabindex", "0");
        rect.setAttribute("aria-label", `Inspect measurement ${i + 1} on camera ${this.camera}`);
        rect.onclick = () => mark.inspect?.(i);
        rect.onkeydown = (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            event.stopPropagation();
            mark.inspect?.(i);
          }
        };
      });
    }
  }
}

/** Playback is derived from one monotonic browser clock, never from a preferred camera. */
export class Transport {
  private last = 0;
  private handle = 0;
  playing = false;
  constructor(private step: (elapsed: number) => boolean) {}
  play() {
    if (this.playing) return;
    this.playing = true;
    this.last = performance.now();
    const update = (timestamp: number) => {
      if (!this.playing) return;
      const elapsed = Math.max(0, timestamp - this.last);
      this.last = timestamp;
      if (!this.step(elapsed)) {
        this.pause();
        return;
      }
      this.handle = requestAnimationFrame(update);
    };
    update(this.last);
  }
  pause() {
    this.playing = false;
    cancelAnimationFrame(this.handle);
  }
}
