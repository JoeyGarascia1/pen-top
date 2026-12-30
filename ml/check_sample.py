#!/usr/bin/env python3
"""
Checks a recorded practice line: is everything there that is needed to train on it and to work it out again later?

  python3 check_sample.py                    newest sample of the project this file lies in (or of the current folder)
  python3 check_sample.py path/to/sample.json [more.json ...]
  python3 check_sample.py --all              every saved sample, one line each

Reads only. Prints OK / WARN / BAD per item; the exit code is 1 when anything is BAD.
"""
import json, math, sys
from pathlib import Path
import cv2
import numpy as np

HERE = next((p for p in [Path.cwd(), *Path(__file__).resolve().parents] if (p / "ml/data/personal").is_dir()), Path.cwd())


def med(a):
    return float(np.median(a)) if len(a) else float("nan")


def open_video(path):
    """Open video via OpenCV FFmpeg backend explicitly (better H.264/MP4 handling), falling back to default if needed."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(str(path))
    return cap


def fix_monotonic_pts(times, default_dt_ms=33.33):
    """Guard against H.264 FFmpeg AV_NOPTS_VALUE trailing/flushed 0.0 or non-monotonic timestamps.
    Leaves normal strictly-increasing WebM/MP4 timestamps 100% untouched."""
    arr = np.asarray(times, dtype=float).copy()
    n = len(arr)
    if n < 2:
        return arr
    diffs = np.diff(arr)
    if np.all(np.isfinite(arr)) and np.all(diffs > 0):
        return arr
    pos = diffs[np.isfinite(diffs) & (diffs > 0)]
    med_dt = float(np.median(pos)) if len(pos) > 0 else float(default_dt_ms)
    if not (math.isfinite(med_dt) and med_dt > 0):
        med_dt = float(default_dt_ms)
    if not math.isfinite(arr[0]):
        arr[0] = 0.0
    for i in range(1, n):
        if not math.isfinite(arr[i]) or arr[i] <= arr[i - 1]:
            arr[i] = arr[i - 1] + med_dt
    return arr


def read_clip(path, keep=None, sample_count=None):
    """Frame times (ms from the first frame), size, and gray frames (all, only those in `keep`, or ~`sample_count` evenly spaced in one pass)."""
    cap, t, g, size = open_video(path), [], {}, None
    fps = cap.get(cv2.CAP_PROP_FPS)
    default_dt = (1000.0 / fps) if (math.isfinite(fps) and 10.0 <= fps <= 240.0) else 33.33
    stride = 1
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            i = len(t)
            t.append(cap.get(cv2.CAP_PROP_POS_MSEC))
            size = (f.shape[1], f.shape[0])
            if sample_count is not None:
                if sample_count > 0 and i % stride == 0:
                    g[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                    if len(g) >= 2 * sample_count:
                        stride *= 2
                        g = {k: v for k, v in g.items() if k % stride == 0}
            elif keep is None or i in keep:
                g[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()
    if sample_count is not None and sample_count > 0 and len(g) > sample_count:
        keys = sorted(g)
        pick = {keys[int(idx)] for idx in np.linspace(0, len(keys) - 1, sample_count)}
        g = {k: g[k] for k in keys if k in pick}
    return fix_monotonic_pts(t, default_dt_ms=default_dt), size, g


def patch(g, x, y, r=20):
    x, y = int(round(x)), int(round(y))
    if x < r or y < r or x + r >= g.shape[1] or y + r >= g.shape[0]:
        return None
    p = g[y - r : y + r, x - r : x + r].astype(np.float32).ravel()
    p -= p.mean()
    n = np.linalg.norm(p)
    return p / n if n > 60 else None


def align(clip_t, frames, tt, xy, lo, hi):
    """
    Page-clock time of the clip's first frame. Frame times in the clip are exact but count from its first frame, so the start can only
    be one of the tracked frame times. Of those that fit, the right one shows the same picture (the pen top) at every tracked position.
    Returns [(sameness 0-1, start ms, share of clip frames that meet a tracked frame, rms ms)], best first.
    """
    if len(tt) < 2:
        return []
    good = np.isfinite(xy[:, 0])
    out = []
    for s in tt[(tt >= lo) & (tt <= hi)]:
        at = clip_t + s
        inside = (at >= tt[0] - 5) & (at <= tt[-1] + 5)
        if inside.sum() < 10:
            continue
        j = np.clip(np.searchsorted(tt, at), 1, len(tt) - 1)
        j -= (at - tt[j - 1]) < (tt[j] - at)
        d = at - tt[j]
        d_med = med(d[inside])
        hit = inside & (np.abs(d - d_med) < 6)
        if hit.sum() < 10:
            continue
        P = [p for i in frames if hit[i] and good[j[i]] and (p := patch(frames[i], *xy[j[i]])) is not None]
        same = float(np.linalg.norm(np.mean(P, 0)) ** 2) if len(P) >= 8 else float("nan")  # mean correlation of all pairs
        out.append((same, float(s - d_med), float(hit.sum() / max(1, inside.sum())), float(np.std(d[hit]))))
    return sorted(out, key=lambda o: -(o[0] if o[0] == o[0] else o[2] - 2))


def streams(S, cam):
    """Every take's raw track of one camera: [(clip name, times, xy with nan where lost, start-call ms or None, framesSent or None)]"""
    out = []
    takes = (S.get("captureMeta") or {}).get("takes")
    if takes:
        for k in takes:
            c = (k.get("cams") or {}).get(cam)
            if c:
                r = c.get("rows") or []
                out.append((c.get("clip"), np.array([v[0] for v in r], float), np.array([v[1:3] if len(v) > 5 else [np.nan, np.nan] for v in r], float).reshape(-1, 2), c.get("startCallMs"), c.get("framesSent")))
    else:
        r = [p for ln in S.get("stereoRawLines") or [] for p in ln.get(cam, [])]
        out.append(((S.get("clips") or {}).get(cam), np.array([p["t"] for p in r], float), np.array([[p["x"], p["y"]] if p["v"] else [np.nan, np.nan] for p in r], float).reshape(-1, 2), None, None))
    return out


def check(path, brief=False):
    S = json.loads(Path(path).read_text())
    p_res = Path(path).resolve()
    root = next((p for p in p_res.parents if (p / "clips").is_dir()), p_res.parents[3] if len(p_res.parents) > 3 else HERE)
    res = []
    say = lambda tag, msg: res.append((tag, msg))
    meta = S.get("captureMeta") or {}
    two = "cam2" in meta or S.get("source") == "stereo-3d"
    text = str(S.get("text", "")).strip()
    n = len(text.replace(" ", ""))
    say("OK" if n else "BAD", f'text: "{text}" (prompt {S.get("promptIndex", "own text")}, {S.get("promptSplit", "no split given")})')

    # --- did the two cameras still agree while this was written? (the red "tracking is off" alarm)
    for i, k in enumerate(meta.get("takes") or [], 1):
        if k.get("offTrack"):
            say("BAD", f"take {i}: the tracking slipped, the cameras disagreed by {k.get('worstMissMm', float('nan')):.1f} mm (good is under 1.5). Record this line again; tuning leaves it out")

    # --- the line itself
    lines = S.get("lines") or []
    pts = [p for ln in lines for p in ln if not p.get("gap")]
    if not pts:
        say("BAD", "no pen path saved")
    else:
        dur = (pts[-1]["t"] - pts[0]["t"]) / 1000
        say("OK" if 0.15 <= dur / max(1, n) <= 2.5 else "WARN", f"path: {len(pts)} points, {dur:.1f} s, {dur / max(1, n):.2f} s a letter")
        if len(lines) != max(1, len(text.splitlines())):
            say("WARN", f"{len(lines)} written lines for {len(text.splitlines())} line of text; training joins them in this order, so make sure that is what was written")
    if two and S.get("source") != "stereo-3d":
        say("BAD", "two cameras were on but this line has no 3D path: 3D was not calibrated")
    if S.get("source") == "stereo-3d" and pts:
        x, y, z = (np.array([p.get(k, np.nan) for p in pts], float) for k in ("xMm", "yMm", "zMm"))
        z_thr = max(0.95, (S.get("stereoCalib") or {}).get("zThreshMm", 0.95))
        w = float(np.nanpercentile(x, 98) - np.nanpercentile(x, 2)) if np.isfinite(x).any() else float("nan")
        down = float(np.mean(z[np.isfinite(z)] < z_thr)) if np.isfinite(z).any() else float("nan")
        miss_vals = np.array([p.get("missMm", np.nan) for p in pts], float)
        miss = float(np.nanmedian(miss_vals)) if np.isfinite(miss_vals).any() else float("nan")
        say("OK" if 1.2 <= w / max(1, len(text)) <= 15 else "WARN", f"written width {w:.0f} mm, {w / max(1, len(text)):.1f} mm a character")
        on = np.isfinite(x + y + z) & (z < z_thr)
        if on.sum() > 20:
            rest = y[on] - np.polyval(np.polyfit(x[on], y[on], 1), x[on])
            high = np.percentile(rest, 95) - np.percentile(rest, 5)
            say("OK" if high <= 15 else "WARN" if high <= 22 else "BAD", f"written height {high:.0f} mm (a single line of normal writing is 4 to 12 mm)")
        say("OK" if 0.35 <= down <= 0.98 else "WARN", f"pen on paper {100 * down:.0f}% of the time (from the saved height)")
        if math.isnan(miss):
            say("WARN", "the two cameras disagree: no missMm values saved")
        else:
            say("OK" if miss <= 1.5 else "WARN" if miss <= 3 else "BAD", f"the two cameras disagree by {miss:.2f} mm (median; under 1.5 is good)")

    # --- calibration
    C = S.get("stereoCalib")
    if two:
        need = ["cam1", "cam2", "R", "t", "dt0Ms", "scaleMm", "Lu", "p0", "ex", "ey", "np", "zThreshMm"]
        gone = [k for k in need if not C or k not in C]
        if gone:
            say("BAD", "calibration missing: " + ", ".join(gone))
        else:
            reproj = C.get("reprojPx", float("nan"))
            az = C.get("azimuthDeg", float("nan"))
            piv = C.get("pivotRmsMm", float("nan"))
            sigz = C.get("sigmaZMm", float("nan"))
            dt0 = C.get("dt0Ms", float("nan"))
            penl = C.get("penLengthMm", float("nan"))
            ok = reproj < 1.5 and 35 <= az <= 110 and piv < 4 and sigz < 0.8
            say("OK" if ok else "WARN", f"calibration: {az:.0f} deg apart, {reproj:.2f} px, pivot {piv:.1f} mm, paper {sigz:.2f} mm, delay {dt0:.0f} ms, pen {penl:.0f} mm")
        raw = meta.get("calibration")
        steps_list = (raw or {}).get("steps") or []
        by_step = {}
        for s in steps_list:
            if s.get("result") == "ok" and s.get("step") in ("wave", "pivot", "horiz", "vert"):
                by_step[s["step"]] = s
        if set(by_step) >= {"wave", "pivot", "horiz", "vert"}:
            ordered = [by_step[k] for k in ("wave", "pivot", "horiz", "vert")]
            seen, films = [], []
            for s in ordered:
                cams = (s.get("take") or {}).get("cams") or {}
                if not cams:
                    continue
                c1 = (cams.get("cam1") or {}).get("rows") or []
                c2 = (cams.get("cam2") or {}).get("rows") or []
                seen.append(f"{s['step']} {sum(len(r) > 5 for r in c1)}/{sum(len(r) > 5 for r in c2)}")
                films.extend(c.get("clip") for c in cams.values() if isinstance(c, dict))
            have = sum(bool(f) and (root / "clips" / f).is_file() for f in films)
            say("OK" if have == 8 else "WARN", f"calibration can be solved again: tracked frames cam1/cam2 {', '.join(seen)}; {have} of 8 films")
        else:
            tries = steps_list
            if tries: say("BAD", f"calibration was never finished: {len(tries)} tries saved, last answer: {str(tries[-1].get('result', ''))[:90]}")
            else: say("BAD", "raw calibration data not saved: this calibration can never be solved again with a better method")

    # --- saved audio clips (optional per-take sound)
    takes_list = meta.get("takes") or []
    for idx, tk in enumerate(takes_list, 1):
        snd = tk.get("sound")
        if not isinstance(snd, dict):
            continue
        sname = f"take {idx} sound" if len(takes_list) > 1 else "sound"
        sclip = snd.get("clip")
        snote = snd.get("note")
        if sclip:
            sf = root / "clips" / sclip
            if sf.is_file() and sf.stat().st_size > 0:
                if snote:
                    say("WARN", f"{sname}: {snote} (saved {sclip}, {sf.stat().st_size / 1024:.0f} KB)")
                else:
                    say("OK", f"{sname}: {sclip} ({sf.stat().st_size / 1024:.0f} KB)")
            else:
                say("WARN", f"{sname}: audio clip missing or empty ({sclip})" + (f"; {snote}" if snote else ""))
        elif snote:
            say("WARN", f"{sname}: {snote}")
        else:
            say("WARN", f"{sname}: no audio clip saved")

    # --- cameras, clips, clocks
    spans = {}
    for cam in ("cam1", "cam2") if two else ("cam1",):
        m = meta.get(cam) or {}
        sett = m.get("settings") or {}
        odd = [k for k in ("backgroundBlur",) if sett.get(k)]  # Chrome tells a page about Portrait only, not about Center Stage, Reactions, Studio or Edge Light
        if odd:
            say("BAD", f"{cam}: camera effect on: {', '.join(odd)}")
        T = streams(S, cam)
        for i, (clip, tt, xy, call, sent) in enumerate(T):
            name = cam + (f" take {i + 1}" if len(T) > 1 else "")
            f = root / "clips" / clip if clip else None
            if len(tt) > 5:
                lost = ~np.isfinite(xy[:, 0])
                dt = np.diff(tt)
                med_dt = max(1.0, med(dt))
                run = max((len(r) for r in "".join("1" if v else "0" for v in lost).split("0")), default=0)
                share = 100 * lost.mean()
                # Single missed frames hardly hurt the reading (15-30% of a 60 fps camera: 1-2 more letters in 100 wrong, every second one: 3-5), holes of
                # a tenth of a second and more do (15% of the time in such holes: 7-11 more). The films hold the frames this page missed.
                span = max(1.0, tt[-1] - tt[0])
                rate = 1000.0 * (len(tt) - 1) / span
                hole = 100.0 * dt[dt > 100].sum() / span
                miss_txt = f", {100 * max(0, 1 - len(tt) / sent):.0f}% of the camera's frames missed" if sent else ""
                tag = "BAD" if (share >= 15 or hole >= 10 or rate < 20) else ("WARN" if (share >= 3 or hole >= 2 or rate < (24 if cam == "cam1" else 32)) else "OK")
                say(tag, f"{name} track: {len(tt)} frames, {rate:.0f} a second{miss_txt}, {hole:.1f}% of the time in holes over 100 ms (longest gap {dt.max():.0f} ms), pen lost {share:.1f}% (longest {run * med_dt:.0f} ms)")
            elif clip or two:
                say("BAD", f"{name}: no raw track saved")
            if not f or not f.is_file():
                say("BAD", f"{name}: no video")
                continue
            ct, size, frames = read_clip(f, sample_count=60 if len(tt) > 20 else 0)
            if len(ct) < 10:
                say("BAD", f"{name}: video cannot be read ({len(ct)} frames)")
                continue
            gap = np.diff(ct)
            med_gap = med(gap)
            mbit = f.stat().st_size * 8 / max(1, ct[-1]) / 1000
            fps_est = (1000.0 / med_gap) if (math.isfinite(med_gap) and med_gap > 0) else 0.0
            fine = size == (m.get("width"), m.get("height")) and size[0] >= 1280 and mbit > 1.5 and med_gap > 0 and gap.max() < 4 * med_gap
            say("OK" if fine else "WARN", f"{name} video: {size[0]}x{size[1]}, {len(ct)} frames, {ct[-1] / 1000:.1f} s, {fps_est:.0f} fps, {mbit:.1f} Mbit/s, longest gap {gap.max():.0f} ms")
            if len(tt) > 20:
                # frames in which the pen moves fast tell neighbouring start times apart
                lo, hi = (call - 60, call + 400) if call else (tt[0] - 1, tt[0] + 700)
                cand = align(ct, frames, tt, xy, lo, hi)
                if not cand:
                    say("BAD", f"{name}: video and track do not fit together")
                else:
                    best, second = cand[0], cand[1] if len(cand) > 1 else (0.0, 0.0, 0.0, 0.0)
                    sec_same = second[0] if not np.isnan(second[0]) else 0.0
                    sure = (not np.isnan(best[0])) and (best[0] - sec_same > 0.1) and best[0] > 0.5 and best[3] < 1.0
                    say("OK" if sure else "WARN", f"{name} clock: video starts at {best[1]:.1f} ms on the page clock" + (f", {best[1] - call:.0f} ms after the start call" if call else " (no start time saved; found from the pictures)") + f"; {100 * best[2]:.0f}% of its frames were tracked, times agree to {best[3]:.2f} ms, picture match {best[0]:.3f}, next best start {second[0]:.3f}")
                    spans.setdefault(cam, []).append((best[1], best[1] + ct[-1]))
    if two and len(spans.get("cam1", [])) == len(spans.get("cam2", [])) > 0:
        for a, b in zip(spans["cam1"], spans["cam2"]):
            off = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
            say("OK" if off < 400 else "BAD", f"both videos cover the same time (ends differ by at most {off:.0f} ms)")

    worst = "BAD" if any(t == "BAD" for t, _ in res) else "WARN" if any(t == "WARN" for t, _ in res) else "OK"
    if brief:
        print(f"{worst:4} {Path(path).name}  {text!r}" + "".join(f"\n       {t}: {m}" for t, m in res if t != "OK"))
    else:
        print(f"\n{Path(path).name}")
        for t, m in res:
            print(f"  {t:4} {m}")
        print(f"  ---> {worst}")
    return worst


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    saved = sorted((HERE / "ml/data/personal").glob("*.json"))
    has_dir = False
    if args:
        todo = []
        for a in args:
            p = Path(a)
            if p.is_dir():
                has_dir = True
                todo.extend(sorted(p.glob("*.json")))
            else:
                todo.append(p)
    else:
        todo = saved if "--all" in sys.argv else saved[-1:]
    if not todo:
        sys.exit("No saved samples found. Run this from the project folder, or give a file or folder.")
    brief = "--all" in sys.argv or has_dir
    got = [check(p, brief=brief) for p in todo]
    sys.exit(1 if "BAD" in got else 0)
