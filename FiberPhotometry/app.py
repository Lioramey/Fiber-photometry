"""Run python app.py and open the local URL."""
import base64
import io
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from textwrap import fill
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import uvicorn
from fastapi import FastAPI, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
from matplotlib import rcParams
from matplotlib.figure import Figure
from scipy.signal import medfilt
import analysis as fp

rcParams["text.parse_math"] = False  # Treat user labels as literal text.
app = FastAPI()
plot_lock = Lock()


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


def save_table(archive, name, header, columns):
    stream = io.StringIO()
    np.savetxt(stream, np.column_stack(columns), delimiter=",", header=header,
               comments="", fmt="%.10g")
    archive.writestr(name + ".csv", stream.getvalue())


def figure(title, xlabel, ylabel):
    fig = Figure(figsize=(9, 3.7), layout="constrained")
    ax = fig.subplots()
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_title(title, loc="left", pad=14)
    ax.spines[["right", "top"]].set_visible(False)
    return fig, ax


def export(fig, archive, name, previews):
    for fmt in ("png", "svg"):
        data = io.BytesIO()
        fig.savefig(data, format=fmt, dpi=200)
        archive.writestr(name + "." + fmt, data.getvalue())
        if fmt == "png":
            previews.append(base64.b64encode(data.getvalue()).decode())


def figure_style(value):
    """Validate plot preferences and supply defaults for older requests."""
    if not isinstance(value, dict):
        raise ValueError("Check the settings under Customize figures.")
    title = " ".join(value.get("title", "").split())
    if len(title) > 80:
        raise ValueError("Keep the figure title within 80 characters.")
    colors = value.get("trace_colors", {})
    if not isinstance(colors, dict) or any(
        not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color)
        for color in colors.values()
    ):
        raise ValueError("Choose a valid trace color for each recording.")
    palette = value.get("heatmap_palette", "RdBu_r")
    if palette not in ("RdBu_r", "PuOr_r", "BrBG"):
        raise ValueError("Choose a heatmap palette from the dropdown.")
    show_sem = value.get("show_sem", True)
    if not isinstance(show_sem, bool):
        raise ValueError("Choose whether to show the SEM shading.")

    style = {"title": title, "trace_colors": colors, "heatmap_palette": palette, "show_sem": show_sem}
    for axis in ("x", "y"):
        key = f"{axis}_limits"
        limits = value.get(key, [None, None])
        if not isinstance(limits, list) or len(limits) != 2 or any(
            limit is not None and (not isinstance(limit, (int, float)) or not np.isfinite(limit))
            for limit in limits
        ):
            raise ValueError(f"Enter numbers or leave the {axis}-axis limits blank.")
        low, high = limits
        if low is not None and high is not None and low >= high:
            raise ValueError(f"The {axis}-axis minimum must be below the maximum.")
        style[key] = limits
    return style


def apply_limits(ax, style, *, mean_plot=False):
    axes = ("x", "y") if mean_plot else ("x",)
    for axis in axes:
        low, high = style[f"{axis}_limits"]
        if low is None and high is None:
            continue
        get_limits, set_limits = (ax.get_xlim, ax.set_xlim) if axis == "x" else (ax.get_ylim, ax.set_ylim)
        current_low, current_high = get_limits()
        low = current_low if low is None else low
        high = current_high if high is None else high
        if low >= high:
            raise ValueError(f"The {axis}-axis limits leave an empty range. Check the limits under Customize figures.")
        set_limits(low, high)


def timing(path, trials, settings):
    header, _, _, digital = fp.load_ppd(path)
    fs = float(header["sampling_rate"])
    alignment = fp.align_trials(
        digital[:, 0], fs, trials, settings["event"], settings["minimum"],
        settings["maximum"], settings["align_to"])
    return alignment, fp.common_window(alignment, fs)


def subtract_reference(signal, reference):
    """Return residuals from a session-wide linear fit of detrended channels."""
    centered = reference - reference.mean()
    if not np.isfinite(centered).all() or centered.std() <= 1e-12:
        raise ValueError("Reference is flat or invalid. Check the channel or turn subtraction off.")
    slope = float(np.mean(centered * (signal - signal.mean())) / np.mean(centered ** 2))
    intercept = float(signal.mean() - slope * reference.mean())
    residual = signal - (intercept + slope * reference)
    return residual, {"slope": slope, "intercept_V": intercept}


def recording(path, trials, s, archive, previews, timing_info):
    alignment, available = timing_info
    on = alignment.event_times
    reward_aligned = s["align_to"] == "reward"
    duration = alignment.cue_duration
    header, t, analog, _ = fp.load_ppd(path)
    fs = float(header["sampling_rate"])
    channel = s["channel"] - 1
    raw = analog[:, channel]
    filtered = medfilt(raw, 5)
    fit, info = fp.bleach(t, filtered)
    signal = filtered - fit
    correct = s["reference"] == "linear"
    correction = "Reference subtraction off"
    if correct or "fit" in s["graphs"]:
        other = medfilt(analog[:, 1-channel], 5)
        reference, info["reference"] = fp.bleach(t, other)
    if correct:
        signal, regression = subtract_reference(signal, other - reference)
        info["reference_fit"] = dict(regression, channel=2-channel)
        correction = f"Fitted Analog {2-channel} subtracted · slope {regression['slope']:.4g}"
    time, values, display, means, sd = fp.epochs(
        signal, fs, alignment, s["start"], s["stop"], s["after"],
        s["method"], s["smoothing"])
    mean, sem, count = fp.statistics(display)
    name = path.stem
    style = s["figure_style"]
    color = style["trace_colors"].get(path.name, "#b34b57" if "NAc" in name else "#3578a8")
    unit = "Δ volts" if s["method"] == "volts" else "Z-score"
    event_name = "Reward delivery" if reward_aligned else s["event_name"]
    heading = fill(f"{s['signal_name']}  ·  {event_name}", width=55)
    region = s["regions"][path.name]
    details = fill(f"{region}   /   Analog {channel+1}   /   {len(on)} trials", width=65)
    caption = heading + "\n" + details
    if style["title"]:
        caption = fill(style["title"], width=55) + "\n" + caption
    title = caption
    if correct:
        title += f"\nFitted reference subtracted (Analog {2-channel})"
    label = "Time from reward delivery (s)" if reward_aligned else f"Time from {event_name} onset (s)"
    graphs = s["graphs"]
    if "mean" in graphs:
        fig, ax = figure(title, label, unit)
        if reward_aligned:
            ax.axvline(0, color="#be841d", ls="--", lw=1, label=event_name)
        else:
            ax.axvspan(0, duration, color="#efbb54", alpha=.23, label=event_name)
        ax.axhline(0, color="#a3adb5", lw=.7)
        shade = style["show_sem"] and np.any(count > 1)
        if shade:
            ax.fill_between(time, mean-sem, mean+sem, color=color, alpha=.2)
        ax.plot(time, mean, color=color, label="Mean ± SEM" if shade else "Mean")
        apply_limits(ax, style, mean_plot=True)
        ax.legend(frameon=False)
        export(fig, archive, name + "_mean", previews)
    if "heat" in graphs:
        fig, ax = figure(title, label, "Trial")
        limit = max(1e-12, np.nanpercentile(abs(display), 99))
        image = ax.imshow(display, aspect="auto", cmap=style["heatmap_palette"],
                          extent=(time[0]-.5/fs, time[-1]+.5/fs, len(on)+.5, .5),
                          vmin=-limit, vmax=limit, interpolation="nearest")
        for x in ([0] if reward_aligned else [0, duration]):
            ax.axvline(x, color="black", ls=":", lw=.9)
        apply_limits(ax, style)
        fig.colorbar(image, ax=ax, label=unit, extend="both")
        export(fig, archive, name + "_heatmap", previews)
    if "session" in graphs:
        fig, ax = figure(title, "Session time (min)", "Detrended volts")
        ax.plot(t/60, signal, color=color, lw=.5)
        marker = "First reward in each trial" if reward_aligned else f"{event_name} onsets"
        ax.plot(on/60, np.zeros_like(on), "|", color="#be841d", label=marker)
        ax.legend(frameon=False)
        export(fig, archive, name + "_session", previews)
    if "fit" in graphs:
        fig = Figure(figsize=(9, 5), layout="constrained")
        axes = fig.subplots(2, sharex=True)
        fig.suptitle(caption + "\nRaw channels and bleaching fits before subtraction" if correct else caption)
        for i, trend in enumerate([fit, reference]):
            axes[i].plot(t/60, analog[:, channel if i == 0 else 1-channel], lw=.5, color=[color, "#648378"][i])
            axes[i].plot(t/60, trend, color="#222337", lw=1.4)
            axes[i].set_ylabel([f"Signal {channel+1} (V)", f"Analog {2-channel} (V)"][i])
        axes[1].set_xlabel("Session time (min)")
        export(fig, archive, name + "_fits", previews)

    ids = np.arange(1, len(on)+1)
    save_table(archive, name+"_average", "seconds,display_mean,display_sem,n",
               [time, mean, sem, count])
    save_table(archive, name+"_trials", "seconds," + ",".join(f"trial_{i}" for i in ids),
               [time, *values])
    columns = [ids, alignment.cue_onsets, means, sd, np.nanmax(abs(values), axis=1)]
    labels = "order,onset_s,baseline_mean_V,baseline_sd_V,max_abs_normalized"
    if trials is not None:
        included = [trials[i] for i in alignment.trial_indices]
        labels += ",mat_trial,lick_count,reward_count"
        columns.extend([[x["trial"] for x in included], [x["lick_count"] for x in included],
                        [len(x["reward"]) for x in included]])
    labels += ",alignment_time_s,alignment_sample_s"
    columns.extend([on, alignment.event_samples(fs) / fs])
    save_table(archive, name+"_qc", labels, columns)
    excluded = alignment.total_trials - len(on)
    info.update(
        brain_region=region, last_sample_s=float(time[-1]), common_window_s=available,
        fs=fs, sync=alignment.sync, event_seconds=None if reward_aligned else duration,
        cue_duration_s=duration, align_to=s["align_to"], trials=len(on),
        total_cue_trials=alignment.total_trials, trials_without_reward_excluded=excluded,
    )
    archive.writestr(name+"_details.json", json.dumps(info, indent=2))
    peak = np.nanargmax(columns[4])
    notes = ["Signal · " + w for w in info["warnings"]]
    notes += ["Other channel · " + w for w in info.get("reference", {}).get("warnings", [])]
    alignment_report = (
        f"First reward delivery · {len(on)}/{alignment.total_trials} trials included · {excluded} without reward"
        if reward_aligned else f"Cue onset · {len(on)} trials"
    )
    return (f"{region} ({name}) · {fs:g} Hz · {alignment.sync}\n"
            f"{alignment_report}\n"
            f"{correction}\n"
            f"Lowest baseline SD {sd.min():.3g} V (trial {sd.argmin()+1}) · "
            f"Largest absolute response {columns[4][peak]:.3g} {unit} (trial {peak+1})"
            f" · {count[-1]} trials at last sample (+{time[-1]:.6g} s)\n" + "\n".join(notes))


@app.post("/run")
def run(files: list[UploadFile], options: str = Form(...)):
    try:
        settings = json.loads(options)
        if settings.setdefault("align_to", "cue") not in ("cue", "reward"):
            raise ValueError("Choose Cue onset or Reward delivery under Align to.")
        settings["figure_style"] = figure_style(settings.get("figure_style", {}))
        if settings.setdefault("reference", "off") not in ("off", "linear"):
            raise ValueError("Choose a valid reference subtraction option.")
        for key, default in [("signal_name", "Fluorescence"), ("event_name", "Event")]:
            value = " ".join(settings.get(key, "").split())
            if len(value) > 40:
                raise ValueError("Keep signal and event names within 40 characters each.")
            settings[key] = value or default
        if settings.setdefault("channel", 1) not in (1, 2):
            raise ValueError("Choose analog channel 1 or 2.")
        previews, reports = [], []
        output = io.BytesIO()
        with TemporaryDirectory() as folder, plot_lock, ZipFile(output, "w", ZIP_DEFLATED) as archive:
            recordings, mats = [], []
            for upload in files:
                path = Path(folder) / Path(upload.filename).name
                if path.exists() or path.suffix.lower() not in (".ppd", ".mat"):
                    raise ValueError("Use distinct PPD and MAT filenames.")
                with path.open("wb") as target:
                    shutil.copyfileobj(upload.file, target)
                (mats if path.suffix.lower() == ".mat" else recordings).append(path)
            if not recordings or len(mats) > 1:
                raise ValueError("Choose one session with PPD files and at most one MAT.")
            if settings["align_to"] == "reward" and not mats:
                raise ValueError("Reward delivery alignment requires the matching MATLAB (.mat) file.")
            trials = fp.behavior(mats[0])[0] if mats else None
            if not -60 <= settings["start"] < settings["stop"] <= 0 or (settings.get("after") is not None and not 0 < settings["after"] <= 120):
                raise ValueError("Check baseline order and time after onset.")
            supplied = settings.get("regions", {})
            settings["regions"] = {}
            for number, path in enumerate(recordings, start=1):
                region = " ".join(supplied.get(path.name, "").split())
                if len(region) > 40:
                    raise ValueError("Keep each brain region within 40 characters.")
                settings["regions"][path.name] = region or f"Recording {number}"
            timings = [timing(path, trials, settings) for path in recordings]
            settings["automatic_window"] = settings.get("after") is None
            if settings["automatic_window"]:
                settings["after"] = min(item[-1] for item in timings)
            reports.append(f"Post-alignment window ends at +{settings['after']:.6g} s (exclusive)" +
                           (" · calculated across all trials and recordings" if settings["automatic_window"] else " · manual"))
            settings["files"] = [x.name for x in recordings + mats]
            archive.writestr("settings.json", json.dumps(settings, indent=2))
            for path, info in zip(recordings, timings):
                reports.append(recording(path, trials, settings, archive, previews, info))
        return dict(images=previews, reports=reports,
                    zip=base64.b64encode(output.getvalue()).decode())
    except Exception as error:
        raise HTTPException(400, "Check files and settings. " + str(error)) from error


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
