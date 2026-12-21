"""Event-aligned fiber photometry analysis. All times are in seconds.
PPD format based on Thomas Akam's data_import.py (2018, GPL v3).
"""
import json
import warnings
import numpy as np
from scipy.io import loadmat
from scipy.ndimage import uniform_filter1d
from scipy.optimize import curve_fit, OptimizeWarning
from scipy.signal import medfilt
from threadpoolctl import threadpool_limits


def load_ppd(path):
    with path.open('rb') as f:
        n = f.read(2)
        if len(n) != 2:
            raise ValueError('Missing PPD header')
        h = json.loads(f.read(int.from_bytes(n, 'little')))
        raw = f.read()
    if h['mode'] != '1 colour time div.' or len(raw) % 4 or (not raw):
        raise ValueError('Expected complete two-channel time-division PPD data')
    fs = float(h['sampling_rate'])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('Invalid sampling rate')
    words = np.frombuffer(raw, dtype='<u2').reshape(-1, 2)
    analog = (words >> 1) * np.asarray(h['volts_per_division'])
    digital = (words & 1).astype(np.int8)
    if not np.isfinite(analog).all():
        raise ValueError('Nonfinite analog data')
    return (h, np.arange(len(words)) / fs, analog, digital)


def behavior(path):
    m = loadmat(path, simplify_cells=True)
    keys = sorted((k for k in m if k.startswith('Trial') and k[5:].isdigit()), key=lambda k: int(k[5:]))
    trials = []
    licks = []
    rewards = []
    for key in keys:
        tr = m[key]
        start = float(tr['AbsoluteTrialStartTime']) / 1000
        c = tr['BehavioralCodes']
        nums = np.atleast_1d(c['CodeNumbers'])
        times = np.atleast_1d(c['CodeTimes']) / 1000

        def event(code):
            return start + times[nums == code]
        onset = event(23)
        offset = event(24)
        end = event(18)
        if len(onset) != 1 or len(offset) != 1 or len(end) != 1:
            raise ValueError(f'{key}: expected exactly one event onset, offset, and trial end')
        r = event(27)
        rewards.extend(r.tolist())
        ad = tr['AnalogData']
        button = np.atleast_1d(ad['Button']['Btn1']).astype(int)
        indices = np.flatnonzero(np.diff(button, prepend=0) > 0)
        lick = start + indices * float(ad['SampleInterval']) / 1000
        licks.extend(lick.tolist())
        trials.append({'trial': int(tr['Trial']), 'onset': float(onset[0]), 'offset': float(offset[0]), 'end': float(end[0]), 'reward': r.tolist(), 'lick_count': len(lick), 'trial_error': int(tr['TrialError'])})
    on = np.array([x['onset'] for x in trials])
    if len(on) < 3 or np.any(np.diff(on) <= 0):
        raise ValueError('Invalid event sequence')
    return (trials, np.array(licks), np.array(rewards))


def match_events(mat_onsets, rises, fs):
    candidates = []
    for first in rises[:min(12, len(rises))]:
        slope = 1.0
        intercept = first - mat_onsets[0]
        for _ in range(8):
            prediction = slope * mat_onsets + intercept
            idx = np.argmin(abs(rises[:, None] - prediction[None, :]), axis=0)
            slope, intercept = np.polyfit(mat_onsets, rises[idx], 1)
        residual = rises[idx] - (slope * mat_onsets + intercept)
        if len(np.unique(idx)) == len(mat_onsets) and np.all(np.diff(idx) > 0) and (abs(slope - 1) < 0.002) and (max(abs(residual)) <= 2 / fs):
            candidates.append((float(np.sqrt(np.mean(residual ** 2))), slope, intercept, idx, residual))
    if not candidates:
        raise ValueError('Could not match every MATLAB event to PPD pulses; review TTLs')
    candidates.sort(key=lambda x: x[0])
    best = candidates[0]
    distinct = [c for c in candidates if not np.array_equal(c[3], best[3])]
    if distinct and distinct[0][0] - best[0] < 0.5 / fs:
        raise ValueError('Ambiguous event alignment; review TTL sequence')
    _, slope, intercept, idx, residual = best
    return (rises[idx], float(slope), float(intercept), idx, residual)


def double_exponential(t, const, amp_fast, amp_slow, tau_slow, tau_multiplier):
    return const + amp_slow * np.exp(-t / tau_slow) + amp_fast * np.exp(-t / (tau_slow * tau_multiplier))


def bleach(t, y):
    maximum = float(np.max(y))
    if maximum <= 0 or np.ptp(y) == 0:
        raise ValueError('Nonpositive or constant bleaching input')
    initial = [maximum / 2, maximum / 4, maximum / 4, 3600, 0.1]
    lower = np.array([0, 0, 0, 600, 1e-06])
    upper = np.array([maximum, maximum, maximum, 36000, 1])
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(limits=1):
        warnings.simplefilter('always', OptimizeWarning)
        params, cov = curve_fit(double_exponential, t, y, p0=initial, bounds=(lower, upper), maxfev=10000)
    fitted = double_exponential(t, *params)
    if not np.isfinite(fitted).all():
        raise ValueError('Nonfinite bleaching fit')
    notes = [str(w.message) for w in caught]
    if np.any(np.minimum((params - lower) / (upper - lower), (upper - params) / (upper - lower)) < 0.0001):
        notes.append('Fit parameter near a bound; inspect raw signals and bleaching fits')
    if not np.isfinite(cov).all():
        notes.append('Nonfinite parameter covariance')
    return (fitted, {'parameters': params.tolist(), 'rmse_v': float(np.sqrt(np.mean((y - fitted) ** 2))), 'warnings': notes})


def statistics(x):
    n = np.sum(np.isfinite(x), axis=0)
    mean = np.divide(np.nansum(x, axis=0), n, out=np.full(x.shape[1], np.nan), where=n > 0)
    centered = x - mean
    var = np.divide(np.nansum(centered ** 2, axis=0), n - 1, out=np.full(x.shape[1], np.nan), where=n > 1)
    sem = np.sqrt(np.divide(var, n, out=np.full_like(var, np.nan), where=n > 0))
    return (mean, sem, n)


def smooth_segments(values, size):
    out = values.copy()
    finite = np.isfinite(values)
    starts = np.flatnonzero(np.diff(finite.astype(int), prepend=0) == 1)
    ends = np.flatnonzero(np.diff(finite.astype(int), append=0) == -1) + 1
    for a, b in zip(starts, ends):
        out[a:b] = uniform_filter1d(values[a:b], size=size, mode='reflect')
    return out


def digital_events(digital, fs, event, iti, expected):
    rises = np.flatnonzero(np.diff(digital.astype(int), prepend=0) == 1) / fs
    on = []
    extra = []
    for t in rises:
        if not on or t - on[-1] > event + 0.1:
            on.append(float(t))
        else:
            extra.append(t - on[-1])
    on = np.array(on)
    if len(on) < 3:
        raise ValueError('Fewer than three events detected on digital 1')
    if expected is not None and len(on) != expected:
        raise ValueError(f'Expected {expected} events; detected {len(on)}')
    if any((abs(x - event) > 0.1 for x in extra)):
        raise ValueError('Unexpected digital edges; inspect recording before assigning events')
    intervals = np.diff(on)
    if np.any((intervals < event + iti[0] - 0.5) | (intervals > event + iti[1] + 0.5)):
        raise ValueError(f'Cue intervals {min(intervals):.3f}-{max(intervals):.3f} s do not fit event + ITI settings')
    return on


def cue_times(digital, fs, trials, event, minimum, maximum):
    """Use matching behavior when available, otherwise validate digital 1."""
    if trials is None:
        on = digital_events(digital, fs, event, (minimum, maximum), None)
        return on, event, on[-1] + max(np.diff(on)), "Digital 1 only"

    rises = np.flatnonzero(np.diff(digital, prepend=0) == 1) / fs
    if not len(rises):
        raise ValueError("No rising edges on digital 1")
    times = np.array([trial["onset"] for trial in trials])
    on, slope, _, _, residual = match_events(times, rises, fs)
    duration = slope * np.median([x["offset"] - x["onset"] for x in trials])
    last = on[-1] + slope * (trials[-1]["end"] - times[-1])
    return on, duration, last, f"MAT matched · max timing error {1000*max(abs(residual)):.1f} ms"


def common_window(on, last, fs, size):
    """Exclusive end time with data from every trial, including the last."""
    cues = np.rint(on * fs).astype(int)
    end = min(size, int(np.ceil(last * fs)))
    lengths = np.diff(np.r_[cues, end])
    if lengths.min() <= 0:
        raise ValueError("Check the final trial and event timing.")
    return float(lengths.min() / fs)


def epochs(signal, fs, on, last, start, stop, after, method, smoothing):
    """Extract full baselines and mask every sample at or beyond the next event."""
    samples = np.arange(-round(-start * fs), round(after * fs))
    time = samples / fs
    baseline = (time >= start) & (time < stop)
    if baseline.sum() < 2:
        raise ValueError("Choose a baseline containing at least two samples.")
    cues = np.rint(on * fs).astype(int)
    ends = np.r_[cues[1:], min(len(signal), int(np.ceil(last * fs)))]
    if cues[0] + samples[0] < 0 or np.any(ends <= cues):
        raise ValueError("Check recording boundaries or shorten the baseline.")
    if np.any(np.diff(cues) < -samples[0]):
        raise ValueError("The baseline reaches past the preceding onset. Shorten it.")
    rows = np.full((len(on), len(time)), np.nan)
    for i, cue in enumerate(cues):
        indices = cue + samples
        valid = indices < ends[i]
        rows[i, valid] = signal[indices[valid]]

    means = rows[:, baseline].mean(axis=1)
    sd = rows[:, baseline].std(axis=1)
    if method == "shared":
        normalized = rows - means[0]
        scale = sd[0]
    else:
        normalized = rows - means[:, None]
        scale = sd[:, None]
    if method != "volts":
        if np.min(scale) <= 1e-12:
            raise ValueError("Flat baseline. Choose another window or use volts.")
        normalized /= scale

    width = max(1, round(smoothing * fs))
    display = np.array([smooth_segments(row, width) for row in normalized])
    return time, normalized, display, means, sd
