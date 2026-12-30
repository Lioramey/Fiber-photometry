# Fiber Photometry Analyzer

A local Python web app for aligning fluorescence recordings to behavioral events, comparing trials, and exporting figures and data.

## Why I chose this project

In my research, I use fiber photometry to measure dopamine signals in the insular cortex and nucleus accumbens of mice.

I want a tool that lets researchers explore these choices without editing a Python script. A user should be able to drop in recordings, choose a baseline, and see how the same data look under different analysis settings. The interface should work with different signal and event names so that other researchers can use it with compatible recordings.

## What the app should do

1. Accept one or more recordings from a single session by drag and drop. Allow one matching behavioral file.
2. Let the user name the signal and event, assign a brain region to each recording, and select the signal channel.
3. Identify event onsets, report timing problems, and align trials to time zero.
4. Let the user choose baseline times, normalization, reference subtraction, smoothing, and the time shown after onset.
5. Display each recording separately. Offer a mean response with standard error of the mean (SEM), a trial heatmap, a whole-session trace, and raw signals with bleaching fits.
6. Export the figures, numerical results, and settings together so the analysis can be repeated.

## Supported files

- **Required** — One or more two-channel pyPhotometry `.ppd` files recorded in `1 colour time div.` mode, with event markers on digital input 1.
- **Optional** — One SciPy-readable `.mat` file with the behavioral structure described below. Without it, enter the event duration and the minimum and maximum gaps from event offset to the next onset. Check the detected trial count against the experiment.

The MATLAB reader expects numbered `TrialN` structures with `AbsoluteTrialStartTime`, `BehavioralCodes`, `AnalogData.Button.Btn1`, `AnalogData.SampleInterval`, `Trial`, and `TrialError`. It uses codes 23 and 24 for event onset and offset, 18 for trial end, and 27 for reward. Changing the event label changes the figures only. The codes stay the same.

## Run locally

Use Python 3.12. Open the project folder in VS Code and select **Terminal → New Terminal**.

### macOS or Linux

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open [the app](http://127.0.0.1:8000) in a browser. Keep the terminal open while you work. Press Ctrl+C to stop the server. For later sessions, run only the last command for your operating system. Use trusted recordings and keep the server local.


## How the analysis works

- **Preprocessing.** Apply a five-sample median filter, fit a double-exponential bleaching curve, and subtract it from the filtered signal.
- **Optional reference subtraction.** When enabled, independently filter and detrend the other channel. Fit the signal to that reference by linear regression across the recording and subtract the fitted prediction before normalization. Enable this only with a suitable reference. The fit can remove shared biological activity.
- **Baseline.** The default covers the two seconds immediately before each event and excludes onset. Choose a Z-score using each trial’s own mean and standard deviation, a Z-score using the first event’s baseline for all trials, or subtraction of each trial’s baseline mean in volts.
- **Automatic window.** Use the longest post-event interval available in every trial across all uploaded recordings, including the final trial. A short final trial can shorten the window. A manual override allows longer plots, with each trial cut off before the next event or recording boundary.
- **Averaging.** Apply optional moving-average smoothing to aligned traces for display. Calculate the mean, SEM, and number of available trials at each time point. SEM describes variation across trials within a recording. Animal-level comparisons require a separate analysis.

## Results

The ZIP contains PNG and SVG figures, unsmoothed normalized trial traces, the displayed mean and SEM with sample counts, and a quality-control table with baseline statistics and peak responses. JSON files record settings, region labels, timing checks, and fit details. Raw recordings are excluded.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI server, uploads, reference regression, figures, and downloads |
| `analysis.py` | File readers, timing alignment, bleaching correction, normalization, and trial statistics |
| `index.html` | Browser interface, styling, and JavaScript |
| `requirements.txt` | Python dependencies |
| `README.md` | Project description, requirements, and usage |


## Checks for future changes

- With automatic timing, confirm that every trial contributes to the final displayed sample.
- Reverse the upload order and verify that each graph retains the correct brain region.
- Run both reference settings and check that the exported settings match the selection.
- Confirm that figure previews and downloaded figures use the same labels.


## How I did it
I wrote an initial readme file, but then as I reiterated, I asked AI to also help me refine the readme file so that it would be more and more precise and increase the likelihood that it would give my exact website if I sent this new readme file to an AI. 

## Edits for day 09
I added an Align to dropdown so users can set time zero to cue onset or reward delivery. Reward alignment uses the first recorded reward in each trial from the matching MATLAB file and reports how many trials were skipped. I also added a Customize figures panel where users can add a title, pick a trace color for each recording, choose a heatmap palette, set axis limits, and toggle SEM shading. These settings apply to both the figure previews and the exported PNG and SVG files.
