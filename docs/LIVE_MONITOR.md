# Watching radio activity

Run `.\.venv\Scripts\python.exe -m src.main` from the repository root and open [Live monitor](http://127.0.0.1:8000/live). Start public polling once. This choice persists across restarts. The server continues polling when the browser closes. **Pause public feed** stops subsequent public checks. Receiver uploads remain available.

## Public observations

- **Solar spectra.** The monitor checks e-CALLISTO every five minutes for recent quarter-hour blocks and processes at most one usable spectrum per poll. Consecutive blocks can come from different stations. Stations usually publish every 15 minutes. The waterfall shows power relative to each channel's median. Vertical rows represent measured channels, which can be unevenly spaced. Observation time and receipt time are separate. Credit the observing station, FHNW and IRSOL, and consult the network's terms before publication. [Network and data access](https://www.e-callisto.org/Data/data.html)
- **Human spacecraft.** The SatNOGS table links to observations marked good, with a catalog identity, a tuning frequency, demodulated data and no unconfirmed-transmitter flag. The displayed frequency is the receiver setting. These are independent receivers. Matching an unrelated telescope feature to a spacecraft requires additional evidence. [SatNOGS observations](https://network.satnogs.org/api/observations/)

## What gets saved

A brightening requires three consecutive samples in one channel above eight robust scales from its median. A scale is 1.4826 times the median absolute deviation, floored at one instrument unit. Persistent-line screening compares each channel's median power to its seven-channel neighborhood using a ten-scale threshold. The monitor reports the strongest qualifying example of each pattern per block. Real-world false-alarm rates remain unmeasured. Solar bursts, local transmitters and receiver artifacts can all trigger these rules.

Flagged blocks retain their original bytes, digest, station, observing time, frequency and reason in `data/monitor.sqlite3`. Click **Download measured spectrum** for the evidence. The store keeps up to 128 MB of original flagged payloads and 64 quicklook images. Older event metadata survives byte eviction and restart. For high-resolution telescope products and ON/OFF comparisons, use the separate [investigation dashboard](http://127.0.0.1:8000/).

## Direct receiver input

POST a binary FITS or gzip-compressed FITS block to `/monitor/input`. Supply a primary frequency-by-time power matrix, instrument, UTC observing start, and a table containing FREQUENCY in MHz and TIME in elapsed seconds. The upload limit is 4 MB, expanded limit 16 MB. The display refreshes every three seconds.

```powershell
curl.exe --fail --data-binary "@scan.fit.gz" http://127.0.0.1:8000/monitor/input
```

With a compatible RTL-SDR attached and the official `rtl_sdr` command installed, run the following in a second terminal. The example tunes 100 MHz. Choose a frequency suited to the receiver and antenna. The adapter converts unsigned IQ samples to averaged FFT power and submits approximately 2.048 seconds of measurements per block at the default sample rate. Times come from the host capture-start clock and sample count. Press Ctrl+C to stop. A deterministic IQ tone verified the processing path. Physical tuner validation remains outstanding. [RTL-SDR project](https://osmocom.org/projects/rtl-sdr/wiki)

```powershell
.\.venv\Scripts\python.exe -m src.sentinel.receiver --center-hz 100000000
```

## Unidentified signal folder

Open `data/unidentified_signals/` in File Explorer. Each flagged monitor scan has one folder with its scan ID and a short content hash. Open `summary.json` for the station, time, frequency, screening reason, source and digest. Open `preview.png` for the overview. The `spectrum.fit` or `spectrum.fit.gz` file contains original measurements. Quiet scans and spacecraft catalog entries do not create folders. Older flagged scans are exported on startup using whatever evidence remains in SQLite, without downloading replacements. The disk archive grows independently of SQLite’s retention limit. A custom `SENTINEL_DATA_DIR` also changes this folder’s parent.
