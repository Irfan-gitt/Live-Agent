# Data pipeline

| Entry | Input | Accepted evidence |
| --- | --- | --- |
| POST /observations | JSON with source equal to voyager | Retrieves the pinned Berkeley file within the size ceiling, validates the Git blob digest and SHA-256, and verifies any existing cached file |
| POST /observations/upload?filename=scan.h5 | Raw HDF5 file body | Reads the inline BL FILTERBANK power dataset and SIGPROC-style header |
| Same upload endpoint with .fil | Supported little-endian SIGPROC filterbank | Validates header fields, supported 8/16/32-bit sample type and exact integration alignment before mapping the file |
| Same upload endpoint with .csv | UTF-8 CSV with frequency_mhz, drift_hz_s and snr | Imports finite event measurements, capped at 10,000 entries and 4 MB. Spectra, observing metadata and detector provenance can be unavailable |

The registration response contains an observation ID derived from the SHA-256, original filename, byte count, registration timestamp, available metadata and source terms. External source URLs are fixed by the reference catalog. User uploads carry user-supplied provenance. HDF5 validation checks signed channel spacing, time sampling and dataset/header agreement. The expected array axes are time, IF and frequency. The last channel center is the first center plus the signed spacing multiplied by the number of intervals.

A search reads one IF and constructs an isolated spectral segment. It validates finite power and supplies the detector with a sanitized floating-point HDF5 product. This implementation treats the segment as one coarse channel. Use single-band observations for which that assumption is appropriate. Default maximum drift magnitude is 2 Hz/s and minimum SNR is 25. The returned frequency is topocentric MHz. The detector's drift is in Hz/s. A catalog's original selection threshold remains unknown.

A waterfall peak-pools frequency bins to retain narrow lines and samples up to 256 times. It displays instrument power, with optional candidate-centered inspection. Plot bins can cover multiple channels. Use original sampling and detector records for measurements.

To investigate a new observation, upload it, start a detection and inspect the candidate table. If a comparable independent OFF scan is available, search it with the same settings and select it when launching the investigation. Supplied metadata or a filename alone cannot establish the physical origin of a feature. [Voyager acquisition and checksum](IMPLEMENTATION_LOG.md) · [Comparison rules](INVESTIGATION_WORKFLOW.md)
