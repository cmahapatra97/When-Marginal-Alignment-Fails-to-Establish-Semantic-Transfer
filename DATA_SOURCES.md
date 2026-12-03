# Data sources

Raw EEG is not redistributed in this archive.

## Source dataset

- Barras, M., and Booth, L. (2026). *Cognitive Workload 8-level arithmetic*, OpenNeuro accession `ds007262`, version 1.0.6.
- DOI: https://doi.org/10.18112/openneuro.ds007262.v1.0.6
- License reported by OpenNeuro: CC0.
- Expected local structure: a BIDS root containing 18 participant folders and BrainVision EEG triplets plus event files.

## Target dataset

- Zyma, I., Tukaev, S., Seleznov, I., Kiyono, K., Popov, A., Chernykh, M., and Shpenkov, O. (2019). EEG during mental arithmetic tasks. PhysioNet.
- DOI: https://doi.org/10.13026/C2JQ1P
- Expected local structure: 72 EDF files, 36 `_1` rest recordings and 36 `_2` arithmetic recordings.

The preprocessing script accepts only local paths supplied by the user. No credential or personal data is stored in the code.
