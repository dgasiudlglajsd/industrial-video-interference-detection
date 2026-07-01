# Industrial Video Interference Detection

Python-based tool for detecting stripe interference and snowflake noise in industrial monitoring footage. The project was built around practical deployment constraints, with support for image folders, local video files, and live stream inputs.

## Overview

This project focuses on lightweight image quality detection for industrial monitoring scenarios. Instead of relying on heavy deep learning models, it uses interpretable signal-processing and image-processing methods to identify common interference patterns in video streams.

The system supports:

- image batch detection
- local video detection
- live stream detection
- abnormal frame export
- CSV result logging
- trend chart generation

## Core Methods

### Stripe interference detection

- FFT spectrum analysis
- block-wise adaptive thresholding
- connected-component statistics

### Snowflake noise detection

- residual analysis
- Laplacian response

### Robust anomaly screening

- IQR-based threshold logic for abnormality detection

## Tech Stack

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- PyYAML
- PySide6

## Project Structure

```text
.
|-- start_app.py
|-- start_app.bat
|-- requirements.txt
|-- program/
|   |-- main.py
|   |-- frame_detector.py
|   |-- process_images.py
|   |-- process_video.py
|   |-- process_stream.py
|   |-- detectors/
|   |-- plotters/
|   `-- utils/
`-- assets/
    |-- samples/
    `-- helper_scripts/
```

## Quick Start

1. Install dependencies:

```powershell
pip install -r requirements.txt
```

2. Start the desktop app:

```powershell
python start_app.py
```

Or double-click `start_app.bat` on Windows.

## Supported Modes

- `image`: detect noise in a folder of images
- `video`: detect noise in a local video file
- `stream`: detect noise from a camera index such as `0` or a stream URL

## Output

The app writes results into the selected output folder, including:

- abnormal frames or images
- CSV summary data
- trend charts for snow ratio and stripe count

## Notes

- This repository contains a cleaned project version prepared for portfolio and demonstration purposes.
- Some local result files, internal documents, and temporary artifacts were intentionally excluded from version control.
