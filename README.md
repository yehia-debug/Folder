# Document Scanner

Turn angled phone photos of documents, notes, ID cards and book pages into flat, clean scans.
Everything runs on your own computer: your photos are never uploaded anywhere.

- Finds the page automatically, or lets you set the corners by clicking
- Straightens the perspective
- Filters: color, grayscale, black & white, high contrast
- Web interface and command line (including whole folders)

## Demo

![Uploading a photo, scanning it in Automatic mode, then fixing the corners in Manual mode](docs/demo.gif)

## Quick start

1. Install [Python 3.10 or newer](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Start it:
   - **Windows:** double-click `run.bat`.
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** open a terminal in the folder and run `sh run.sh`

The first start downloads the requirements and takes a few minutes (internet needed).
Your browser then opens the scanner. To stop it, close the terminal window.

## How to use

1. Upload a photo.
2. Choose **Automatic**, or **Manual** and click where each corner should be.
3. Pick a filter.
4. Click **Download scan**.

## Command line

Run `run.bat` or `run.sh` once first. On Mac / Linux, replace `.venv\Scripts\python`
with `.venv/bin/python`.

```
.venv\Scripts\python -m src.cli photo.jpg
.venv\Scripts\python -m src.cli                      # every image in data/raw
.venv\Scripts\python -m src.cli photo.jpg --manual   # pick the corners yourself
```

Results are saved to `data/output`. Options:

| Option | What it does |
|---|---|
| `--mode adaptive\|clahe\|gray\|color` | Filter (default: `adaptive`, black & white) |
| `--manual` | Click the four corners in a window |
| `--debug` | Save edge and corner images to `data/debug` |
| `-o FOLDER` | Change the output folder |

## Tips for good scans

- Put the page on a darker surface and leave a little of it visible on all sides.
- Press book pages flat.
- Use the color or grayscale filter for ID cards and highlighted notes.

## Limitations

- Curved pages stay curved.
- Open books may include a strip of the facing page. Use Manual mode to fix it.
- Very steep camera angles can distort the page's proportions.

## How it works

Grayscale and blur → Canny edge detection → largest four-corner outline (with a
paper-brightness fallback) → perspective warp → filter. Built with OpenCV and Streamlit.

## Development

```
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check .
```

## License

[MIT](LICENSE)
