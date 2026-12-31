# LayerForge

LayerForge turns a flat JPG or PNG design into editable layers on Windows. It reads the text, cuts out the objects, repairs the background behind them, and exports to Photoshop (PSD), Illustrator (AI), SVG, PNG and JPG.

![The LayerForge editor with a Christmas card split into layers](docs/editor.png)

LayerForge is a working name.

## What it does

- Finds text and makes real, editable text layers, with font suggestions compared side by side
- Puts objects on their own layers, and lets you click anything it missed
- Repairs the background, so moving an object leaves no hole
- Move, scale, rotate, group, merge, split, erase, repair, turn into vector shapes, undo and redo
- Keeps the untouched original in every project and PSD, as a hidden, locked layer
- Points out watermarks and leaves them in place
- Runs on your PC. No picture is uploaded.

Everything works without AI models. [Optional models](docs/MODELS.md) add object search by words, finer edges and better repairs on photos.

See the [user guide](docs/USER_GUIDE.md) for how to use it.

## Build it

You need Windows 10 or 11, the [.NET 10 SDK](https://dotnet.microsoft.com/download) and [Node.js 22](https://nodejs.org). Visual Studio 2026 is optional.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

```powershell
dotnet run --project src/LayerForge.App
```

To make a folder and a zip that run on any 64-bit Windows PC without installing anything:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/publish.ps1
```

The result is `artifacts/LayerForge-win-x64.zip`.

## Test it

```powershell
dotnet test LayerForge.sln
```

```powershell
npm test --prefix psd-writer
```

The worker client tests need Python 3; they use a small stand-in worker. The worker's own tests are in `worker/tests` (`python -m pytest worker/tests`).

All projects except the window build and pass their tests on Linux too.

## How it is built

| Folder | Content |
|---|---|
| `src/LayerForge.Core` | Layers, project files, undo, drawing, text layout, export |
| `src/LayerForge.Vision` | Text reading, font matching, cutting out, background repair, tracing |
| `src/LayerForge.WorkerClient` | Starts the optional AI worker and talks to it |
| `src/LayerForge.App` | The Windows app (WPF) |
| `src/LayerForge.Cli` | `lforge`, the same engine on the command line |
| `psd-writer` | Small Node.js program that writes the PSD with ag-psd |
| `worker` | Optional Python AI worker |
| `LICENSES` | Licences of the software LayerForge includes |

## Not checked yet

These parts were built from documentation and automated tests, and still need a check on a real PC:

- The PSD in Photoshop itself. An independent reader (psd-tools) opens it, finds the text layers and gets the same picture.
- AI export, which needs an installed Illustrator.
- SAM 3 and Qwen-Image-Layered. The standard models were tried with their real weights on photos and real greeting cards, on a processor only, not on a graphics card.
- The app in daily use on Windows. On every push, GitHub runs all .NET tests on Windows, packages the app and opens a project with it. Clicking through the editor was only done in Wine, a Windows compatibility layer.
- More designs. Seven real greeting cards and pictures were taken apart and checked by eye; the automated tests redraw their difficulties. Very ornate lettering, glass and smoke stay hard.
