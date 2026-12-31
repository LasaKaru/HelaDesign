# LayerForge user guide

## Start

Unpack `LayerForge-win-x64.zip` and run `LayerForge.exe`. Nothing needs to be installed.

## From picture to layers

1. **Open** a JPG, PNG, WebP or BMP, or drop it on the window.
2. Click **Analyse** and choose what to look for.
   - If the picture has a grey and white checkerboard painted into it, LayerForge offers to replace it with real transparency.
   - Looking for objects by name ("gift box, star") needs the [AI models](#ai-models). The presets for Christmas, New Year and Women's Day fill in common words.
3. Check the result with **Compare with original**. Drag the line to see both.

LayerForge copies the visible pixels of each object from your picture. Only the areas behind objects and text are new.

## Edit

| Tool | Key | Use |
|---|---|---|
| Move | V | Click a layer, drag it, use the handles to scale and rotate |
| Select | S | Click an object, or draw a box around it, then **Make layer**. Shift+click adds more, Alt+click removes. With the AI models, one click takes the whole object; draw a box to get only a part. |
| Text | T | Draw a box around text that was missed, or where new text should go |
| Erase | E | Paint parts of a picture layer away |
| Repair | R | Paint over a blemish. It is filled from its surroundings. |

Erase and Repair change the selected layer. With nothing selected, they change the layer under the brush.

The **Layers** panel shows the topmost layer first. Drag to change the order or to put a layer into a group. The **...** menu has more:

- **Split into parts** separates pieces that do not touch.
- **Turn into vector shapes** suits flat artwork with few colours. Photos should stay pictures.

### Text

Select a text layer to change its words, font, size, colour, spacing and alignment. Double-click it in the picture to type directly.

- **Compare fonts with the original** shows the closest fonts on your PC next to the original lettering. If the real font is not installed, no suggestion will fit exactly. Install the font and compare again.
- Text that was hard to read is marked, so you know what to check.
- The original lettering stays in the hidden group **Original lettering**. Show it and delete the text layer if you would rather keep the real look.

### Other shortcuts

| Key | Action |
|---|---|
| Ctrl+Z, Ctrl+Y | Undo, redo |
| Ctrl+S, Ctrl+Shift+S | Save, save as |
| Ctrl+G, Ctrl+Shift+G | Group, ungroup |
| Ctrl+E, Ctrl+D | Merge, duplicate |
| Ctrl+], Ctrl+[ | Forward, backward |
| ], [ | Larger, smaller brush |
| Arrow keys | Move by one pixel, with Shift by ten |
| Mouse wheel | Zoom |
| Space+drag | Move the view |
| Ctrl+0, Ctrl+1 | Fit to window, 100% |
| C | Compare with original |

## Save and export

**Save** makes a `.lforge` project with everything in it. Open it again to go on.

| Format | What you get |
|---|---|
| PSD | All layers, with real text layers and the original as a hidden, locked layer |
| AI | Made by your own Illustrator, so it must be installed. Without it, export SVG and open that in Illustrator. |
| SVG | Text and vector shapes stay editable, objects are pictures inside |
| PNG | The finished picture, with transparency |
| JPG | The finished picture on white |

**When you open the PSD in Photoshop, it may ask whether to update the text layers. Choose Update.** With No, the text layers do not work properly.

Photoshop needs the same fonts as LayerForge. If one is missing, Photoshop names it.

## AI models

The AI text at the bottom right shows whether models are in use. [MODELS.md](MODELS.md) explains what they add, their licences and how to install them.

If the AI worker stops or the graphics card runs out of memory, LayerForge says so and keeps your work. Smaller pictures need less memory.

## Command line

`lforge.exe` is in the same folder. It does the same work without the window:

```powershell
lforge analyse card.png card.psd card.lforge
```

```powershell
lforge export card.lforge card.svg card.png
```

Run `lforge --help` for all options.

## Watermarks

LayerForge tells you when it sees something that looks like a watermark, and does not remove it. Buy or license the picture to get a clean one.
