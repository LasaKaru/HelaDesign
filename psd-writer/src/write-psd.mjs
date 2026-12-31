// usage: node write-psd.cjs scene.json output.psd
//
// Input is the folder PsdExporter.cs prepares: every layer is a finished PNG at a whole-pixel position.
// Pixels go straight from the PNG into the PSD. No canvas is involved, because a canvas premultiplies
// alpha and would slightly change the colour of soft edges.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { PNG } from 'pngjs';
import { writePsdBuffer } from 'ag-psd';

export function buildPsd(scene, readPng) {
  function toLayer(n) {
    const base = {
      name: n.name,
      opacity: n.opacity ?? 1,
      hidden: n.visible === false,
      protected: n.locked ? { composite: true, position: true } : undefined,
    };
    if (n.type === 'group') return { ...base, opened: true, children: (n.children ?? []).map(toLayer) };

    const layer = { ...base, left: n.x, top: n.y };
    if (n.image) layer.imageData = readPng(n.image);
    if (n.type === 'text') layer.text = toText(n.text);
    return layer;
  }

  return {
    width: scene.width,
    height: scene.height,
    children: scene.layers.map(toLayer), // bottom -> top, the order ag-psd expects
    imageData: readPng(scene.composite),
    imageResources: {
      // At 72 ppi one Photoshop point is one pixel, so font sizes match the scene.
      resolutionInfo: {
        horizontalResolution: 72, horizontalResolutionUnit: 'PPI', widthUnit: 'Inches',
        verticalResolution: 72, verticalResolutionUnit: 'PPI', heightUnit: 'Inches',
      },
    },
  };
}

function toText(t) {
  const a = ((t.rotation ?? 0) * Math.PI) / 180;
  return {
    text: t.content.replace(/\r\n?/g, '\n'),
    transform: [Math.cos(a), Math.sin(a), -Math.sin(a), Math.cos(a), t.baselineX, t.baselineY],
    antiAlias: 'smooth',
    shapeType: 'point',
    style: {
      font: { name: t.fontPostScriptName }, // e.g. Arial-BoldMT, not "Arial Bold"
      fontSize: t.sizePx,
      fillColor: { r: t.color[0], g: t.color[1], b: t.color[2] },
      tracking: Math.round(t.tracking ?? 0),
      autoLeading: false,
      leading: t.sizePx * (t.lineHeight ?? 1.2),
    },
    paragraphStyle: { justification: t.align ?? 'left' },
  };
}

function main([scenePath, outPath]) {
  if (!scenePath || !outPath) throw new Error('usage: write-psd scene.json output.psd');
  const root = path.dirname(path.resolve(scenePath));
  const scene = JSON.parse(fs.readFileSync(scenePath, 'utf8'));
  const readPng = (file) => {
    const { width, height, data } = PNG.sync.read(fs.readFileSync(path.join(root, file)));
    return { width, height, data: new Uint8ClampedArray(data.buffer, data.byteOffset, data.length) };
  };
  fs.writeFileSync(outPath, writePsdBuffer(buildPsd(scene, readPng), { invalidateTextLayers: true, noBackground: true }));
}

// import.meta.url is empty in the bundled CommonJS file, which is always the program itself.
if (!import.meta.url || import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  try {
    main(process.argv.slice(2));
  } catch (e) {
    console.error(e?.message ?? String(e));
    process.exitCode = 1;
  }
}
