import assert from 'node:assert/strict';
import { test } from 'node:test';
import { initializeCanvas, readPsd, writePsdBuffer } from 'ag-psd';
import { buildPsd } from '../src/write-psd.mjs';

// Only reading needs this; the writer never touches a canvas.
initializeCanvas(
  () => { throw new Error('a canvas was used'); },
  (width, height) => ({ width, height, data: new Uint8ClampedArray(width * height * 4) }),
);

const solid = (width, height, rgba) => ({
  width, height, data: new Uint8ClampedArray(Array.from({ length: width * height }, () => rgba).flat()),
});
const pictures = {
  'composite.png': solid(40, 20, [255, 0, 0, 255]),
  'bg.png': solid(40, 20, [255, 0, 0, 255]),
  'half.png': solid(4, 4, [10, 200, 30, 128]),
};
const scene = {
  width: 40, height: 20, composite: 'composite.png',
  layers: [
    { name: 'Background', type: 'raster', x: 0, y: 0, image: 'bg.png' },
    { name: 'Group', type: 'group', children: [{ name: 'සිංහල', type: 'raster', x: 5, y: 6, image: 'half.png', opacity: 0.5, locked: true }] },
    {
      name: 'HAPPY', type: 'text', x: 1, y: 1, visible: false,
      text: { content: 'HAPPY\nDAY', fontPostScriptName: 'Arial-BoldMT', sizePx: 12, color: [1, 2, 3], tracking: 400, rotation: 90, baselineX: 7, baselineY: 15, align: 'center' },
    },
  ],
};

test('layers, groups, pixels and text survive a round trip', () => {
  const psd = readPsd(writePsdBuffer(buildPsd(scene, (f) => pictures[f]), { invalidateTextLayers: true, noBackground: true }),
    { useImageData: true });
  assert.deepEqual(psd.children.map((l) => l.name), ['Background', 'Group', 'HAPPY']);

  const inner = psd.children[1].children[0];
  assert.equal(inner.name, 'සිංහල');
  assert.deepEqual([inner.left, inner.top], [5, 6]);
  assert.ok(Math.abs(inner.opacity - 0.5) < 0.01);
  assert.equal(inner.protected.position, true);
  assert.deepEqual([...inner.imageData.data.slice(0, 4)], [10, 200, 30, 128], 'soft edge colour must not change');

  const { text, hidden } = psd.children[2];
  assert.equal(hidden, true);
  assert.equal(text.text, 'HAPPY\nDAY');
  assert.equal(text.style.font.name, 'Arial-BoldMT');
  assert.equal(text.style.fontSize, 12);
  assert.equal(text.style.tracking, 400);
  assert.equal(text.paragraphStyle.justification, 'center');
  assert.deepEqual(text.transform.map((v) => Math.round(v)), [0, 1, -1, 0, 7, 15]);
});
