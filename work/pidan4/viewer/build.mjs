import { build } from 'esbuild';
import { randomUUID } from 'node:crypto';
import { open, readFile, rename, unlink } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const help = `node work/viewer/build.mjs input.glb output.html [options]

All coordinates are world coordinates after GLB export, with +Y up and +Z forward.
Blender (x,y,z) becomes GLB (x,z,-y). Positive azimuth turns toward +X.

  --face x,y,z         Face orbit pivot, usually the center of the head
  --face-size n        Diameter of the portrait at the focus plane, in model units
  --face-azimuth deg   Portrait azimuth (0)
  --face-elevation deg Portrait elevation (3)
  --target x,y,z       Full-body orbit pivot (default: fit visible vertices)
  --azimuth deg        Full-body azimuth (32)
  --elevation deg      Full-body elevation (12)
  --distance n         Initial full-body camera distance (default: automatic)
  --fov deg            Short-axis field of view (30)
  --fill n             Fraction of the free view to fill, in (0,1] (0.86)
  --ground n           Height of floor in GLB coordinates (0)
  --exposure n         Linear exposure multiplier (1)
  --shadow n           Ground shadow intensity multiplier (1)
  --self-shadow n      Soft shadows on the model, from 0 to 1 (0.52)

Example:
  node work/viewer/build.mjs cat.glb cat.html --face 0,0.29,0.12 --face-size 0.17`;

const options = {
  face: null,
  'face-size': null,
  'face-azimuth': 0,
  'face-elevation': 3,
  target: null,
  azimuth: 32,
  elevation: 12,
  distance: null,
  fov: 30,
  fill: 0.86,
  ground: 0,
  exposure: 1,
  shadow: 1,
  'self-shadow': 0.52,
};

function number(value, name) {
  if (!value?.trim() || !Number.isFinite(Number(value))) {
    throw new Error(`Expected a number for --${name}`);
  }
  return Number(value);
}

function parseArgs(args) {
  const files = [];
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (!arg.startsWith('--')) {
      files.push(arg);
      continue;
    }
    const [key, inline] = arg.slice(2).split('=');
    if (!Object.hasOwn(options, key)) throw new Error(`Unknown option --${key}`);
    const value = inline ?? args[++i];
    if (key === 'target' || key === 'face') {
      const xyz = value?.split(',');
      if (xyz?.length !== 3) throw new Error(`Expected --${key} x,y,z`);
      options[key] = xyz.map(v => number(v, key));
    } else {
      options[key] = number(value, key);
    }
  }
  if (files.length !== 2 || !/\.glb$/i.test(files[0]) || !/\.html?$/i.test(files[1])) {
    throw new Error('Expected input.glb and output.html. Use --help to see options.');
  }
  for (const key of ['distance', 'face-size', 'exposure', 'fill']) {
    if (options[key] !== null && options[key] <= 0) throw new Error(`--${key} must be positive`);
  }
  if (options.fill > 1 || options.shadow < 0 || options.fov < 5 || options.fov > 90) {
    throw new Error('Expected --fill <= 1, --shadow >= 0 and --fov between 5 and 90');
  }
  if (options['self-shadow'] < 0 || options['self-shadow'] > 1) {
    throw new Error('Expected --self-shadow between 0 and 1');
  }
  for (const key of ['elevation', 'face-elevation']) {
    if (options[key] < 0 || options[key] > 85) throw new Error(`Expected --${key} between 0 and 85`);
  }
  return files.map(file => resolve(file));
}

function validateModel(bytes) {
  if (bytes.length < 20 || bytes.toString('ascii', 0, 4) !== 'glTF' ||
      bytes.readUInt32LE(4) !== 2 || bytes.readUInt32LE(8) !== bytes.length ||
      bytes.toString('ascii', 16, 20) !== 'JSON') {
    throw new Error('Invalid GLB 2.0 header');
  }
  const gltf = JSON.parse(bytes.toString('utf8', 20, 20 + bytes.readUInt32LE(12)));
  const assets = [...(gltf.images ?? []), ...(gltf.buffers ?? [])];
  if (assets.some(asset => asset.uri && !asset.uri.startsWith('data:'))) {
    throw new Error('Export a self-contained GLB with embedded textures and buffers');
  }
  const compressed = ['KHR_draco_mesh_compression', 'EXT_meshopt_compression', 'KHR_texture_basisu'];
  const codec = gltf.extensionsRequired?.find(name => compressed.includes(name));
  if (codec) throw new Error(`Re-export without ${codec} to use the offline viewer`);
}

async function main() {
  const args = process.argv.slice(2);
  if (args.includes('--help') || args.includes('-h')) {
    console.log(help);
    return;
  }
  const [input, output] = parseArgs(args);
  const here = fileURLToPath(new URL('.', import.meta.url));
  const bytes = await readFile(input);
  validateModel(bytes);
  const [template, license, bundle] = await Promise.all([
    readFile(new URL('index.html', import.meta.url), 'utf8'),
    readFile(new URL('node_modules/three/LICENSE', import.meta.url), 'utf8'),
    build({
      absWorkingDir: here, entryPoints: ['viewer.js'], bundle: true, write: false,
      platform: 'browser', format: 'iife', target: ['es2020'], minify: true,
      legalComments: 'inline', define: { VIEW_SETTINGS: JSON.stringify(options) },
    }),
  ]);
  const [before, after] = template.split('<!--GLB-->');
  const script = bundle.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
  const end = after.replace('/*BUNDLE*/', () => `/*!\n${license}*/\n${script}`);
  const temporary = `${output}.${randomUUID()}.tmp`;
  const file = await open(temporary, 'wx');
  try {
    try {
      await file.writeFile(before);
      // A multiple of three keeps Base64 padding confined to the last block.
      const block = 3 * 1024 * 1024;
      for (let i = 0; i < bytes.length; i += block) {
        await file.writeFile(bytes.toString('base64', i, i + block));
      }
      await file.writeFile(end);
    } finally {
      await file.close();
    }
    await rename(temporary, output);
  } catch (err) {
    await unlink(temporary).catch(() => {});
    throw err;
  }
  console.log(output);
}

main().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
