import { writeFile } from 'node:fs/promises';
import { crc32, deflateSync } from 'node:zlib';
import * as THREE from 'three';
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
globalThis.FileReader = class {
  async readAsArrayBuffer(blob) {
    this.result = await blob.arrayBuffer();
    this.onloadend();
  }
};
const scene = new THREE.Scene();
for (const [radius, center, color, roughness] of [
  [0.113, [0, 0.113, 0.012], 0xac7856, 0.62],
  [0.062, [0.0056, 0.2515, 0.1095], 0x182632, 0.2],
  [0.047, [-0.107, 0.047, -0.185], 0x777879, 0.5],
  [0.042, [0.135, 0.042, 0.149], 0xddc6ad, 0.75],
]) {
  const geometry = new THREE.SphereGeometry(radius, 210, 142);
  const base = new THREE.Color(color);
  const colors = [];
  for (let i = 0; i < geometry.attributes.position.count; i++) {
    const channel = geometry.attributes.position.getY(i) / radius;
    colors.push(...base.clone().multiplyScalar(1.0 + 0.15 * Math.sin(channel * 10)).toArray());
  }
  geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ vertexColors: true, roughness }));
  mesh.position.set(...center);
  scene.add(mesh);
}
const data = Buffer.from(await new GLTFExporter().parseAsync(scene, { binary: true }));
const uint32 = n => {
  const buffer = Buffer.alloc(4);
  buffer.writeUInt32BE(n);
  return buffer;
};
const chunk = (key, payload) => {
  const content = Buffer.concat([Buffer.from(key), payload]);
  return Buffer.concat([uint32(payload.length), content, uint32(crc32(content))]);
};
const texture = Buffer.concat([
  Buffer.from('89504e470d0a1a0a', 'hex'),
  chunk('IHDR', Buffer.from('00000002000000020802000000','hex')),
  chunk('IDAT', deflateSync(Buffer.from('00ffffeeffeeaa00ffeeaaffffee','hex'))),
  chunk('IEND', Buffer.alloc(0)),
]);
const jsonEnd = 20 + data.readUInt32LE(12);
const gltf = JSON.parse(data.toString('utf8', 20, jsonEnd));
const bin = data.subarray(jsonEnd + 8);
gltf.images = [{ bufferView: gltf.bufferViews.length, mimeType: 'image/png' }];
gltf.bufferViews.push({ buffer: 0, byteOffset: bin.length, byteLength: texture.length });
gltf.textures = [{source:0}];
gltf.materials[0].pbrMetallicRoughness.baseColorTexture = {index:0};
gltf.buffers[0].byteLength = bin.length + texture.length;
const json = Buffer.from(JSON.stringify(gltf));
const padded = (buffer, value) => Buffer.concat([buffer, Buffer.alloc((4 - buffer.length % 4) % 4, value)]);
const jsonBuffer = padded(json, 32);
const binBuffer = Buffer.concat([bin,padded(texture,0)]);
const out = Buffer.concat([data.subarray(0,20),jsonBuffer,data.subarray(jsonEnd,jsonEnd+8),binBuffer]);
out.writeUInt32LE(out.length,8);
out.writeUInt32LE(jsonBuffer.length,12);
out.writeUInt32LE(binBuffer.length,20 + jsonBuffer.length);
await writeFile(new URL('sample.glb', import.meta.url),out);
