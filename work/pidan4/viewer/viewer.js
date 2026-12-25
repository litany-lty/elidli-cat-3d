import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { groundShadow, lightStudio } from './studio.js';

const settings = VIEW_SETTINGS;
const canvas = document.querySelector('canvas');
const toolbar = document.querySelector('nav');
const status = document.querySelector('output');
const bodyButton = document.querySelector('#body');
const faceButton = document.querySelector('#face');
const sideButton = document.querySelector('#side');
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
const radians = THREE.MathUtils.degToRad;
const v3 = () => new THREE.Vector3();

function readEmbeddedGLB() {
  const element = document.querySelector('#model');
  const data = element.textContent;
  element.remove();
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(data).buffer;
  const padding = data.endsWith('==') ? 2 : data.endsWith('=') ? 1 : 0;
  const bytes = new Uint8Array(data.length * 0.75 - padding);
  let offset = 0;
  const block = 256 * 1024;
  for (let start = 0; start < data.length; start += block) {
    const part = atob(data.slice(start, start + block));
    for (let i = 0; i < part.length; i++) bytes[offset++] = part.charCodeAt(i);
  }
  return bytes.buffer;
}

// Solve the four perspective frustum constraints in camera coordinates. Using
// actual vertices keeps the tail in frame without reserving the empty box corners.
function fitBody(model, pivot, theta, phi, tanX, tanY) {
  const back = v3().setFromSphericalCoords(1, phi, theta);
  const right = v3().set(Math.cos(theta), 0, -Math.sin(theta));
  const up = v3().crossVectors(back, right);
  const view = new THREE.Matrix4().makeBasis(right, up, back).transpose();
  view.multiply(new THREE.Matrix4().makeTranslation(-pivot.x, -pivot.y, -pivot.z));
  const point = v3();
  let left = Infinity, bottom = Infinity, top = -Infinity, rightEdge = -Infinity;
  model.traverseVisible(mesh => {
    const position = mesh.geometry?.attributes.position;
    if (!position) return;
    const transform = new THREE.Matrix4().multiplyMatrices(view, mesh.matrixWorld);
    for (let i = 0; i < position.count; ++i) {
      point.fromBufferAttribute(position, i).applyMatrix4(transform);
      left = Math.min(left, point.x - point.z * tanX);
      rightEdge = Math.max(rightEdge, point.x + point.z * tanX);
      bottom = Math.min(bottom, point.y - point.z * tanY);
      top = Math.max(top, point.y + point.z * tanY);
    }
  });
  const x = settings.target ? 0 : (left + rightEdge) / 2;
  const y = settings.target ? 0 : (bottom + top) / 2;
  const target = pivot.clone().addScaledVector(right, x).addScaledVector(up, y);
  const radius = Math.max((x - left) / tanX, (rightEdge - x) / tanX,
    (y - bottom) / tanY, (top - y) / tanY);
  return { target, theta, phi, radius };
}

function mount(renderer, scene, model, bounds) {
  const center = bounds.getCenter(v3());
  const size = bounds.getSize(v3());
  const extent = Math.max(size.x, size.y, size.z);
  const pivot = settings.target ? v3().fromArray(settings.target) : center;
  const head = settings.face ? v3().fromArray(settings.face) :
    v3().set(center.x, bounds.max.y - size.y * 0.25, bounds.max.z - size.z * 0.22);
  const headSize = settings['face-size'] ?? size.y * 0.54;
  // Match the calibrated distance and small in-plane angle of frame 3259.
  const portraitZoom = 1.2321;
  const portraitRoll = radians(1.533);
  const camera = new THREE.PerspectiveCamera(settings.fov, 1, extent * 0.001, extent * 24);
  camera.position.set(0, 0, extent * 2);
  const controls = new OrbitControls(camera, canvas);
  controls.minPolarAngle = radians(5);
  controls.maxPolarAngle = radians(178);
  controls.dampingFactor = 0.17;
  controls.rotateSpeed = 0.63;
  controls.zoomSpeed = 0.9;
  controls.cursor.copy(center);
  controls.maxTargetRadius = extent;
  const homeTheta = radians(settings.azimuth);
  const homePhi = radians(90 - settings.elevation);
  let active = 'face';
  let altered = false;
  let tanX, tanY, transition, animationFrame;

  function updateViewport() {
    const width = Math.max(1, canvas.clientWidth);
    const height = Math.max(1, canvas.clientHeight);
    const free = Math.max(height * 0.65, toolbar.getBoundingClientRect().top);
    const pixelRatio = Math.min(Math.max(2, devicePixelRatio), 3, Math.sqrt(5_300_000 / (width * height)));
    renderer.setDrawingBufferSize(width, height, pixelRatio);
    const lens = Math.tan(radians(settings.fov) / 2) / Math.min(width, free);
    tanX = lens * width * settings.fill;
    tanY = lens * free * settings.fill;
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(lens * height));
    camera.setViewOffset(width, height, 0, (height - free) / 2, width, height);
  }

  function preset(mode, home) {
    if (mode === 'face') {
      return {
        target: head, theta: radians(settings['face-azimuth']),
        phi: radians(90 - settings['face-elevation']),
        radius: portraitZoom * headSize / (2 * Math.min(tanX, tanY)),
      };
    }
    if (mode === 'side') {
      return fitBody(model, pivot, radians(104), radians(87.4), tanX, tanY);
    }
    const theta = home ? homeTheta : controls.getAzimuthalAngle();
    const phi = home ? homePhi : controls.getPolarAngle();
    const pose = fitBody(model, pivot, theta, phi, tanX, tanY);
    if (home && settings.distance) pose.radius = settings.distance;
    return pose;
  }

  function applyPose({ target, radius, phi, theta, zoom = camera.zoom }) {
    if (camera.zoom !== zoom) {
      camera.zoom = zoom;
      camera.updateProjectionMatrix();
    }
    controls.target.copy(target);
    camera.position.setFromSphericalCoords(radius, phi, theta).add(target);
    controls.update();
  }

  function requestRender() {
    if (!animationFrame) animationFrame = requestAnimationFrame(draw);
  }

  const upright = new THREE.Quaternion();
  function renderView() {
    // Keep the orientation used for orbiting independent of the lens roll.
    upright.copy(camera.quaternion);
    camera.rotateZ(portraitRoll * (camera.zoom - 1) / (portraitZoom - 1));
    renderer.render(scene, camera);
    camera.quaternion.copy(upright);
  }

  function draw(now) {
    animationFrame = 0;
    if (transition) {
      const { from, to, started } = transition;
      const t = THREE.MathUtils.clamp((now - started) / 540, 0, 1);
      const progress = t * t * (3 - 2 * t);
      const interpolate = (a, b) => THREE.MathUtils.lerp(a, b, progress);
      applyPose({
        zoom: interpolate(from.zoom, to.zoom),
        target: v3().lerpVectors(from.target, to.target, progress),
        theta: interpolate(from.theta, to.theta), phi: interpolate(from.phi, to.phi),
        radius: interpolate(from.radius, to.radius),
      });
      if (t < 1) requestRender();
      else transition = null;
    } else {
      controls.update();
    }
    renderView();
  }

  function switchView(mode, home = false, animate = true) {
    const to = preset(mode, home);
    to.zoom = mode === 'face' ? portraitZoom : 1;
    const from = {
      zoom: camera.zoom, target: controls.target.clone(), radius: controls.getDistance(),
      theta: controls.getAzimuthalAngle(), phi: controls.getPolarAngle(),
    };
    const turn = to.theta - from.theta;
    to.theta = from.theta + Math.atan2(Math.sin(turn), Math.cos(turn));
    active = mode;
    altered = false;
    bodyButton.setAttribute('aria-pressed', String(active === 'body'));
    faceButton.setAttribute('aria-pressed', String(active === 'face'));
    sideButton.setAttribute('aria-pressed', String(active === 'side'));
    controls.enableDamping = false;
    controls.update();
    controls.enableDamping = !reduceMotion.matches;
    controls.minDistance = Math.min(to.radius * 0.7, mode === 'face' ? headSize * 0.54 : extent * 0.40);
    controls.maxDistance = Math.max(extent * 6, to.radius * 2, from.radius);
    camera.far = controls.maxDistance + extent * 3;
    camera.updateProjectionMatrix();
    if (animate && !reduceMotion.matches) {
      transition = { from, to, started: performance.now() };
    } else {
      transition = null;
      applyPose(to);
    }
    requestRender();
  }

  function interrupt() {
    transition = null;
    altered = true;
  }
  controls.addEventListener('start', interrupt);
  controls.addEventListener('change', requestRender);
  bodyButton.addEventListener('click', () => switchView('body', active !== 'body' && !altered));
  faceButton.addEventListener('click', () => switchView('face'));
  sideButton.addEventListener('click', () => switchView('side'));
  document.querySelector('#reset').addEventListener('click', () => switchView('face', true));
  canvas.addEventListener('keydown', event => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    const pose = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
    switch (event.key) {
      case 'ArrowLeft': pose.theta -= radians(7); break;
      case 'ArrowRight': pose.theta += radians(7); break;
      case 'ArrowUp': pose.phi -= radians(5); break;
      case 'ArrowDown': pose.phi += radians(5); break;
      case '+': case '=': pose.radius *= 0.9; break;
      case '-': pose.radius /= 0.9; break;
      default: return;
    }
    interrupt();
    event.preventDefault();
    applyPose({ ...pose, target: controls.target });
  });
  window.addEventListener('resize', () => {
    updateViewport();
    if (altered) requestRender();
    else switchView(active, true, false);
  });
  toolbar.hidden = false;
  updateViewport();
  switchView('face', true, false);
  renderView();
}

async function start() {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.toneMapping = THREE.LinearToneMapping;
  renderer.toneMappingExposure = settings.exposure;
  const scene = new THREE.Scene();
  const loader = new GLTFLoader();
  const gltf = await loader.parseAsync(readEmbeddedGLB(), '');
  const model = gltf.scene;
  model.traverse(object => {
    if (object.isLight) object.visible = false;
  });
  scene.add(model);
  const bounds = new THREE.Box3().setFromObject(model, true);
  if (bounds.isEmpty() || bounds.max.y <= bounds.min.y) throw new Error('Empty model');
  groundShadow(renderer, scene, bounds, settings.ground, settings.shadow);
  lightStudio(renderer, scene, model, bounds, settings['self-shadow']);
  mount(renderer, scene, model, bounds);
  status.remove();
}

start().catch(error => {
  console.error(error);
  toolbar.hidden = true;
  status.textContent = /WebGL/i.test(error.message)
    ? '请在支持 WebGL 2 的浏览器里打开此文件。' : '无法载入模型，请检查文件是否完整。';
});
