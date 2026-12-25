import * as THREE from 'three';

// Broad rectangular highlights are especially visible in the eyes.
function reflectionStudio(renderer) {
  const studio = new THREE.Scene();
  studio.background = new THREE.Color(0.22, 0.215, 0.21);
  const plate = new THREE.PlaneGeometry();
  function softbox(x, y, z, width, height, brightness) {
    const material = new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(brightness) });
    const panel = new THREE.Mesh(plate, material);
    panel.position.set(x, y, z);
    panel.scale.set(width, height, 1);
    panel.lookAt(0, 0, 0);
    studio.add(panel);
  }
  softbox(-2.1, 2.6, 3.4, 2.1, 2.7, 7.5);
  softbox(3.2, 0.9, 1.8, 1.1, 3.2, 2.1);
  softbox(1.75, 2.37, 3.3, 0.86, 0.62, 20);
  softbox(0.9, 3.2, -3.3, 4.5, 1.8, 5);
  const generator = new THREE.PMREMGenerator(renderer);
  const environment = generator.fromScene(studio, 0.025, 0.1, 12, { size: 128 });
  generator.dispose();
  plate.dispose();
  studio.children.forEach(mesh => mesh.material.dispose());
  return environment.texture;
}

export function lightStudio(renderer, scene, model, bounds, amount) {
  if (renderer.extensions.has('EXT_color_buffer_float')) {
    scene.environment = reflectionStudio(renderer);
    scene.environmentIntensity = 0.61;
  }
  const fill = new THREE.HemisphereLight(0xfffcfa, 0xe6dcd1, scene.environment ? 1.54 : 2.22);
  const key = new THREE.DirectionalLight(0xfff5e9, 1.88);
  key.position.set(-3, 5, 4);
  const rim = new THREE.DirectionalLight(0xf3f6ff, 1.32);
  rim.position.set(3, 4, -5);
  const windowLight = new THREE.DirectionalLight(0xe4edff, 0.613);
  windowLight.position.set(1.3, 2.7, 3.8);
  scene.add(fill, key, rim, windowLight);
  if (amount === 0) return;

  // Both the model and the light are fixed, so the camera can move freely
  // without having to redraw or filter the fur's shadow map each frame.
  const { center, radius } = bounds.getBoundingSphere(new THREE.Sphere());
  key.target.position.copy(center);
  scene.add(key.target);
  key.position.setLength(radius * 2).add(center);
  key.castShadow = true;
  const shadow = key.shadow;
  shadow.camera = new THREE.OrthographicCamera(-radius, radius, radius, -radius, radius * 0.8, radius * 3.2);
  shadow.mapSize.set(768, 768);
  shadow.normalBias = radius * 0.006;
  shadow.bias = -0.0015;
  shadow.intensity = amount;
  shadow.radius = 11;
  shadow.blurSamples = 17;
  model.traverseVisible(object => {
    if (!object.isMesh || object.material?.transparent) return;
    object.castShadow = object.receiveShadow = true;
  });
  renderer.shadowMap.type = THREE.VSMShadowMap;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
}

// Project from underneath so that only the point nearest the floor contributes.
// Red, green and blue store occlusion at three different distances from the floor.
function projectUnderside(renderer, scene, target, center, ground, width, height) {
  const half = width / 2;
  const camera = new THREE.OrthographicCamera(-half, half, half, -half, 0, 3 * width);
  camera.up.set(0, 0, 1);
  camera.position.set(center.x, ground - width, center.z);
  camera.lookAt(center.x, ground, center.z);
  const material = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    uniforms: { ground: { value: ground }, height: { value: height } },
    vertexShader: `
      uniform float ground, height;
      varying float altitude;
      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        altitude = (world.y - ground) / height;
        gl_Position = projectionMatrix * viewMatrix * world;
      }`,
    fragmentShader: `
      varying float altitude;
      void main() {
        vec3 falloff = exp(-max(altitude, 0.0) * vec3(52.0, 11.0, 3.4));
        gl_FragColor = vec4(falloff, 1.0);
      }`,
  });
  scene.overrideMaterial = material;
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
  scene.overrideMaterial = null;
  material.dispose();
}

function blurUnderside(renderer, input, ratio, amount) {
  const pass = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 2);
  const material = new THREE.ShaderMaterial({
    uniforms: {
      image: { value: input.texture }, stepUV: { value: new THREE.Vector2(ratio, 0) },
      amount: { value: amount }, combine: { value: false },
    },
    vertexShader: `
      varying vec2 texCoord;
      void main() {
        texCoord = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }`,
    fragmentShader: `
      uniform sampler2D image;
      uniform vec2 stepUV;
      uniform float amount;
      uniform bool combine;
      varying vec2 texCoord;
      vec3 sampleLayer(float scale) {
        vec2 d = stepUV * scale;
        return vec3(
          texture2D(image, texCoord + d * 0.0045).r,
          texture2D(image, texCoord + d * 0.0210).g,
          texture2D(image, texCoord + d * 0.0570).b
        );
      }
      void main() {
        vec3 blur = texture2D(image, texCoord).rgb * 0.13298;
        for (int i = 1; i <= 9; ++i) {
          float k = float(i);
          blur += (sampleLayer(k) + sampleLayer(-k)) * 0.13298 * exp(-k*k/18.0);
        }
        if (combine) {
          float alpha = dot(blur, vec3(0.56, 0.36, 0.20)) * amount;
          blur = vec3(min(0.88, alpha));
        }
        gl_FragColor = vec4(blur, 1.0);
      }`,
  });
  const quad = new THREE.PlaneGeometry(2, 2);
  pass.add(new THREE.Mesh(quad, material));
  const intermediate = new THREE.WebGLRenderTarget(input.width, input.height, { depthBuffer: false });
  renderer.setRenderTarget(intermediate);
  renderer.render(pass, camera);
  material.uniforms.image.value = intermediate.texture;
  material.uniforms.stepUV.value.set(0, ratio);
  material.uniforms.combine.value = true;
  renderer.setRenderTarget(input);
  renderer.render(pass, camera);
  renderer.setRenderTarget(null);
  material.dispose();
  quad.dispose();
  intermediate.dispose();
}

export function groundShadow(renderer, scene, bounds, ground, amount) {
  if (amount === 0) return;
  const size = bounds.getSize(new THREE.Vector3());
  const center = bounds.getCenter(new THREE.Vector3());
  const width = Math.max(size.x, size.z, size.y) + 1.25 * size.y;
  const target = new THREE.WebGLRenderTarget(512, 512);
  projectUnderside(renderer, scene, target, center, ground, width, size.y);
  blurUnderside(renderer, target, size.y / width, amount);
  const material = new THREE.MeshBasicMaterial({
    color: 0x493b30, alphaMap: target.texture, side: THREE.BackSide,
    transparent: true, depthWrite: false, toneMapped: false,
  });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(width, width), material);
  floor.rotation.x = Math.PI / 2;
  floor.position.set(center.x, ground - 0.0001 * width, center.z);
  floor.renderOrder = -10;
  scene.add(floor);
}
