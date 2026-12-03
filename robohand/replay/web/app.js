import * as THREE from 'three';
import {OrbitControls} from './vendor/OrbitControls.js';

const $ = id => document.getElementById(id);
const base = new URL('./', location.href);
let session, index = 0, epoch = 0;
let playback, seekTimer, controller;
let autoFit = true, gloveFit = true, lastFrame;
const previewURLs = [], comparisonURLs = [];
let zoomURL;
const clouds = new Map(), handObjects = [];
const models = new Map();

function makeView(element) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#0b1118');
  const camera = new THREE.PerspectiveCamera(50, 1, .001, 100);
  camera.up.set(0, 0, 1);
  camera.position.set(.5, -.7, .6);
  const renderer = new THREE.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  element.append(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.minDistance = .02;
  const resize = new ResizeObserver(() => {
    const w = element.clientWidth, h = element.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w/h;
    camera.updateProjectionMatrix();
  });
  resize.observe(element);
  return {scene, camera, renderer, controls};
}

let view, glove;
try {
  view = makeView($('viewport'));
  glove = makeView($('glove-view'));
} catch (error) {
  $('message').textContent = `브라우저의 WebGL을 사용할 수 없습니다: ${error.message}`;
  throw error;
}
const grid = new THREE.GridHelper(2, 40, '#365466', '#1b303f');
grid.rotation.x = Math.PI/2;
view.scene.add(grid);
const axes = new THREE.AxesHelper(.15);
view.scene.add(axes);
let board;

function animate() {
  requestAnimationFrame(animate);
  for (const v of [view, glove]) {
    v.controls.update();
    if (v.renderer.domElement.clientHeight) v.renderer.render(v.scene, v.camera);
  }
}
animate();

async function request(path, params = {}, signal) {
  const url = new URL(path, base);
  url.search = new URLSearchParams(params);
  const response = await fetch(url, {signal});
  if (!response.ok) {
    const body = await response.json();
    throw new Error(body.error || response.statusText);
  }
  return response;
}

function clearClouds() {
  for (const cloud of clouds.values()) {
    view.scene.remove(cloud);
    cloud.geometry.dispose();
    cloud.material.dispose();
  }
  clouds.clear();
  for (const model of models.values()) {
    view.scene.remove(model);
    model.geometry.dispose();
    model.material.dispose();
  }
  models.clear();
}

function updateModelVisibility() {
  for (const cloud of clouds.values()) cloud.visible = cloud.userData.inFrame && $('show-cloud').checked;
  for (const model of models.values()) {
    const enabled = model.userData.kind === 'hand' ? $('show-hand-model').checked : $('show-object-model').checked;
    model.visible = model.userData.inFrame && enabled;
    model.material.opacity = +$('opacity').value;
    model.material.wireframe = $('wireframe').checked;
  }
}

function drawModels(meta, buffer, start) {
  const shown = new Set((meta.models || []).map(item => item.id));
  for (const [id, model] of models) model.userData.inFrame = shown.has(id);
  for (const item of meta.models || []) {
    let model = models.get(item.id);
    if (!model) {
      model = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({
        vertexColors:true, transparent:true, opacity:+$('opacity').value,
        side:THREE.DoubleSide, depthWrite:false, polygonOffset:true, polygonOffsetFactor:-1}));
      models.set(item.id, model);
      view.scene.add(model);
    }
    model.userData = {kind:item.kind, inFrame:true};
    model.geometry.dispose();
    model.geometry = new THREE.BufferGeometry();
    model.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer, start+item.positions, item.count*3), 3));
    model.geometry.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buffer, start+item.colors, item.count*3), 3, true));
    model.geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(buffer, start+item.faces, item.triangle_count*3), 1));
    model.geometry.computeBoundingSphere();
  }
  updateModelVisibility();
  $('stats').dataset.models = shown.size;
}

function drawDiagnostics() {
  if (!lastFrame) return;
  const {meta, buffer, start} = lastFrame;
  const selected = $('compare-target').value;
  const quality = meta.fitting?.metrics?.[selected];
  let note = '';
  if (meta.fitting?.run && !meta.fitting.calibration_compatible) note = '보정 파일이 달라 모델 표시를 중단했습니다.';
  else if (meta.fitting?.run && !meta.fitting.exact_frame) note = '이 프레임에는 추정이 없습니다. ← 추정 / 추정 → 버튼으로 이동하세요.';
  else if (quality) {
    const status = {rgb_fitted:'다중 RGB fitting', reference_initialized:'기준 프레임',
      rgbd_refined:'깊이·윤곽으로 물체 재피팅', MHR_multiview_RGBD_fit:'MHR · 깊이·윤곽 재피팅',
      tool_rgbd_fit:'도구 윤곽·깊이 피팅',
      depth_fallback_low_rgb_confidence:'RGB 대응 부족 · 깊이 보조 결과', not_observed:'미관측',
      insufficient_pose_evidence:'물체 자세를 추정할 관측 부족',
      insufficient_hand_observations:'손 자세를 추정할 다중 시점 관측 부족',
      MHR_multiview_RGB_fit:'MHR · 다중 RGB 관절 fitting', MANO_multiview_RGB_fit:'MANO · 다중 RGB 관절 fitting'};
    note = status[quality.status || quality.source] || quality.source || quality.status || '';
    if (quality.supporting_views?.length) note += ` · ${quality.supporting_views.length}개 시점`;
    if (quality.status === 'tool_rgbd_fit' && quality.handle_opening_delta_deg != null) {
      note += `\n손잡이 각도 보정 ${quality.handle_opening_delta_deg}° · 촬영 메쉬 기준`;
    }
    if (quality.reprojection_rmse_px != null) note += `\nRGB 재투영 ${quality.reprojection_rmse_px.toFixed(2)} px · ${quality.rgb_views}개 시점`;
    if (quality.registration_median_mm != null) note += `\n관절 정합 ${quality.registration_median_mm.toFixed(1)} mm`;
  }
  $('fit-metrics').textContent = note;
  drawComparisons(meta, buffer, start, selected, quality);
}

function drawComparisons(meta, buffer, start, selected, quality) {
  const kind = $('comparison-view').value;
  const cards = $('comparison-cameras');
  const comparisons = new Map((meta.comparisons || []).filter(item => item.target === selected && item.kind === kind)
    .map(item => [item.camera, item]));
  cards.replaceChildren();
  revokeURLs(comparisonURLs);
  $('comparisons').hidden = !comparisons.size;
  $('show-comparisons').hidden = !comparisons.size;
  $('projection-legend').hidden = kind !== 'overlay' || !Object.values(quality?.cameras || {})
    .some(values => 'contour_mean_px' in values);
  $('depth-legend').hidden = kind !== 'residual';
  document.body.classList.toggle('has-comparisons', !!comparisons.size);

  function metric(list, label, text) {
    const row = document.createElement('div');
    const title = document.createElement('dt');
    const value = document.createElement('dd');
    title.textContent = label;
    value.textContent = text;
    row.append(title, value);
    list.append(row);
  }
  const format = (value, unit) => value == null ? '—' : `${value.toFixed(2)} ${unit}`;
  const evidence = session.analysis?.targets.find(target => target.id === selected)?.kind === 'hand' ? '관절' : '대응점';
  for (const [cameraIndex, camera] of session.cameras.entries()) {
    const item = comparisons.get(camera.key);
    if (!item) continue;
    const values = quality?.cameras?.[camera.key] || {};
    const card = document.createElement('article');
    card.className = 'comparison-card';
    const heading = document.createElement('h3');
    const recovered = quality?.recovered_mask_views?.includes(camera.key) ? ' · 마스크 재검출' : '';
    heading.textContent = `RGB-D ${cameraIndex+1} · ${camera.key}${recovered}`;
    const list = document.createElement('dl');
    if (values.reprojection_count) {
      metric(list, 'RGB 재투영 RMSE', `${format(values.reprojection_rmse_px, 'px')} · ${evidence} ${values.reprojection_count}개`);
      metric(list, 'RGB 재투영 P95', format(values.reprojection_p95_px, 'px'));
    } else {
      metric(list, 'RGB 재투영 RMSE', '—');
    }
    const iou = values.silhouette_observed_pixels === 0 ? '마스크 없음' :
      values.silhouette_iou == null ? '—' : `${(100*values.silhouette_iou).toFixed(1)}%`;
    metric(list, '실루엣 IoU', iou);
    if ('contour_mean_px' in values) {
      metric(list, '윤곽 평균 / P95', `${format(values.contour_mean_px, 'px')} / ${format(values.contour_p95_px, 'px')}`);
    }
    metric(list, '깊이 중앙값 / RMSE', `${format(values.depth_median_mm, 'mm')} / ${format(values.depth_rmse_mm, 'mm')}`);
    const data = new Uint8Array(buffer, start+item.offset, item.bytes);
    const jpg = new Blob([data], {type:'image/jpeg'});
    const url = URL.createObjectURL(jpg);
    comparisonURLs.push(url);
    const button = document.createElement('button');
    button.className = 'comparison-image';
    button.type = 'button';
    const image = document.createElement('img');
    image.src = url;
    image.alt = `${heading.textContent} · ${kind === 'overlay' ? 'RGB 투영' : '깊이 오차'}`;
    button.title = '원본 크기로 보기';
    button.onclick = () => {
      pause();
      $('zoom-title').textContent = image.alt;
      zoomURL = URL.createObjectURL(jpg);
      $('zoom-image').src = zoomURL;
      $('zoom-image').alt = image.alt;
      $('comparison-zoom').showModal();
    };
    button.append(image);
    card.append(heading, button, list);
    cards.append(card);
  }
}

function prepareAnalysis(data) {
  $('analysis-controls').hidden = !(data.analyses || []).length;
  $('analysis').replaceChildren(new Option('모델 없음', 'none'));
  for (const item of data.analyses || []) {
    const label = item.parent_run ? `RGB-D 재피팅 · ${item.id}` : item.id;
    $('analysis').add(new Option(`${label} · ${item.frames}프레임`, item.id));
  }
  $('analysis').value = data.analysis?.id || 'none';
  $('play-fitted').disabled = !data.analysis?.frame_indices?.length;
  $('compare-target').replaceChildren();
  for (const target of data.analysis?.targets || []) $('compare-target').add(new Option(target.label || target.id, target.id));
  const sources = [...new Set(Object.values(data.analysis?.assets || {}).map(item => item.source))];
  const assetLabel = {measured_partial_depth_surface:'깊이 측정 부분 표면', SAM_3D_Objects:'SAM 3D Objects',
    SAM_3D_Objects_capture:'SAM 3D · 단독 촬영', MV_SAM3D_capture:'MV-SAM3D · 단독 촬영'};
  $('analysis-source').textContent = sources.map(source => assetLabel[source] || source).join(' · ');
  if (!data.analysis) {
    $('comparisons').hidden = true;
    document.body.classList.remove('has-comparisons');
  }
}

async function openAnalysis(id) {
  if (!session) return;
  pause();
  const {version, signal} = beginRequest();
  try {
    const response = await request('api/session', {session:session.id, analysis:id}, signal);
    const data = await response.json();
    if (version !== epoch) return;
    const target = $('compare-target').value;
    session = data;
    prepareAnalysis(data);
    if (data.analysis?.targets.some(item => item.id === target)) $('compare-target').value = target;
    const available = data.analysis?.frame_indices || [];
    autoFit = true;
    await loadFrame(available.length && !available.includes(index) ? available[0] : index);
  } catch (error) {
    if (version === epoch && error.name !== 'AbortError') {
      $('analysis').value = session.analysis?.id ?? 'none';
      $('message').textContent = error.message;
    }
  }
}

function fit(v, objects) {
  const bounds = new THREE.Box3();
  for (const object of objects) {
    if (object.geometry.attributes.position.count) bounds.expandByObject(object);
  }
  if (bounds.isEmpty()) return;
  const center = bounds.getCenter(new THREE.Vector3());
  const extent = bounds.getSize(new THREE.Vector3());
  const distance = Math.max(.15, extent.length() / Math.min(1, v.camera.aspect) * 1.25);
  v.controls.target.copy(center);
  v.camera.position.copy(center).add(new THREE.Vector3(.35, -.8, .55).normalize().multiplyScalar(distance));
  v.controls.update();
}

function drawHands(hands) {
  for (const item of handObjects) {
    glove.scene.remove(item);
    item.geometry.dispose();
    item.material.dispose();
  }
  handObjects.length = 0;
  for (let h = 0; h < hands.length; h++) {
    const hand = hands[h];
    const offset = hand.side === 'left' ? -.14 : hand.side === 'right' ? .14 : (h-.5)*.28;
    const points = hand.points.map(p => [p[0]+offset, p[1], p[2]]);
    const positions = [], colors = [];
    for (let i = 0; i < points.length; i++) {
      const parent = hand.parents[i];
      if (parent === i) continue;
      positions.push(...points[i], ...points[parent]);
      const c = new THREE.Color(hand.colors[i]);
      colors.push(c.r, c.g, c.b, c.r, c.g, c.b);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    const bones = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({vertexColors:true}));
    const jointsGeometry = new THREE.BufferGeometry();
    jointsGeometry.setAttribute('position', new THREE.Float32BufferAttribute(points.flat(), 3));
    const joints = new THREE.Points(jointsGeometry, new THREE.PointsMaterial({color:'#eaf3fc', size:4, sizeAttenuation:false}));
    for (const item of [bones, joints]) {
      glove.scene.add(item);
      handObjects.push(item);
    }
  }
  $('glove-status').textContent = hands.length ? hands.map(h => `${h.side === 'left' ? '왼손' : '오른손'} Δ${h.gap_ms.toFixed(1)} ms`).join(' · ') : '이 시각에 가까운 손 샘플이 없습니다.';
  if (gloveFit && hands.length) {
    fit(glove, handObjects);
    gloveFit = false;
  }
}

function revokeURLs(urls) {
  urls.splice(0).forEach(url => URL.revokeObjectURL(url));
}

function drawFrame(buffer) {
  const length = new DataView(buffer).getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const start = 4+length;
  lastFrame = {meta, buffer, start};
  const shown = new Set(meta.cameras.map(c => c.key));
  for (const [key, cloud] of clouds) cloud.userData.inFrame = shown.has(key);
  let total = 0;
  revokeURLs(previewURLs);
  $('previews').replaceChildren();
  for (const c of meta.cameras) {
    let cloud = clouds.get(c.key);
    if (!cloud) {
      cloud = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({vertexColors:true, size:+$('size').value, sizeAttenuation:false}));
      clouds.set(c.key, cloud);
      view.scene.add(cloud);
    }
    cloud.userData.inFrame = true;
    cloud.visible = $('show-cloud').checked;
    cloud.geometry.dispose();
    cloud.geometry = new THREE.BufferGeometry();
    cloud.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer, start+c.positions, c.count*3), 3));
    cloud.geometry.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buffer, start+c.colors, c.count*3), 3, true));
    cloud.geometry.computeBoundingSphere();
    total += c.count;
    const row = document.createElement('div');
    row.className = 'preview';
    const caption = document.createElement('p');
    caption.textContent = `RGB-D ${session.cameras.findIndex(item => item.key === c.key)+1}`;
    row.append(caption);
    for (const key of ['image', 'depth_image']) {
      const section = c[key];
      const url = URL.createObjectURL(new Blob([new Uint8Array(buffer, start+section.offset, section.bytes)], {type:'image/jpeg'}));
      previewURLs.push(url);
      const image = document.createElement('img');
      image.src = url;
      image.alt = `${caption.textContent} ${key === 'image' ? '컬러' : '깊이'}`;
      row.append(image);
    }
    $('previews').append(row);
  }
  index = meta.index;
  $('timeline').value = index;
  $('frame').value = index+1;
  $('time').textContent = `${meta.time_s.toFixed(3)} / ${((session.count-1)/session.fps).toFixed(3)} s`;
  $('stats').textContent = `${total.toLocaleString()}개 포인트 · ${meta.cameras.length}개 카메라`;
  $('stats').dataset.frame = index;
  $('stats').dataset.points = total;
  drawModels(meta, buffer, start);
  drawDiagnostics();
  $('message').textContent = total || !meta.cameras.length ? '' : '이 깊이 범위에 유효한 포인트가 없습니다.';
  drawHands(meta.hands);
  if (autoFit && total) {
    const fittedModels = [...models.values()].filter(model => model.visible);
    fit(view, fittedModels.length ? fittedModels : [...clouds.values()].filter(cloud => cloud.visible));
    autoFit = false;
  }
}

function beginRequest() {
  controller?.abort();
  controller = new AbortController();
  return {version:++epoch, signal:controller.signal};
}

async function loadFrame(target) {
  if (!session) return false;
  const {version, signal} = beginRequest();
  try {
    const keys = [...$('cameras').querySelectorAll('input:checked')].map(el => el.value);
    const params = {session:session.id, index:Math.min(session.count-1, Math.max(0, Math.round(target))),
      stride:$('stride').value, color:$('color').value, clean:$('clean').checked ? '1':'0', cameras:keys.join(','),
      analysis:session.analysis?.id ?? 'none'};
    if ($('range').checked) {
      params.near = +$('near').value/1000;
      params.far = +$('far').value/1000;
    }
    const response = await request('api/frame', params, signal);
    const buffer = await response.arrayBuffer();
    if (version !== epoch) return false;
    drawFrame(buffer);
    return true;
  } catch (error) {
    if (version === epoch && error.name !== 'AbortError') {
      pause();
      $('message').textContent = error.message;
    }
    return false;
  }
}

function pause() {
  clearTimeout(playback?.timer);
  clearTimeout(seekTimer);
  if (playback) controller?.abort();
  playback = null;
  $('play').textContent = '▶ 재생';
}

async function tick(state) {
  if (playback !== state) return;
  const elapsed = (performance.now()-state.start)/1000 * +$('speed').value;
  const position = Math.min(state.last, Math.floor(state.index+elapsed*session.fps));
  // Fitting results are sparse. Wait for each one to render before attempting the next.
  const target = state.frames ? state.frames[state.next] : position;
  if (target > index && target <= position) {
    if (await loadFrame(target)) state.next++;
  }
  if (playback !== state) return;
  if (index >= state.last) return pause();
  state.timer = setTimeout(() => tick(state), 5);
}

function fittedPlaybackFrames() {
  const option = $('play-fitted');
  return option.checked && !option.disabled ? session.analysis.frame_indices : null;
}

async function togglePlay() {
  if (!session || $('play').disabled) return;
  if (playback) return pause();
  const frames = fittedPlaybackFrames();
  const state = {frames, last:frames?.at(-1) ?? session.count-1};
  playback = state;
  $('play').textContent = 'Ⅱ 일시정지';
  const first = index >= state.last ? frames?.[0] ?? 0 : frames?.find(frame => frame >= index) ?? index;
  if (first !== index && !await loadFrame(first)) {
    if (playback === state) pause();
    return;
  }
  if (playback !== state) return;
  state.start = performance.now();
  state.index = index;
  state.next = frames?.findIndex(frame => frame > index) ?? 0;
  tick(state);
}

async function openSession(id, analysis) {
  pause();
  const {version, signal} = beginRequest();
  session = null;
  clearClouds();
  lastFrame = null;
  $('stats').textContent = '';
  delete $('stats').dataset.frame;
  delete $('stats').dataset.points;
  $('previews').replaceChildren();
  revokeURLs(previewURLs);
  revokeURLs(comparisonURLs);
  $('comparison-cameras').replaceChildren();
  $('glove-panel').hidden = true;
  $('show-cloud').checked = true;
  $('comparisons').hidden = true;
  $('show-comparisons').hidden = true;
  document.body.classList.remove('has-comparisons');
  $('play').disabled = true;
  $('message').textContent = '녹화를 불러오는 중입니다.';
  try {
    const response = await request('api/session', analysis ? {session:id, analysis} : {session:id}, signal);
    const data = await response.json();
    if (version !== epoch) return;
    session = data;
    prepareAnalysis(data);
    index = 0;
    autoFit = gloveFit = true;
    clearClouds();
    lastFrame = null;
    $('cameras').replaceChildren();
    for (let i = 0; i < data.cameras.length; i++) {
      const c = data.cameras[i];
      const label = document.createElement('label');
      label.className = 'check';
      label.style.color = `rgb(${c.color.join(',')})`;
      const check = document.createElement('input');
      check.type = data.coordinates === 'board' ? 'checkbox' : 'radio';
      check.name = 'camera';
      check.value = c.key;
      check.checked = data.coordinates === 'board' ? c.calibrated : i === 0;
      check.disabled = data.coordinates === 'board' && !c.calibrated;
      check.addEventListener('change', () => reconfigure());
      label.append(check, `RGB-D ${i+1} · ${c.serial}`);
      $('cameras').append(label);
    }
    $('badge').textContent = `${data.cameras.some(c => c.approximate) ? '근사 깊이' : '원본 16비트 깊이'} · ${data.coordinates === 'board' ? '보드 좌표계' : '카메라 좌표계'}`;
    const origin = {session:'녹화에 저장된 보정', inferred:'녹화 직전 보정 · 시각으로 추정', active:'현재 보정 · 녹화 당시와 다를 수 있음'};
    $('calibration').textContent = data.calibration_file ? `${origin[data.calibration_origin]} · ${data.calibration_file} (${data.calibration_created_at})` : '보정 파일 없음 · 한 카메라씩 재생';
    $('timeline').max = data.count-1;
    $('frame').max = data.count;
    $('total').textContent = `/ ${data.count}`;
    $('glove-panel').hidden = !data.has_gloves;
    if (board) {
      view.scene.remove(board);
      board.geometry.dispose();
      board.material.dispose();
      board = null;
    }
    if (data.board?.size_m) {
      const [w,h] = data.board.size_m;
      const positions = [0,0,0,w,0,0,w,-h,0,0,-h,0,0,0,0];
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions,3));
      board = new THREE.Line(geometry, new THREE.LineBasicMaterial({color:'#6ee7c5'}));
      board.visible = $('grid').checked;
      view.scene.add(board);
    }
    await loadFrame(data.analysis?.frame_indices?.[0] ?? 0);
    if (version+1 === epoch) $('play').disabled = false;
  } catch (error) {
    if (version === epoch && error.name !== 'AbortError') $('message').textContent = error.message;
  }
}

function reconfigure() {
  pause();
  loadFrame(index);
}
function seek(target) {
  pause();
  loadFrame(target);
}
$('play').onclick = togglePlay;
$('previous').onclick = () => seek(index-1);
$('next').onclick = () => seek(index+1);
$('timeline').addEventListener('input', () => {
  pause();
  const target = +$('timeline').value;
  seekTimer = setTimeout(() => seek(target), 60);
});
$('frame').onchange = () => seek(+$('frame').value-1);
$('session').onchange = () => openSession($('session').value);
for (const id of ['color','stride','clean','near','far']) $(id).onchange = reconfigure;
$('range').onchange = () => {
  $('near').disabled = $('far').disabled = !$('range').checked;
  reconfigure();
};
$('size').oninput = () => {for (const cloud of clouds.values()) cloud.material.size = +$('size').value;};
$('grid').onchange = () => {grid.visible = axes.visible = $('grid').checked; if (board) board.visible = $('grid').checked;};
$('fit').onclick = () => {fit(view,[...clouds.values(), ...models.values()].filter(c=>c.visible)); gloveFit = true; if (lastFrame) drawHands(lastFrame.meta.hands);};
$('analysis').onchange = () => openAnalysis($('analysis').value);
$('play-fitted').onchange = pause;
for (const id of ['show-cloud','show-hand-model','show-object-model','wireframe','opacity']) $(id).oninput = updateModelVisibility;
$('compare-target').onchange = drawDiagnostics;
$('comparison-view').onchange = drawDiagnostics;
$('show-comparisons').onclick = () => $('comparisons').scrollIntoView({block:'start'});
$('comparison-zoom').onclose = () => {
  URL.revokeObjectURL(zoomURL);
  $('zoom-image').removeAttribute('src');
};
function stepFit(direction) {
  const available = session?.analysis?.frame_indices || [];
  if (!available.length) return;
  const target = direction > 0 ? available.find(i=>i>index) ?? available.at(-1) : available.filter(i=>i<index).at(-1) ?? available[0];
  seek(target);
}
$('previous-fit').onclick = () => stepFit(-1);
$('next-fit').onclick = () => stepFit(1);
$('speed').onchange = () => {
  if (playback) {playback.start = performance.now(); playback.index = index;}
};
document.addEventListener('keydown', event => {
  if (['INPUT','SELECT','TEXTAREA','BUTTON'].includes(event.target.tagName)) return;
  if (event.code === 'Space') {event.preventDefault(); togglePlay();}
  if (event.code === 'ArrowLeft') {event.preventDefault(); seek(index-1);}
  if (event.code === 'ArrowRight') {event.preventDefault(); seek(index+1);}
});

try {
  const response = await request('api/sessions');
  const {sessions} = await response.json();
  if (!sessions.length) throw new Error('녹화 데이터가 없습니다. 데이터셋을 먼저 내려받으세요.');
  for (const id of sessions) $('session').add(new Option(id,id));
  const params = new URLSearchParams(location.search);
  const selected = params.get('session');
  $('session').value = sessions.includes(selected) ? selected : sessions.at(-1);
  await openSession($('session').value, params.get('analysis'));
} catch (error) {
  $('message').textContent = error.message;
}
