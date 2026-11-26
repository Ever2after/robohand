import * as THREE from './vendor/three.module.js';
import {OrbitControls} from './vendor/OrbitControls.js';

const $ = id => document.getElementById(id);
const data = JSON.parse($('capture-data').textContent);
$('capture-data').remove();
const tasks = {'01_suturing':'Suturing · 봉합', '02_incision':'Incision · 절개', '03_needle_holder':'Needle holder · 니들 홀더'};
const rgbColors = ['#72e6d1','#97bbff','#f0bb78','#e8a8f0'];
const meters = 0.001;
const cameraLabels = [];
const viewers = [];
const selection = $('task');
const timeline = $('timeline');
const sceneElement = $('scene');
const cache = new Map();
const chunkCache = new Map();

function getChunk(path) {
  if (!chunkCache.has(path)) {
    const ready = fetch(path).then(response => {
      if (!response.ok) throw new Error(`녹화 데이터를 불러오지 못했습니다 (${response.status}).`);
      return response.json();
    }).catch(error => {
      chunkCache.delete(path);
      throw error;
    });
    chunkCache.set(path,ready);
    if (chunkCache.size > 8) chunkCache.delete(chunkCache.keys().next().value);
  }
  return chunkCache.get(path);
}
const texture = document.createElement('canvas');
const textureContext = texture.getContext('2d', {willReadFrequently:true});
let current = null;
let activeTask = data.tasks[0];
let lastRequest = 0;
let playback = null;

function reportError(error) {
  $('error').hidden = false;
  $('error').textContent = error.message;
  stopPlayback();
  console.error(error);
}

const renderer = new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
sceneElement.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#0e1722');
const camera = new THREE.PerspectiveCamera(45, 1, .015, 30);
camera.up.set(0,0,1);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.minDistance = .11;
orbit.maxDistance = 5;
orbit.zoomToCursor = true;
const poseGroup = new THREE.Group();
const refinedGroup = new THREE.Group();
const rawGroup = new THREE.Group();
scene.add(poseGroup);
poseGroup.add(refinedGroup,rawGroup);
const cloud = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({
  size:2.1, vertexColors:true, sizeAttenuation:false,
}));
scene.add(cloud);

function vector(values) { return new THREE.Vector3(...values); }

function cameraToBoard(pose, p) {
  return new THREE.Vector3(...pose.slice(0,3).map(row => row[0]*p[0]+row[1]*p[1]+row[2]*p[2]+row[3]));
}

function lines(points, color, parent, dashed=false) {
  const settings = {color, opacity:dashed ? .73 : .90, transparent:true};
  const material = dashed ? new THREE.LineDashedMaterial({...settings, dashSize:.009, gapSize:.007}) : new THREE.LineBasicMaterial(settings);
  const mesh = new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(points), material);
  if (dashed) mesh.computeLineDistances();
  parent.add(mesh);
}

function frustum(name, spec, color, distance, group) {
  const {pose,k} = spec;
  const [width,height] = spec.size;
  const corners = [[0,0],[width-1,0],[width-1,height-1],[0,height-1]].map(([u,v]) =>
    cameraToBoard(pose, [(u-k[0][2])*distance/k[0][0], (v-k[1][2])*distance/k[1][1], distance]));
  const center = cameraToBoard(pose,[0,0,0]);
  const segments = corners.flatMap((corner, i) => [center,corner,corner,corners[(i+1)%4]]);
  lines(segments,color,group,group===rawGroup);
  const label = document.createElement('span');
  label.textContent = name;
  label.style.color = color;
  $('labels').append(label);
  cameraLabels.push({label,center,group});
}

function resetView() {
  camera.position.set(1.27,-1.44,1.44);
  orbit.target.set(.10,-.065,.43);
  orbit.update();
  draw();
}

function closeUp() {
  camera.position.set(.47,-.57,.51);
  orbit.target.set(.10,-.085,.07);
  orbit.update();
  draw();
}

function draw() {
  renderer.render(scene,camera);
  for (const {label,center,group} of cameraLabels) {
    const p = center.clone().project(camera);
    label.hidden = !poseGroup.visible || !group.visible || p.z < -1 || p.z > 1 || Math.abs(p.x) > 1 || Math.abs(p.y) > 1;
    label.style.left = `${(p.x+1)*50}%`;
    label.style.top = `${(1-p.y)*50}%`;
  }
}

function setupScene() {
  const [w,h] = data.board;
  const board = [[0,0,0],[w,0,0],[w,-h,0],[0,-h,0]].map(vector);
  lines(board.flatMap((p,i)=>[p,board[(i+1)%4]]), '#b2c2d2', scene);
  const grid = new THREE.GridHelper(.65,13,'#344957','#223442');
  grid.rotation.x = Math.PI/2;
  grid.position.set(.1,-.08,-.018);
  scene.add(grid);
  Object.values(data.depth).forEach((spec,i) => frustum(`D405 ${i+1}`,spec,'#b6c4d4',.084,poseGroup));
  Object.values(data.rgb).forEach((spec,i) => {
    frustum(`RGB ${i+1}`,spec,rgbColors[i],.125,refinedGroup);
    frustum(`RGB ${i+1}`,spec.initial,rgbColors[i],.125,rawGroup);
  });
  rawGroup.visible = false;
  orbit.addEventListener('change',draw);
  new ResizeObserver(() => {
    const {width,height} = sceneElement.getBoundingClientRect();
    camera.aspect = width/height;
    camera.updateProjectionMatrix();
    renderer.setSize(width,height,false);
    draw();
  }).observe(sceneElement);
  resetView();
}

function setupControls() {
  for (const task of data.tasks) selection.add(new Option(tasks[task.id] ?? task.id,task.id));
  Object.values(data.rgb).forEach((spec,index) => {
    $('color').add(new Option(`RGB ${index+1}`,index));
    const figure = document.createElement('figure');
    const imagePanel = document.createElement('div');
    imagePanel.className='image';
    const photo = document.createElement('img');
    photo.alt = `RGB ${index+1} 원본 영상 프레임`;
    photo.addEventListener('load', () => {if (Number($('color').value)===index) colorCloud();});
    const overlay = document.createElement('canvas');
    [overlay.width,overlay.height] = spec.size;
    overlay.setAttribute('aria-hidden','true');
    imagePanel.append(photo,overlay);
    const caption = document.createElement('figcaption');
    const label = document.createElement('span');
    label.textContent=`RGB ${index+1}`;
    label.style.color=rgbColors[index];
    const status=document.createElement('span');
    caption.append(label,status);
    figure.append(imagePanel,caption);
    $('views').append(figure);
    viewers.push({photo,overlay,spec,status,ctx:overlay.getContext('2d')});
  });
  selection.addEventListener('change',() => loadTask(data.tasks.find(task => task.id===selection.value)));
  $('color').addEventListener('change',colorCloud);
  $('projection').addEventListener('change',drawProjections);
  $('cameras').addEventListener('change',() => {poseGroup.visible=$('cameras').checked;draw();});
  $('raw').addEventListener('change',updatePoseMode);
  $('reset').addEventListener('click',resetView);
  $('close-up').addEventListener('click',closeUp);
  timeline.addEventListener('input',() => {stopPlayback();showFrame();});
  $('play').addEventListener('click',togglePlayback);
  updatePoseMode();
}

function updatePoseMode() {
  const raw=$('raw').checked;
  rawGroup.visible=raw;
  refinedGroup.visible=!raw;
  for (const {status,spec} of viewers) {
    const err = spec.validation?.[raw ? 'vggt' : 'refined_held_out']?.rmse_px;
    status.textContent=err===undefined ? spec.method : `보드 코너 RMSE ${err.toFixed(2)} px`;
    status.title=`${raw ? 'VGGT-Omega' : spec.method} · 1280 × 720 기준`;
  }
  colorCloud();
  drawProjections();
  draw();
}

function bytesFromBase64(value) {
  if (Uint8Array.fromBase64) return Uint8Array.fromBase64(value);
  return Uint8Array.from(atob(value),character=>character.charCodeAt(0));
}

async function unpack(frame, key) {
  if (cache.has(key)) return cache.get(key);
  const stream = new Blob([bytesFromBase64(frame.data)]).stream().pipeThrough(new DecompressionStream('gzip'));
  const buffer = await new Response(stream).arrayBuffer();
  const n=frame.count;
  if (buffer.byteLength !== n*11) throw new Error('포인트클라우드 데이터 크기가 맞지 않습니다.');
  const quantized = new Int16Array(buffer,0,n*3);
  const cloud = {n, positions:Float32Array.from(quantized,p=>p*meters),
    masks:new Uint8Array(buffer,n*6,n), rawMasks:new Uint8Array(buffer,n*7,n),
    colors:new Uint8Array(buffer,n*8,n*3)};
  cache.set(key,cloud);
  if (cache.size>30) cache.delete(cache.keys().next().value);
  return cloud;
}

const toLinear = Float32Array.from({length:256},(_,i) => new THREE.Color().setRGB(i/255,0,0,THREE.SRGBColorSpace).r);

function colorCloud() {
  if (!current) return;
  const {n,colors,positions}=current.points;
  const raw=$('raw').checked;
  const masks=raw ? current.points.rawMasks : current.points.masks;
  const source=Number($('color').value);
  const array=new Float32Array(n*3);
  const view=viewers[source];
  const spec=raw ? view?.spec.initial : view?.spec;
  let pixels=null;
  if (view && view.photo.complete && view.photo.naturalWidth) {
    [texture.width,texture.height]=view.spec.size;
    textureContext.drawImage(view.photo,0,0,texture.width,texture.height);
    pixels=textureContext.getImageData(0,0,texture.width,texture.height).data;
  }
  for (let i=0;i<n;i++) {
    const pixel=pixels && (masks[i] & (1<<source)) ? projectedPixel(positions,i,spec) : -1;
    for (let channel=0;channel<3;channel++) {
      const at=i*3+channel;
      array[at]=pixel>=0 ? toLinear[pixels[pixel*4+channel]] : (pixels ? .24 : 1)*toLinear[colors[at]];
    }
  }
  cloud.geometry.setAttribute('color',new THREE.BufferAttribute(array,3));
  draw();
}

function projectedPixel(positions,i,spec) {
  const R=spec.pose, k=spec.k;
  const [width,height]=spec.size;
  const x=positions[3*i]-R[0][3], y=positions[3*i+1]-R[1][3], z=positions[3*i+2]-R[2][3];
  const d=x*R[0][2]+y*R[1][2]+z*R[2][2];
  const u=Math.round(k[0][0]*(x*R[0][0]+y*R[1][0]+z*R[2][0])/d+k[0][2]);
  const v=Math.round(k[1][1]*(x*R[0][1]+y*R[1][1]+z*R[2][1])/d+k[1][2]);
  return d>0 && u>=0 && u<width && v>=0 && v<height ? u+v*width : -1;
}

function drawProjections() {
  if (!current) return;
  const {n,positions}=current.points;
  const raw=$('raw').checked;
  const masks=raw ? current.points.rawMasks : current.points.masks;
  for (const [which,{ctx,overlay,spec}] of viewers.entries()) {
    ctx.clearRect(0,0,overlay.width,overlay.height);
    if (!$('projection').checked) continue;
    ctx.fillStyle=rgbColors[which];
    ctx.globalAlpha=.76;
    for (let i=0;i<n;i+=2) {
      if (!(masks[i] & (1<<which))) continue;
      const pixel=projectedPixel(positions,i,raw ? spec.initial : spec);
      if (pixel>=0) ctx.fillRect(pixel%overlay.width,Math.floor(pixel/overlay.width),1,1);
    }
  }
}

async function showFrame() {
  const request=++lastRequest;
  const task=activeTask;
  const index=Number(timeline.value);
  const chunkIndex=Math.floor(index/data.chunkSize);
  try {
    const frames=await getChunk(task.chunks[chunkIndex]);
    if (request!==lastRequest) return;
    const next=task.chunks[chunkIndex+1];
    if (next) getChunk(next).catch(() => {});
    const frame=frames[index%data.chunkSize];
    if (!frame) throw new Error('해당 시간의 프레임을 찾을 수 없습니다.');
    const points=await unpack(frame,`${task.id}/${index}`);
    if (request!==lastRequest) return;
    $('error').hidden=true;
    current={frame,points};
    const geometry=new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.BufferAttribute(points.positions,3));
    geometry.computeBoundingSphere();
    cloud.geometry.dispose();
    cloud.geometry=geometry;
    for (const [i,{photo}] of viewers.entries()) photo.src=`data:image/jpeg;base64,${frame.images[i]}`;
    const duration=task.times.at(-1);
    $('time').textContent=`${frame.time.toFixed(1)} / ${duration.toFixed(1)} s`;
    const format=new Intl.NumberFormat('ko-KR');
    $('summary').textContent=`${format.format(points.n)} 점 · 7대 호스트 시각 편차 ${frame.host_spread_ms.toFixed(0)} ms`;
    colorCloud();
    drawProjections();
  } catch (error) {
    if (request===lastRequest) reportError(error);
  }
}

function stopPlayback() {
  if (playback!==null) window.clearTimeout(playback.timer);
  playback=null;
  $('play').textContent='재생';
}

async function advancePlayback(state) {
  if (playback!==state) return;
  if (Number(timeline.value)>=Number(timeline.max)) {stopPlayback();return;}
  const start=performance.now();
  timeline.stepUp();
  await showFrame();
  if (playback!==state) return;
  const delay=Math.max(0,1000/activeTask.fps-(performance.now()-start));
  state.timer=window.setTimeout(() => advancePlayback(state),delay);
}

async function togglePlayback() {
  if (playback!==null) {stopPlayback();return;}
  const state={timer:null};
  playback=state;
  $('play').textContent='일시정지';
  if (Number(timeline.value)>=Number(timeline.max)) {
    timeline.value=0;
    await showFrame();
  }
  if (playback===state) state.timer=window.setTimeout(() => advancePlayback(state),1000/activeTask.fps);
}

function loadTask(task) {
  stopPlayback();
  activeTask=task;
  timeline.max=task.times.length-1;
  timeline.value=Math.round((task.times.length-1)*.45);
  showFrame();
}

setupControls();
setupScene();
loadTask(activeTask);
