// Use SpaghUI's existing node web extension API; no modifications to app.js.
const styles = `
.node:has(> .node-body > .build-video-preview) {
  isolation: isolate;
  border-radius: 8px;
  background-clip: padding-box;
}
/* Paint the outline above child backgrounds, including both right corners.
   Do not clip the node itself: sockets deliberately extend beyond its border. */
.node:has(> .node-body > .build-video-preview)::after {
  content: "";
  position: absolute;
  inset: -1px;
  border: 1px solid;
  border-color: inherit;
  border-radius: inherit;
  pointer-events: none;
  z-index: 1;
}
.node:has(> .node-body > .build-video-preview) :is(.port, .node-resize) { z-index: 2; }
.node:has(> .node-body > .build-video-preview) > .node-title {
  border-radius: 7px 7px 0 0;
  background-clip: padding-box;
}
.node:has(> .node-body > .build-video-preview) .node-outputs {
  border-radius: 0 0 7px 7px;
  background-clip: padding-box;
}
.build-video-preview {
  display: flex;
  flex-direction: column;
  gap: 4px;
  min-width: 0;
}
.build-video-preview > video {
  display: block;
  width: 100%;
  height: auto;
  min-width: 0;
  object-fit: contain;
  background: #111;
  border-radius: 4px;
}
.build-video-preview > video[hidden] { display: none; }
.build-video-preview > .asset-hint { flex: none; }
.node.has-height:has(> .node-body > .build-video-preview) > .node-body {
  flex: 1 0 auto;
  min-height: 0;
}
.node.has-height:has(> .node-body > .build-video-preview) .build-video-preview {
  flex: 1 0 0;
  min-height: 0;
}
.node.has-height .build-video-preview > video:not([hidden]) {
  flex: 1 0 0;
  height: 0;
  min-height: 100px;
}
`;

function ensureStyles() {
  if (document.getElementById('build-video-node-style')) return;
  const style = document.createElement('style');
  style.id = 'build-video-node-style';
  style.textContent = styles;
  document.head.append(style);
}

// A graph redraw disposes all web editors, then recreates them synchronously.
// Keep the media element and its native media buffer across that redraw.
// Truly removed nodes release their player at the end of the current task.
const players = new Map();
function releasePlayer(key, player) {
  if (players.get(key) !== player || player.attached) return;
  players.delete(key);
  player.video.pause();
  player.video.removeAttribute('src');
  player.video.load();
}

function createPlayer() {
  const video = document.createElement('video');
  video.controls = true;
  video.preload = 'auto';
  video.playsInline = true;
  video.loop = true;
  video.hidden = true;
  for (const type of ['pointerdown','dblclick','wheel']) video.addEventListener(type, event=>event.stopPropagation());
  return {video, revision:null, label:'Run to build and preview the video.',
          attached:false, cleanup:null, resume:false};
}

export function render(panel, api) {
  ensureStyles();
  panel.classList.add('build-video-preview');
  const key = JSON.stringify([api.cacheId,api.nodeId]);
  let player = players.get(key);
  if (!player) { player=createPlayer(); players.set(key,player); }
  clearTimeout(player.cleanup);
  player.attached=true;
  const video=player.video;
  const status=document.createElement('div');
  status.className='asset-hint';
  status.textContent=player.label;
  panel.append(video,status);
  let disposed=false, timer=null;
  const controller = new AbortController();
  const requestOptions = {cache:'no-store', signal:controller.signal};
  function resumePlayback() {
    // Do not turn autoplay on for a preview the user has not started.
    video.play().catch(()=>{});
  }
  if (player.resume) { player.resume=false; resumePlayback(); }
  function onError() {
    if (!disposed) status.textContent='Cannot play the video preview in this browser.';
  }
  video.addEventListener('error',onError);
  async function refresh() {
    try {
      const stateQuery=new URLSearchParams({cache:api.cacheId,node:api.nodeId});
      const stateResponse=await fetch('/api/build-video/state?'+stateQuery,requestOptions);
      if (!stateResponse.ok) throw new Error('Cannot read the video preview state.');
      const state=await stateResponse.json();
      const info=state.ui ?? {};
      if (disposed || !info.video_revision || info.video_revision===player.revision) return;
      const query=new URLSearchParams({cache:api.cacheId,node:api.nodeId,v:info.video_revision});
      // Give the native media engine the HTTP URL, not a fully fetched Blob.
      // It can request byte ranges itself, including at the end and on seeks.
      const wasPlaying=!video.paused;
      player.revision=info.video_revision;
      video.src='/api/build-video/preview?'+query;video.hidden=false;
      player.label=`${info.width} × ${info.height} · ${info.frames} frames · ${info.fps} FPS · ${(info.frames/info.fps).toFixed(2)} s`;
      status.textContent=player.label;
      if (wasPlaying) resumePlayback();
    } catch (error) {
      if (!disposed) status.textContent=error.message;
    } finally {
      if (!disposed) timer=setTimeout(refresh,1500);
    }
  }
  refresh();
  api.onDispose(()=>{
    disposed=true;
    clearTimeout(timer);
    controller.abort();
    video.removeEventListener('error',onError);
    player.resume=!video.paused;
    player.attached=false;
    // A synchronous redraw can claim the same player before cleanup runs.
    player.cleanup=setTimeout(()=>releasePlayer(key,player),0);
  });
}
