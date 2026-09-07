/* IContext — Scene Intelligence Console (frontend) */

const el = (id) => document.getElementById(id);

const state = {
  pollTimer: null,
  feedTimer: null,
  lastEvents: 0,
  running: false,
};

/* ---------- elements ---------- */
const feedImg = el('feed');
const stageEmpty = el('stage-empty');
const statusChip = el('status-chip');
const statusText = el('status-text');
const fpsChip = el('fps-chip');
const resChip = el('res-chip');
const contextText = el('context-text');
const captionText = el('caption-text');
const captionBtn = el('btn-caption');
const detList = el('det-list');
const detCount = el('det-count');
const eventLog = el('event-log');
const btnLive = el('btn-live');
const btnVideo = el('btn-video');
const btnImage = el('btn-image');
const btnStop = el('btn-stop');
const videoPath = el('video-path');
const imageInput = el('image-input');

/* ---------- helpers ---------- */
function fmtTime(ts) {
  const d = new Date(ts * 1000);
  return d.toTimeString().slice(0, 8);
}

function detColorClass(d) {
  if (d.reclassified) return 'reclassified';
  if (d.class === 'person') return 'person';
  return 'object';
}

function renderDetections(dets) {
  detCount.textContent = String(dets.length);
  if (!dets.length) {
    detList.innerHTML = '<div class="list-empty">No detections yet.</div>';
    return;
  }
  detList.innerHTML = dets.map((d) => {
    const pct = Math.round(Math.min(1, d.confidence) * 100);
    const id = d.track_id != null ? `ID ${d.track_id}` : '—';
    return `<div class="det-row">
      <span class="det-color ${detColorClass(d)}"></span>
      <span class="det-name">${escapeHtml(d.display_name)}</span>
      ${d.reclassified ? '<span class="reclass-badge">RECLASS</span>' : ''}
      <span class="det-id">${id}</span>
      <span class="det-conf"><span class="conf-meter"><span class="conf-fill" style="width:${pct}%"></span></span>${pct}%</span>
    </div>`;
  }).join('');
}

function renderEvents(events) {
  if (!events.length) {
    eventLog.innerHTML = '<div class="list-empty">No events yet.</div>';
    return;
  }
  eventLog.innerHTML = events.slice().reverse().map((e) => {
    let body = '';
    if (e.kind === 'reclassify') {
      body = `<span class="event-ts">${fmtTime(e.ts)}</span><span>reclassify</span>
        <span>ID ${e.track_id}: ${escapeHtml(e.before)} → <strong>${escapeHtml(e.after)}</strong></span>`;
    } else if (e.kind === 'reidentify') {
      body = `<span class="event-ts">${fmtTime(e.ts)}</span><span>reidentify</span>
        <span>ID ${e.track_id} ← lost ID ${e.previous_id} (${escapeHtml(e.class_name)})</span>`;
    } else {
      body = `<span class="event-ts">${fmtTime(e.ts)}</span><span>${escapeHtml(e.kind)}</span>`;
    }
    return `<div class="event-row ${e.kind}">${body}</div>`;
  }).join('');
}

function setFeed(src) {
  feedImg.src = src;
  feedImg.hidden = false;
  stageEmpty.style.display = 'none';
}

function clearFeed() {
  feedImg.hidden = true;
  feedImg.removeAttribute('src');
  stageEmpty.style.display = 'flex';
}

function setStatus(running, mode) {
  state.running = running;
  statusChip.classList.toggle('live', running);
  statusText.textContent = running
    ? (mode === 'video' ? 'Live · Video' : 'Live · Camera')
    : 'Idle';
  btnStop.hidden = !running;
  btnLive.disabled = running;
  btnVideo.disabled = running;
  btnImage.disabled = running;
}

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = String(s);
  return d.innerHTML;
}

/* ---------- api calls ---------- */
async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok || data.ok === false) {
    throw new Error(data.error || `request failed (${res.status})`);
  }
  return data;
}

async function startLive(mode, path) {
  try {
    await api('/api/live', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'start', mode, path }),
    });
    startFeedTimer();
  } catch (err) {
    alert(err.message);
  }
}

async function stopLive() {
  try {
    await api('/api/live', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'stop' }),
    });
  } catch (_) { /* ignore */ }
}

async function uploadImage(file) {
  const form = new FormData();
  form.append('file', file);
  try {
    const data = await api('/api/image', { method: 'POST', body: form });
    setFeed('/api/result?t=' + Date.now());
    stopFeedTimer();
    contextText.textContent = data.context || 'No context generated.';
    captionText.textContent = 'Florence-2 scene description appears here.';
    renderDetections(data.detections || []);
    renderEvents([]);
    setStatus(false, null);
  } catch (err) {
    alert(err.message);
  }
}

/* ---------- polling ---------- */
function pollState() {
  fetch('/api/state')
    .then((r) => r.json())
    .then((s) => {
      setStatus(s.running, s.mode);
      fpsChip.textContent = s.running ? `${s.fps.toFixed(1)} FPS` : '— FPS';
      resChip.textContent = s.frame_w ? `${s.frame_w}×${s.frame_h}` : '—';

      if (s.running && s.has_feed) {
        if (feedImg.hidden || !feedImg.src.includes('/api/frame')) {
          setFeed('/api/frame?t=' + Date.now());
        }
      } else if (s.has_result && !s.running &&
                 (feedImg.hidden || !feedImg.src.includes('/api/result'))) {
        // restore a previously analyzed image (e.g. after a page reload)
        setFeed('/api/result?t=' + Date.now());
      }

      if (s.context) contextText.textContent = s.context;
      if (s.caption) {
        captionText.textContent = s.caption;
        captionBtn.disabled = false;
        captionBtn.textContent = 'Describe Scene';
      }
      if (s.caption_status === 'working') {
        captionBtn.disabled = true;
        captionBtn.textContent = 'Describing…';
      }
      renderDetections(s.detections || []);
      renderEvents(s.events || []);
    })
    .catch(() => { /* server not up yet */ });
}

function startFeedTimer() {
  stopFeedTimer();
  state.feedTimer = setInterval(() => {
    if (feedImg.hidden) return;
    feedImg.src = '/api/frame?t=' + Date.now();
  }, 160);
}

function stopFeedTimer() {
  if (state.feedTimer) {
    clearInterval(state.feedTimer);
    state.feedTimer = null;
  }
}

/* ---------- events ---------- */
btnLive.addEventListener('click', () => {
  contextText.textContent = 'Awaiting first frame…';
  captionText.textContent = 'Florence-2 scene description appears here.';
  startLive('webcam', null);
});

btnVideo.addEventListener('click', () => {
  const p = videoPath.value.trim();
  if (!p) { alert('Enter a path to a video file first.'); return; }
  contextText.textContent = 'Awaiting first frame…';
  captionText.textContent = 'Florence-2 scene description appears here.';
  startLive('video', p);
});

btnStop.addEventListener('click', () => {
  stopLive();
  stopFeedTimer();
});

btnImage.addEventListener('click', () => imageInput.click());
imageInput.addEventListener('change', () => {
  if (imageInput.files.length) {
    uploadImage(imageInput.files[0]);
    imageInput.value = '';
  }
});

captionBtn.addEventListener('click', async () => {
  captionBtn.disabled = true;
  captionBtn.textContent = 'Describing…';
  try {
    await api('/api/caption', { method: 'POST' });
  } catch (err) {
    alert(err.message);
    captionBtn.disabled = false;
    captionBtn.textContent = 'Describe Scene';
  }
});

/* ---------- init ---------- */
pollState();
state.pollTimer = setInterval(pollState, 700);
