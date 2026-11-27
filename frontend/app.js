const CATEGORY_META = {
  o_ga_o_voi: { label: "Ổ gà / Ổ voi", color: "#f97316" },
  bien_bao: { label: "Biển báo", color: "#eab308" },
  tai_nan: { label: "Tai nạn", color: "#ef4444" },
  nha_cong_trinh: { label: "Nhà / Công trình", color: "#3b82f6" },
  khac: { label: "Khác", color: "#a855f7" },
};

const SEVERITY_LABEL = {
  high: "Mức cao",
  medium: "Trung bình",
  low: "Mức thấp",
};

const REVIEW_LABEL = {
  pending: "Chờ duyệt",
  verified: "Đã xác nhận",
  dismissed: "Báo giả",
};

const VIEW_ORIENTATION = {
  road: { yaw: 0, pitch: -30 },
  front: { yaw: 0, pitch: 2 },
  left: { yaw: -65, pitch: 3 },
  right: { yaw: 65, pitch: 3 },
};

const state = {
  runs: [],
  activeRunId: null,
  activeRun: null,
  events: [],
  allRunEvents: [],
  activeCategory: "all",
  selectedEventId: null,
  activeTab: "slider",
  panoMode: "after",
  panoViewer: null,
  sliderRatio: 0.5,
  activeJobId: null,
  pollTimer: null,
};

const map = L.map("map").setView([10.7769, 106.7009], 16);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap",
  maxZoom: 19,
}).addTo(map);

const routeLayer = L.layerGroup().addTo(map);
const markerLayer = L.layerGroup().addTo(map);
const markersById = {};

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function renderCategoryPills() {
  const container = document.getElementById("categoryPills");
  const counts = { all: state.allRunEvents.length };
  for (const key of Object.keys(CATEGORY_META)) counts[key] = 0;
  for (const ev of state.allRunEvents) {
    counts[ev.category] = (counts[ev.category] || 0) + 1;
  }

  const pills = [
    `<button class="cat-pill ${state.activeCategory === "all" ? "active" : ""}" data-cat="all">
      Tất cả (${counts.all})
    </button>`,
  ];
  for (const [key, meta] of Object.entries(CATEGORY_META)) {
    pills.push(
      `<button class="cat-pill ${state.activeCategory === key ? "active" : ""}" data-cat="${key}">
        <span class="cat-dot" style="background:${meta.color}"></span>
        ${meta.label} (${counts[key] || 0})
      </button>`
    );
  }
  container.innerHTML = pills.join("");
  container.querySelectorAll(".cat-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activeCategory = btn.dataset.cat;
      renderCategoryPills();
      loadFilteredEvents();
    });
  });
}

function drawRouteAndMarkers() {
  routeLayer.clearLayers();
  markerLayer.clearLayers();
  for (const k of Object.keys(markersById)) delete markersById[k];

  if (state.activeRun) {
    const basePts = (state.activeRun.baseline_route || []).map((p) => [p.lat, p.lon]);
    const currPts = (state.activeRun.current_route || []).map((p) => [p.lat, p.lon]);
    if (basePts.length > 1) {
      L.polyline(basePts, { color: "#94a3b8", weight: 3, dashArray: "6 6", opacity: 0.7 }).addTo(routeLayer);
    }
    if (currPts.length > 1) {
      const line = L.polyline(currPts, { color: "#38bdf8", weight: 4, opacity: 0.9 }).addTo(routeLayer);
      map.fitBounds(line.getBounds(), { padding: [26, 26] });
    }
  }

  for (const ev of state.events) {
    const meta = CATEGORY_META[ev.category] || CATEGORY_META.khac;
    const isSelected = ev.event_id === state.selectedEventId;
    const marker = L.circleMarker([ev.lat, ev.lon], {
      radius: isSelected ? 10 : 7,
      color: isSelected ? "#ffffff" : meta.color,
      weight: isSelected ? 3 : 2,
      fillColor: meta.color,
      fillOpacity: ev.review_status === "dismissed" ? 0.3 : 0.9,
    });
    marker.bindTooltip(`${meta.label}: ${ev.title_vi}`);
    marker.on("click", () => selectEvent(ev.event_id));
    marker.addTo(markerLayer);
    markersById[ev.event_id] = marker;
  }
}

function renderEventList() {
  const list = document.getElementById("eventList");
  document.getElementById("eventCount").textContent = String(state.events.length);

  if (!state.events.length) {
    list.innerHTML = `<div class="empty-detail" style="padding:20px;">Không có sự kiện nào khớp bộ lọc.</div>`;
    return;
  }

  list.innerHTML = state.events
    .map((ev) => {
      const meta = CATEGORY_META[ev.category] || CATEGORY_META.khac;
      const active = ev.event_id === state.selectedEventId ? "active" : "";
      return `
        <div class="event-item ${active}" data-id="${ev.event_id}">
          <div class="event-item-top">
            <span class="pill" style="background:${meta.color}28;color:${meta.color};border:1px solid ${meta.color}66">
              ${meta.label}
            </span>
            <span class="pill sev-${ev.severity}">${SEVERITY_LABEL[ev.severity] || ev.severity}</span>
          </div>
          <div class="event-item-title">${ev.title_vi}</div>
          <div class="event-item-meta">
            <span>${ev.view_label_vi} · ${ev.dist_m.toFixed(1)} m</span>
            <span>${REVIEW_LABEL[ev.review_status] || ev.review_status}</span>
          </div>
        </div>
      `;
    })
    .join("");

  list.querySelectorAll(".event-item").forEach((el) => {
    el.addEventListener("click", () => selectEvent(el.dataset.id));
  });
}

function updateBboxOverlay(ev) {
  const box = document.getElementById("bboxOverlay");
  const show = document.getElementById("toggleBbox").checked;
  if (!show || !ev || !ev.bbox_xywh || !ev.image_size) {
    box.classList.add("hidden");
    return;
  }
  const [x, y, w, h] = ev.bbox_xywh;
  const [imgW, imgH] = ev.image_size;
  box.style.left = `${(x / imgW) * 100}%`;
  box.style.top = `${(y / imgH) * 100}%`;
  box.style.width = `${(w / imgW) * 100}%`;
  box.style.height = `${(h / imgH) * 100}%`;
  box.classList.remove("hidden");
}

function updateSliderClip(ratio) {
  state.sliderRatio = Math.max(0.02, Math.min(0.98, ratio));
  const pct = state.sliderRatio * 100;
  document.getElementById("beforeClip").style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  document.getElementById("sliderHandle").style.left = `${pct}%`;
}

function mountPannellum(ev) {
  const container = document.getElementById("panoViewer");
  if (state.panoViewer) {
    try {
      state.panoViewer.destroy();
    } catch (_) {}
    state.panoViewer = null;
  }
  const panoUrl = state.panoMode === "before" ? ev.pano_before_url : ev.pano_after_url;
  const orient = VIEW_ORIENTATION[ev.view_name] || { yaw: 0, pitch: 0 };
  state.panoViewer = pannellum.viewer(container, {
    type: "equirectangular",
    panorama: panoUrl,
    autoLoad: true,
    yaw: orient.yaw,
    pitch: orient.pitch,
    hfov: 95,
    showZoomCtrl: true,
  });

  document.getElementById("btnPanoAfter").className =
    state.panoMode === "after" ? "btn btn-primary btn-sm" : "btn btn-muted btn-sm";
  document.getElementById("btnPanoBefore").className =
    state.panoMode === "before" ? "btn btn-primary btn-sm" : "btn btn-muted btn-sm";
}

function selectEvent(eventId) {
  state.selectedEventId = eventId;
  const ev = state.events.find((item) => item.event_id === eventId);
  renderEventList();
  drawRouteAndMarkers();

  const empty = document.getElementById("emptyDetail");
  const panel = document.getElementById("detailPanel");
  if (!ev) {
    empty.classList.remove("hidden");
    panel.classList.add("hidden");
    return;
  }

  empty.classList.add("hidden");
  panel.classList.remove("hidden");

  const meta = CATEGORY_META[ev.category] || CATEGORY_META.khac;
  const catEl = document.getElementById("detailCategory");
  catEl.textContent = meta.label;
  catEl.style.background = `${meta.color}28`;
  catEl.style.color = meta.color;
  catEl.style.border = `1px solid ${meta.color}66`;

  const sevEl = document.getElementById("detailSeverity");
  sevEl.textContent = SEVERITY_LABEL[ev.severity] || ev.severity;
  sevEl.className = `pill sev-${ev.severity}`;

  document.getElementById("detailView").textContent = ev.view_label_vi;
  document.getElementById("detailVerifier").textContent = `Nguồn: ${ev.verified_by}`;
  document.getElementById("detailTitle").textContent = ev.title_vi;
  document.getElementById("detailDesc").textContent = ev.description_vi;
  document.getElementById("detailMeta").textContent =
    `GPS: ${ev.lat.toFixed(6)}, ${ev.lon.toFixed(6)} · Quãng đường: ${ev.dist_m.toFixed(1)} m · Độ tin cậy: ${Math.round(ev.confidence * 100)}%`;

  document.querySelectorAll(".review-actions .btn").forEach((btn) => {
    btn.classList.toggle("selected", btn.dataset.status === ev.review_status);
  });

  document.getElementById("imgBefore").src = ev.before_url;
  document.getElementById("imgAfter").src = ev.after_url;
  document.getElementById("triBefore").src = ev.before_url;
  document.getElementById("triAfter").src = ev.after_url;
  document.getElementById("triDiff").src = ev.diff_url;

  updateBboxOverlay(ev);
  updateSliderClip(state.sliderRatio);

  if (state.activeTab === "pano") {
    mountPannellum(ev);
  }
}

async function loadFilteredEvents() {
  if (!state.activeRunId) return;
  const severity = document.getElementById("severityFilter").value;
  const status = document.getElementById("statusFilter").value;
  const qs = new URLSearchParams({
    run_id: state.activeRunId,
    category: state.activeCategory,
    severity,
    review_status: status,
  });
  const data = await apiJson(`/api/events?${qs.toString()}`);
  state.events = data.events;
  if (!state.events.some((e) => e.event_id === state.selectedEventId)) {
    state.selectedEventId = state.events[0]?.event_id || null;
  }
  renderEventList();
  drawRouteAndMarkers();
  selectEvent(state.selectedEventId);
}

async function loadRun(runId) {
  state.activeRunId = runId;
  state.activeRun = await apiJson(`/api/runs/${encodeURIComponent(runId)}`);
  const allData = await apiJson(`/api/events?run_id=${encodeURIComponent(runId)}`);
  state.allRunEvents = allData.events;
  state.activeCategory = "all";
  renderCategoryPills();
  await loadFilteredEvents();
}

async function refreshRunsList(preferRunId = null) {
  const runsData = await apiJson("/api/runs");
  state.runs = runsData.runs;
  const runSelect = document.getElementById("runSelect");

  if (!state.runs.length) {
    runSelect.innerHTML = `<option value="">Chưa có dữ liệu</option>`;
    state.activeRunId = null;
    state.events = [];
    state.allRunEvents = [];
    renderCategoryPills();
    renderEventList();
    drawRouteAndMarkers();
    selectEvent(null);
    return;
  }

  runSelect.innerHTML = state.runs
    .map((r) => `<option value="${r.run_id}">${r.run_name} (${r.event_count} điểm)</option>`)
    .join("");
  const target = preferRunId && state.runs.some((r) => r.run_id === preferRunId) ? preferRunId : state.runs[0].run_id;
  runSelect.value = target;
  await loadRun(target);
}

function openUploadModal(showProgressOnly = false) {
  document.getElementById("uploadModal").classList.remove("hidden");
  document.getElementById("uploadError").classList.add("hidden");
  document.getElementById("uploadForm").classList.toggle("hidden", showProgressOnly);
  document.getElementById("jobProgressBox").classList.toggle("hidden", !showProgressOnly);
}

function closeUploadModal() {
  document.getElementById("uploadModal").classList.add("hidden");
}

function renderJobProgress(job) {
  document.getElementById("jobStageLabel").textContent = job.stage_label || job.status;
  document.getElementById("jobPctLabel").textContent = `${job.progress_pct}%`;
  document.getElementById("jobProgressFill").style.width = `${job.progress_pct}%`;
  document.getElementById("jobLogBox").textContent = job.log_tail || "";
  const logBox = document.getElementById("jobLogBox");
  logBox.scrollTop = logBox.scrollHeight;

  document.querySelectorAll(".st-chip").forEach((chip) => {
    const st = Number(chip.dataset.stage);
    chip.classList.toggle("done", job.status === "completed" || st < job.current_stage);
    chip.classList.toggle("active", job.status === "running" && st === job.current_stage);
  });

  const pill = document.getElementById("activeJobPill");
  if (job.status === "queued" || job.status === "running") {
    pill.textContent = `⏳ ${job.stage_label} (${job.progress_pct}%)`;
    pill.classList.remove("hidden");
  } else {
    pill.classList.add("hidden");
  }
}

function startJobPolling(jobId) {
  state.activeJobId = jobId;
  if (state.pollTimer) clearInterval(state.pollTimer);

  const poll = async () => {
    try {
      const data = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      const job = data.job;
      renderJobProgress(job);
      if (job.status === "completed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        await refreshRunsList(job.run_id);
        setTimeout(() => closeUploadModal(), 900);
      } else if (job.status === "failed") {
        clearInterval(state.pollTimer);
        state.pollTimer = null;
        document.getElementById("jobStageLabel").textContent = `Lỗi: ${job.error_message}`;
      }
    } catch (err) {
      console.error(err);
    }
  };
  poll();
  state.pollTimer = setInterval(poll, 1500);
}

async function init() {
  const health = await apiJson("/api/health");
  const badge = document.getElementById("healthBadge");
  if (health.gemini_configured) {
    badge.textContent = "Gemini VLM: Sẵn sàng";
    badge.className = "badge badge-ok";
  } else {
    badge.textContent = "Chế độ Local Heuristic (Chưa có GEMINI_API_KEY)";
    badge.className = "badge badge-warn";
  }

  const runSelect = document.getElementById("runSelect");
  runSelect.addEventListener("change", () => loadRun(runSelect.value));
  await refreshRunsList();

  // Resume tracking any active background job after page reload
  try {
    const jobsData = await apiJson("/api/jobs");
    const active = (jobsData.jobs || []).find((j) => j.status === "queued" || j.status === "running");
    if (active) {
      renderJobProgress(active);
      startJobPolling(active.job_id);
    }
  } catch (_) {}
}

// Slider pointer drag events
const sliderBox = document.getElementById("sliderBox");
let dragging = false;
function handlePointer(clientX) {
  const rect = sliderBox.getBoundingClientRect();
  updateSliderClip((clientX - rect.left) / rect.width);
}
sliderBox.addEventListener("pointerdown", (e) => {
  dragging = true;
  handlePointer(e.clientX);
});
window.addEventListener("pointermove", (e) => {
  if (dragging) handlePointer(e.clientX);
});
window.addEventListener("pointerup", () => {
  dragging = false;
});

document.getElementById("toggleBbox").addEventListener("change", () => {
  const ev = state.events.find((e) => e.event_id === state.selectedEventId);
  updateBboxOverlay(ev);
});

document.getElementById("severityFilter").addEventListener("change", loadFilteredEvents);
document.getElementById("statusFilter").addEventListener("change", loadFilteredEvents);

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.activeTab = btn.dataset.tab;
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
    document.getElementById("tabSlider").classList.toggle("active", state.activeTab === "slider");
    document.getElementById("tabTriptych").classList.toggle("active", state.activeTab === "triptych");
    document.getElementById("tabPano").classList.toggle("active", state.activeTab === "pano");
    if (state.activeTab === "pano") {
      const ev = state.events.find((e) => e.event_id === state.selectedEventId);
      if (ev) mountPannellum(ev);
    }
  });
});

document.getElementById("btnPanoAfter").addEventListener("click", () => {
  state.panoMode = "after";
  const ev = state.events.find((e) => e.event_id === state.selectedEventId);
  if (ev) mountPannellum(ev);
});

document.getElementById("btnPanoBefore").addEventListener("click", () => {
  state.panoMode = "before";
  const ev = state.events.find((e) => e.event_id === state.selectedEventId);
  if (ev) mountPannellum(ev);
});

document.querySelectorAll(".review-actions .btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    if (!state.selectedEventId) return;
    const status = btn.dataset.status;
    await apiJson(`/api/events/${encodeURIComponent(state.selectedEventId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review_status: status }),
    });
    const allEv = state.allRunEvents.find((e) => e.event_id === state.selectedEventId);
    if (allEv) allEv.review_status = status;
    await loadFilteredEvents();
  });
});

document.getElementById("btnOpenUpload").addEventListener("click", () => {
  openUploadModal(false);
});

document.getElementById("activeJobPill").addEventListener("click", () => {
  openUploadModal(true);
});

document.getElementById("btnCloseUpload").addEventListener("click", closeUploadModal);
document.querySelector(".modal-backdrop").addEventListener("click", closeUploadModal);

document.getElementById("btnDeleteRun").addEventListener("click", async () => {
  if (!state.activeRunId) return;
  if (!confirm("Bạn có chắc muốn xóa chuyến kiểm tra đang chọn không?")) return;
  await apiJson(`/api/runs/${encodeURIComponent(state.activeRunId)}`, { method: "DELETE" });
  await refreshRunsList();
});

document.getElementById("uploadForm").addEventListener("submit", (e) => {
  e.preventDefault();
  const form = e.target;
  const errBox = document.getElementById("uploadError");
  errBox.classList.add("hidden");

  const fd = new FormData();
  fd.append("run_name", document.getElementById("inputRunName").value);
  fd.append("baseline_video", document.getElementById("baselineVideo").files[0]);
  fd.append("current_video", document.getElementById("currentVideo").files[0]);
  const bGps = document.getElementById("baselineGps").files[0];
  const cGps = document.getElementById("currentGps").files[0];
  if (bGps) fd.append("baseline_gps", bGps);
  if (cGps) fd.append("current_gps", cGps);
  fd.append("step_m", document.getElementById("inputStepM").value);
  fd.append("use_local_ai", document.getElementById("chkLocalAi").checked ? "true" : "false");
  fd.append("use_vlm", document.getElementById("chkVlm").checked ? "true" : "false");
  const apiKey = document.getElementById("inputApiKey").value.trim();
  if (apiKey) fd.append("gemini_api_key", apiKey);

  openUploadModal(true);
  document.getElementById("jobStageLabel").textContent = "Đang tải video lên server...";
  document.getElementById("jobPctLabel").textContent = "0%";
  document.getElementById("jobProgressFill").style.width = "0%";
  document.getElementById("jobLogBox").textContent = "Đang truyền file...";

  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/runs/upload");
  xhr.upload.onprogress = (ev) => {
    if (ev.lengthComputable) {
      const pct = Math.round((ev.loaded / ev.total) * 100);
      document.getElementById("jobStageLabel").textContent = `Đang tải file lên server (${pct}%)...`;
      document.getElementById("jobPctLabel").textContent = `${pct}%`;
      document.getElementById("jobProgressFill").style.width = `${pct}%`;
    }
  };
  xhr.onload = () => {
    if (xhr.status >= 200 && xhr.status < 300) {
      const res = JSON.parse(xhr.responseText);
      form.reset();
      startJobPolling(res.job_id);
    } else {
      let msg = xhr.responseText;
      try {
        msg = JSON.parse(xhr.responseText).detail || msg;
      } catch (_) {}
      openUploadModal(false);
      errBox.textContent = `Upload lỗi: ${msg}`;
      errBox.classList.remove("hidden");
    }
  };
  xhr.onerror = () => {
    openUploadModal(false);
    errBox.textContent = "Mất kết nối khi đang tải file lên server.";
    errBox.classList.remove("hidden");
  };
  xhr.send(fd);
});

init().catch((err) => {
  console.error(err);
  document.getElementById("healthBadge").textContent = "Lỗi kết nối Backend";
});
