// Thin client for the FlowHMR demo server (tools/web/server.py).
import { appError, localize, message, serverMessage } from "./i18n.js";
import { cameraAvailable, cameraStatusMessage } from './camera-messages.js';

function httpError(payload, status, statusText = "") {
  const fallback = payload?.error || message("server.http_status", { status, statusText });
  const code = payload?.error_code ?? payload?.code;
  let params = payload?.error_params;
  if (code === "body_reference_missing" && typeof params?.body === "string") {
    params = { ...params, body: message(`view.${params.body}`, {}, params.body) };
  }
  const i18n = serverMessage(code, params, fallback);
  return Object.assign(new Error(localize(i18n)), { i18n, status });
}

async function request(path, options = {}) {
  let res;
  try { res = await fetch(path, options); }
  catch (error) {
    if (error.name === "AbortError") throw error;
    throw appError("server.network_error");
  }
  if (!res.ok) {
    let body;
    try { body = await res.json(); } catch { /* not JSON */ }
    throw httpError(body, res.status, res.statusText);
  }
  return res;
}

const json = (path, options) => request(path, options).then((r) => r.json());
const postJson = (path, body, signal) => json(path, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body || {}), signal,
});

export const getInfo = () => json("/api/info", { cache: "no-store" });
export const getModelDownload = () => json("/api/models/download", { cache: "no-store" });
export const startModelDownload = (group) => postJson("/api/models/download", group ? { group } : {});
export const stopModelDownload = (id) => postJson("/api/models/download/stop", { id });
export const verifyModels = () => postJson("/api/models/verify");
export const getModelImport = () => json("/api/models/import", { cache: "no-store" });
export const startModelImport = (path, kind = "folder") => postJson("/api/models/import", { path, kind });
export const getRuntime = () => json("/api/runtime", { cache: "no-store" });
export const startRuntimeDownload = (version) => postJson("/api/runtime/download", { version });
export const stopRuntimeDownload = (id) => postJson("/api/runtime/download/stop", { id });
export const selectRuntime = (version) => postJson("/api/runtime/select", { version });
export function getJobs({ before, through } = {}) {
  const query = new URLSearchParams({ limit: "20" });
  if (before) query.set("before", before);
  if (through) query.set("through", through);
  return json(`/api/jobs?${query}`, { cache: "no-store" });
}
export const deleteJobs = (ids) => json("/api/jobs", {
  method: "DELETE",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(ids ? { ids } : {}),
});
export const getJob = (id) => json(`/api/jobs/${id}`);
export const getReducedKeyframes = (id, signal) => json(`/api/jobs/${id}/reduced-keyframes`, {
  signal, cache: "no-store",
});
export const reduceKeyframes = (id, params = {}) => postJson(`/api/jobs/${id}/reduced-keyframes`, params);
export const getMeta = (id, signal) => json(`/api/jobs/${id}/meta`, { signal });
export const getVertices = (id, signal, body = "neutral") => request(`/api/jobs/${id}/vertices?body=${encodeURIComponent(body)}`, { signal }).then((r) => r.arrayBuffer());
export const getFaces = (id, signal) => request(`/api/jobs/${id}/faces`, { signal }).then((r) => r.arrayBuffer());
export async function getInspection(id, signal) {
  const response = await request(`/api/jobs/${id}/skeleton`, { signal });
  const info = JSON.parse(response.headers.get("X-FlowHMR-Inspection"));
  return { ...info, joints: new Float32Array(await response.arrayBuffer()) };
}
export async function getCharacterMotion(id, signal) {
  const response = await request(`/api/jobs/${id}/pmx-motion`, { signal });
  const meta = JSON.parse(response.headers.get("X-FlowHMR-PMX-Motion"));
  const data = new Float32Array(await response.arrayBuffer());
  const xyz = 52 * 3;
  const jointsEnd = xyz * (meta.frames + 1);
  const rotationsEnd = jointsEnd + meta.frames * 52 * 4;
  const contactEnd = rotationsEnd + meta.frames * 4;
  if (!Number.isInteger(meta.frames) || meta.frames < 1 || !Number.isFinite(meta.floor)
      || data.length !== contactEnd + (meta.hasSoles ? meta.frames * 4 : 0) || meta.parents?.length !== 52) {
    throw appError("server.pmx_motion");
  }
  return { ...meta, rest: data.subarray(0, xyz), joints: data.subarray(xyz, jointsEnd),
    quaternions: data.subarray(jointsEnd, rotationsEnd), contacts: data.subarray(rotationsEnd, contactEnd),
    soles: meta.hasSoles ? data.subarray(contactEnd) : null };
}
export async function getStandingPose(id, samples, frames, hasNeck, signal) {
  const response = await request(`/api/jobs/${encodeURIComponent(id)}/standing-preview?neck=${Number(hasNeck)}`, {
    method: "POST", body: samples, signal,
  });
  const tracks = JSON.parse(response.headers.get("X-FlowHMR-Standing-Tracks"));
  const values = new Float32Array(await response.arrayBuffer());
  if (!Array.isArray(tracks) || tracks.some(i => !Number.isInteger(i) || i < 0 || i >= 10)
      || values.length !== frames * (1 + tracks.length * 4)) {
    throw appError("server.standing_pose_mapping");
  }
  return { tracks, values };
}
export function characterResourceUrl(ticket, texture) {
  const base = `/api/character-resource/${encodeURIComponent(ticket)}`;
  return texture == null ? base : `${base}?${new URLSearchParams({ texture })}`;
}
export async function getCharacterFile({ ticket, name }, signal) {
  const response = await request(characterResourceUrl(ticket), { signal, cache: "no-store" });
  return new File([await response.blob()], name);
}
export async function getCharacterTexture(ticket, texture, signal) {
  const response = await fetch(characterResourceUrl(ticket, texture), { signal, cache: "no-store", redirect: "error" });
  return response.ok ? new File([await response.blob()], texture.split(/[\\/]/).at(-1)) : null;
}
const characterActorsQuery = (actors) => new URLSearchParams(actors.map((actor) => ["actor", actor.id]));
export const getCharacterLibrary = (actors, signal) => json(`/api/character-library?${characterActorsQuery(actors)}`,
  { signal, cache: "no-store" });
export const saveLibraryCharacter = (ticket, name) => postJson("/api/character-library", { ticket, name });
export const lookupLibraryCharacter = (ticket, signal) => json("/api/character-library/lookup", {
  method:"POST", headers:{ "Content-Type":"application/json" }, body:JSON.stringify({ticket}), signal,
});
export const characterThumbnailUrl = (id) => `/api/character-library/${encodeURIComponent(id)}/thumbnail`;
export const saveCharacterThumbnail = (id, png) => json(characterThumbnailUrl(id), {
  method: "POST", headers: { "Content-Type": "image/png" }, body: png,
});
export const openLibraryCharacter = (id, signal) => json(`/api/character-library/${encodeURIComponent(id)}/open`,
  { method: "POST", signal });
export const deleteLibraryCharacter = (id, actors) => json(
  `/api/character-library/${encodeURIComponent(id)}?${characterActorsQuery(actors)}`, { method: "DELETE" });
export const saveActorCharacter = (actor, id, offsets, select, retargetPreset) => json(
  `/api/character-library/actors/${encodeURIComponent(actor.id)}`, {
    method: "PUT", headers: { "Content-Type": "application/json" }, keepalive: !select,
    body: JSON.stringify({ id, offsets, select, person: actor.number ?? null,
      retarget_preset: retargetPreset, remember: select }),
  });
export const saveRetargetPreset = (preset) => json("/api/character-library/retarget-presets", {
  method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(preset),
});
const retargetPresetsUrl = "/api/character-library/retarget-presets";
const builtinRetargetPresetUrl = (profile) => `${retargetPresetsUrl}/builtin/${encodeURIComponent(profile)}`;
export const deleteRetargetPreset = (id) => json(`${retargetPresetsUrl}/${encodeURIComponent(id)}`, { method:"DELETE" });
export const saveBuiltinRetargetPreset = (profile, preset) => json(builtinRetargetPresetUrl(profile), {
  method:"PUT", headers:{ "Content-Type":"application/json" }, body:JSON.stringify(preset),
});
export const resetBuiltinRetargetPreset = (profile) => json(builtinRetargetPresetUrl(profile), { method:"DELETE" });
export const retargetPresetThumbnailUrl = (id) => `${retargetPresetsUrl}/${encodeURIComponent(id)}/thumbnail`;
export const saveRetargetPresetThumbnail = (id, png) => json(retargetPresetThumbnailUrl(id), {
  method:"POST", headers:{ "Content-Type":"image/png" }, body:png,
});
export const selectPeople = (id, people, joinTracks = false) =>
  postJson(`/api/jobs/${id}/select`, { people, join_tracks: joinTracks });
export const selectPersonGroups = (id, groups, validateOnly = false) =>
  postJson(`/api/jobs/${id}/select`, { person_groups: groups, validate_only: validateOnly });
export const rerunJob = (id, params) => postJson(`/api/jobs/${id}/rerun`, params).then((res) => res.job_id);
export const cancelJob = (id) => postJson(`/api/jobs/${id}/cancel`);
export const prepareScene = (id) => postJson(`/api/jobs/${id}/scene`);
export const getCamera = (id, signal) => json(`/api/jobs/${id}/camera`, { signal, cache: 'no-store' });
export const cancelCamera = (id, signal) => postJson(`/api/jobs/${id}/camera/cancel`, {}, signal);
export const getCameraStatus = (id, signal) => json(`/api/jobs/${id}/camera/status`, { signal, cache: 'no-store' });
export const getCameraReport = (id) => json(`/api/jobs/${id}/camera/report`, { cache: 'no-store' });
export async function prepareCamera(id, signal, onProgress = () => {}, { force = false } = {}) {
  signal?.throwIfAborted();
  let status = await postJson(`/api/jobs/${id}/camera/prepare`, force ? { force } : {}, signal);
  while (true) {
    signal?.throwIfAborted();
    onProgress(status);
    window.dispatchEvent(new CustomEvent('flowhmr:cameraprogress', { detail: { id, ...status } }));
    if (force ? status.camera_state === 'ready' : cameraAvailable(status)) return status;
    if (['failed', 'cancelled'].includes(status.camera_state)) {
      const error=new Error(localize(cameraStatusMessage(status)));
      error.i18n = cameraStatusMessage(status);
      error.cause = status.error;
      error.cameraStatus = status;
      throw error;
    }
    await new Promise((resolve, reject) => {
      const abort = () => { clearTimeout(timer); reject(signal.reason); };
      const timer = setTimeout(() => { signal?.removeEventListener('abort', abort); resolve(); }, 700);
      signal?.addEventListener('abort', abort, { once: true });
    });
    status = await getCameraStatus(id, signal);
  }
}
export const exportCamera = (id, format, transform, signal) => request(`/api/jobs/${id}/camera/export`, {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
  body: JSON.stringify({ format, transform: transform ?? { scale: 1, translation: [0, 0, 0] } }),
}).then((response) => response.arrayBuffer());
export const getMotionDownload = (url, signal) => request(url, { signal }).then(async (response) => ({
  bytes: new Uint8Array(await response.arrayBuffer()), type: response.headers.get('Content-Type'),
  filename: downloadFilename(response, 'motion'),
}));
export const getBipPreview = (id, signal) => request(`/api/jobs/${id}/bip-preview`, { signal }).then(response => response.json());

function downloadFilename(response, fallback) {
  const header = response.headers.get('Content-Disposition') ?? '';
  const encoded = /filename\*=UTF-8''([^;]+)/i.exec(header)?.[1];
  if (encoded) {
    try { return decodeURIComponent(encoded); } catch { /* use the plain name */ }
  }
  return /filename="([^"]+)"|filename=([^;]+)/i.exec(header)?.slice(1).find(Boolean) ?? fallback;
}

export const videoUrl = (id, converted, annotated = false) => `/api/jobs/${id}/video?source=${annotated ? "annotated" : converted ? "preview" : "original"}`;
export const npzUrl = (id) => `/api/jobs/${id}/npz`;
export const fbxUrl = (id, withSkin, body = "neutral", people = [], firstPose = "none", profile = "flowhmr", sparse = false) => {
  const query = new URLSearchParams({ mesh: withSkin ? "1" : "0", body, first_pose: firstPose });
  if (profile !== "flowhmr") query.set("profile", profile);
  if (sparse) query.set("keyframes", "1");
  for (const person of people) query.append("person", String(person));
  return `/api/jobs/${id}/fbx?${query}`;
};
export const motionUrl = (id, format, people = [], sparse = false) => {
  const query = new URLSearchParams();
  if (sparse) query.set("keyframes", "1");
  for (const person of people) query.append("person", String(person));
  return `/api/jobs/${id}/${format}${query.size ? `?${query}` : ""}`;
};
export async function exportTargetFbx(id, people, profile, actor, { paths, samples, keyframeFrames, standingBones }, withSkin, signal) {
  const body = new FormData();
  if (actor.libraryId) body.append("character", actor.libraryId);
  else {
    if (!actor.asset.sourceFile) throw appError("retarget.export_failed");
    body.append("character_file", actor.asset.sourceFile);
  }
  body.append("tracks", new Blob([JSON.stringify(paths)], { type:"application/json" }));
  body.append("samples", new Blob([samples], { type:"application/octet-stream" }));
  if (keyframeFrames) body.append("keyframe_frames", JSON.stringify(keyframeFrames));
  const query = new URLSearchParams({ profile, mesh:withSkin ? "1" : "0" });
  if (standingBones) {
    query.set("standing_pose", "1");
    body.append("standing_bones", JSON.stringify(standingBones));
  }
  for (const person of people) query.append("person", String(person));
  const response = await request(`/api/jobs/${id}/target-fbx?${query}`, { method: "POST", body, signal });
  const filename = downloadFilename(response, `${profile}.fbx`);
  return { filename, blob: await response.blob() };
}
export const personThumbUrl = (id, i) => `/api/jobs/${id}/person/${i}.jpg`;
export const thumbnailUrl = (id) => `/api/jobs/${id}/thumbnail.jpg`;

/** Upload a video with per-job parameters. Resolves to the new job id. */
export function uploadVideo(file, params, onProgress) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("video", file);
    for (const [k, v] of Object.entries(params)) form.append(k, String(v));
    const xhr = new XMLHttpRequest();
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total);
    };
    xhr.onload = () => {
      let res = {};
      try { res = JSON.parse(xhr.responseText); } catch { /* noop */ }
      if (xhr.status === 200 && res.job_id) resolve(res.job_id);
      else reject(httpError(res, xhr.status));
    };
    xhr.onerror = () => reject(appError("source.upload_network"));
    xhr.open("POST", "/api/upload");
    xhr.send(form);
  });
}
