// Target-rig keyframe reduction. All selections are made after retargeting.
// The lower-body/root chain shares keys and is checked in world space so
// independently thinned knee/ankle curves cannot make a planted foot shake.

export const TARGET_KEYFRAME_DEFAULTS = Object.freeze({
  lower_body_tol_deg: 1.2,
  contact_lower_tol_deg: 0.9,
  torso_tol_deg: 1.2,
  arm_tol_deg: 2.0,
  hand_tol_deg: 4.0,
  root_tol_m: 0.008,
  preserve_snap: true,
  max_iters: 64,
});

const LEG_JOINTS = [0, 1, 2, 4, 5, 7, 8, 10, 11];
const ARM_JOINTS = [13, 14, 16, 17, 18, 19, 20, 21];
const TORSO_JOINTS = [0, 3, 6, 9, 12, 15];
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function groupForJoint(joint) {
  if (joint >= 22) return "hand";
  if (ARM_JOINTS.includes(joint)) return "arm";
  if (LEG_JOINTS.includes(joint)) return "lower";
  return "torso";
}

export function targetGroupForJoint(joint) {
  return groupForJoint(joint);
}

function quatAngle(a, b) {
  let d = 0;
  for (let i = 0; i < 4; i++) d += a[i] * b[i];
  return 2 * Math.acos(clamp(Math.abs(d), 0, 1)) * 180 / Math.PI;
}

function slerpComponents(a, b, t) {
  let cos = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = cos < 0 ? -1 : 1;
  cos = clamp(Math.abs(cos), 0, 1);
  let sa = 1 - t, sb = t * sign;
  if (cos < 0.9995) {
    const theta = Math.acos(cos), sin = Math.sin(theta);
    sa = Math.sin((1 - t) * theta) / sin;
    sb = Math.sin(t * theta) * sign / sin;
  }
  return [a[0] * sa + b[0] * sb, a[1] * sa + b[1] * sb,
    a[2] * sa + b[2] * sb, a[3] * sa + b[3] * sb];
}

function keyBracket(keys, frame) {
  if (frame <= keys[0]) return [keys[0], keys[0], 0];
  if (frame >= keys[keys.length - 1]) return [keys[keys.length - 1], keys[keys.length - 1], 0];
  let lo = 0, hi = keys.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (keys[mid] <= frame) lo = mid;
    else hi = mid;
  }
  const a = keys[lo], b = keys[hi];
  return [a, b, (frame - a) / (b - a)];
}

function localAt(data, index, keys, frame) {
  const [a, b, t] = keyBracket(keys, frame);
  const p = data.positions[index], q = data.rotations[index], s = data.scales?.[index];
  const pa = a * 3, pb = b * 3;
  const position = [p[pa] + (p[pb] - p[pa]) * t,
    p[pa + 1] + (p[pb + 1] - p[pa + 1]) * t,
    p[pa + 2] + (p[pb + 2] - p[pa + 2]) * t];
  const rotation = slerpComponents(q.subarray(a * 4, a * 4 + 4), q.subarray(b * 4, b * 4 + 4), t);
  const scale = s ? [s[pa] + (s[pb] - s[pa]) * t,
    s[pa + 1] + (s[pb + 1] - s[pa + 1]) * t,
    s[pa + 2] + (s[pb + 2] - s[pa + 2]) * t] : null;
  return { position, rotation, scale };
}

export function writeTargetLocalAt(node, data, index, keys, frame) {
  const { position, rotation, scale } = localAt(data, index, keys, frame);
  node.position.set(position[0], position[1], position[2]);
  node.quaternion.set(rotation[0], rotation[1], rotation[2], rotation[3]);
  if (scale) node.scale.set(scale[0], scale[1], scale[2]);
  if (!node.matrixAutoUpdate) node.updateMatrix();
}

function isConstantTrack(rotations, positions, frames, scales = null) {
  for (let f = 1; f < frames; f++) {
    if (quatAngle(rotations.subarray(0, 4), rotations.subarray(f * 4, f * 4 + 4)) > 1e-4) return false;
    const a = f * 3;
    if (Math.hypot(positions[a] - positions[0], positions[a + 1] - positions[1],
      positions[a + 2] - positions[2]) > 1e-7) return false;
    if (scales && Math.hypot(scales[a] - scales[0], scales[a + 1] - scales[1],
      scales[a + 2] - scales[2]) > 1e-7) return false;
  }
  return true;
}

export function reduceQuatPositionTrack(rotations, positions, frameCount, {
  rotationTolDeg = 2.0, positionTol = 0.01, maxIters = 96, anchors = [], scales = null, scaleTol = 1e-4,
} = {}) {
  if (frameCount < 1) return [];
  if (isConstantTrack(rotations, positions, frameCount, scales)) return [0];
  if (frameCount <= 2) return [0, frameCount - 1];
  const keys = [...new Set([0, frameCount - 1, ...anchors.filter((f) => f > 0 && f < frameCount - 1)])]
    .sort((a, b) => a - b);
  const tolerance = Math.max(rotationTolDeg, 1e-6);
  const posTol = Math.max(positionTol, 1e-9);
  let worst = 0;
  for (let iter = 0; iter < maxIters; iter++) {
    worst = 0;
    const additions = [];
    for (let k = 0; k + 1 < keys.length; k++) {
      const a = keys[k], b = keys[k + 1];
      if (b - a <= 1) continue;
      let localWorst = 0, localFrame = -1;
      for (let f = a + 1; f < b; f++) {
        const t = (f - a) / (b - a);
        const qm = slerpComponents(rotations.subarray(a * 4, a * 4 + 4),
          rotations.subarray(b * 4, b * 4 + 4), t);
        const r = quatAngle(rotations.subarray(f * 4, f * 4 + 4), qm) / tolerance;
        const px = positions[f * 3] - (positions[a * 3] * (1 - t) + positions[b * 3] * t);
        const py = positions[f * 3 + 1] - (positions[a * 3 + 1] * (1 - t) + positions[b * 3 + 1] * t);
        const pz = positions[f * 3 + 2] - (positions[a * 3 + 2] * (1 - t) + positions[b * 3 + 2] * t);
        let ratio = Math.max(r, Math.hypot(px, py, pz) / posTol);
        if (scales) {
          const sx = scales[f * 3] - (scales[a * 3] * (1 - t) + scales[b * 3] * t);
          const sy = scales[f * 3 + 1] - (scales[a * 3 + 1] * (1 - t) + scales[b * 3 + 1] * t);
          const sz = scales[f * 3 + 2] - (scales[a * 3 + 2] * (1 - t) + scales[b * 3 + 2] * t);
          ratio = Math.max(ratio, Math.hypot(sx, sy, sz) / Math.max(scaleTol, 1e-9));
        }
        if (ratio > localWorst) { localWorst = ratio; localFrame = f; }
      }
      if (localWorst > worst) worst = localWorst;
      if (localWorst > 1 && localFrame > a) additions.push(localFrame);
    }
    if (worst <= 1 || !additions.length) break;
    for (const frame of additions) if (!keys.includes(frame)) keys.push(frame);
    keys.sort((a, b) => a - b);
  }
  if (worst > 1) return Array.from({ length: frameCount }, (_, i) => i);
  return keys;
}

export function detectTargetSnapAnchors(rotations, frames, fps = 30) {
  const anchors = [];
  if (frames < 4) return anchors;
  for (let t = 1; t < frames - 1; t++) {
    const before = quatAngle(rotations.subarray((t - 1) * 4, (t - 1) * 4 + 4),
      rotations.subarray(t * 4, t * 4 + 4)) * fps;
    const after = quatAngle(rotations.subarray(t * 4, t * 4 + 4),
      rotations.subarray((t + 1) * 4, (t + 1) * 4 + 4)) * fps;
    if (before >= 180 && after <= 45) anchors.push(t, t + 1);
  }
  return anchors;
}

export function targetContactMask(contacts, frames) {
  const mask = new Uint8Array(frames);
  if (!contacts || contacts.length < frames * 4) return mask;
  for (let f = 0; f < frames; f++) {
    let value = 0;
    for (let i = 0; i < 4; i++) value = Math.max(value, contacts[f * 4 + i]);
    mask[f] = value > 0.75 ? 1 : 0;
  }
  return mask;
}

function contactAnchors(mask, preserve) {
  if (!preserve) return [];
  const anchors = [];
  for (let f = 1; f + 1 < mask.length; f++) {
    if (mask[f] !== mask[f - 1] || mask[f] !== mask[f + 1]) anchors.push(f);
  }
  return anchors;
}

export function buildTargetNodeGroups(data) {
  const { parents, sourceNodes, rootBoneNode = 0 } = data;
  const groups = new Array(parents.length).fill(null);
  const lower = new Set([0, rootBoneNode]);
  const addWithAncestors = (index) => {
    for (let i = index; i >= 0 && !lower.has(i); i = parents[i]) lower.add(i);
    if (index >= 0) lower.add(index);
  };
  for (const joint of LEG_JOINTS) addWithAncestors(sourceNodes[joint]);
  addWithAncestors(rootBoneNode);
  for (const i of lower) groups[i] = "lower";
  for (let joint = 0; joint < sourceNodes.length; joint++) {
    const index = sourceNodes[joint];
    if (index >= 0 && !groups[index]) groups[index] = groupForJoint(joint);
  }
  for (let i = 0; i < groups.length; i++) {
    if (groups[i]) continue;
    for (let p = parents[i]; p >= 0; p = parents[p]) {
      if (groups[p]) { groups[i] = groups[p]; break; }
    }
    if (!groups[i]) groups[i] = "torso";
  }
  return { groups, lower: [...lower].sort((a, b) => a - b) };
}

function reduceLowerChain(data, indices, params, contacts) {
  const frames = data.frames;
  const anchors = [...contactAnchors(contacts, params.preserve_snap)];
  if (params.preserve_snap) {
    for (const i of indices) anchors.push(...detectTargetSnapAnchors(data.rotations[i], frames, data.fps ?? 30));
  }
  const keys = [...new Set([0, frames - 1, ...anchors])].sort((a, b) => a - b);
  const rootTol = Math.max(params.root_tol_m, 1e-6);
  const lowerTol = Math.max(params.lower_body_tol_deg, 1e-6);
  const contactTol = Math.min(rootTol, Math.max(0.001, params.contact_lower_tol_deg * Math.PI / 180));
  let worst = 0;
  for (let iter = 0; iter < params.max_iters; iter++) {
    worst = 0;
    const additions = [];
    for (let k = 0; k + 1 < keys.length; k++) {
      const a = keys[k], b = keys[k + 1];
      if (b - a <= 1) continue;
      let segmentWorst = 0, segmentFrame = -1;
      for (let f = a + 1; f < b; f++) {
        const t = (f - a) / (b - a);
        let frameWorst = 0;
        for (const i of indices) {
          const q = slerpComponents(data.rotations[i].subarray(a * 4, a * 4 + 4),
            data.rotations[i].subarray(b * 4, b * 4 + 4), t);
          let ratio = quatAngle(data.rotations[i].subarray(f * 4, f * 4 + 4), q) /
            Math.max(contacts[f] ? params.contact_lower_tol_deg : lowerTol, 1e-6);
          const p = data.positions[i], pa = a * 3, pb = b * 3, pf = f * 3;
          const localError = Math.hypot(p[pf] - (p[pa] * (1 - t) + p[pb] * t),
            p[pf + 1] - (p[pa + 1] * (1 - t) + p[pb + 1] * t),
            p[pf + 2] - (p[pa + 2] * (1 - t) + p[pb + 2] * t));
          ratio = Math.max(ratio, localError * data.positionScales[i] / rootTol);
          if (data.scales) {
            const s = data.scales[i];
            const scaleError = Math.hypot(s[pf] - (s[pa] * (1 - t) + s[pb] * t),
              s[pf + 1] - (s[pa + 1] * (1 - t) + s[pb + 1] * t),
              s[pf + 2] - (s[pa + 2] * (1 - t) + s[pb + 2] * t));
            ratio = Math.max(ratio, scaleError / 1e-4);
          }
          const w = data.worldPositions[i];
          const worldError = Math.hypot(w[pf] - (w[pa] * (1 - t) + w[pb] * t),
            w[pf + 1] - (w[pa + 1] * (1 - t) + w[pb + 1] * t),
            w[pf + 2] - (w[pa + 2] * (1 - t) + w[pb + 2] * t));
          ratio = Math.max(ratio, worldError / (contacts[f] ? contactTol : rootTol));
          frameWorst = Math.max(frameWorst, ratio);
        }
        if (frameWorst > segmentWorst) { segmentWorst = frameWorst; segmentFrame = f; }
      }
      if (segmentWorst > worst) worst = segmentWorst;
      if (segmentWorst > 1 && segmentFrame > a) additions.push(segmentFrame);
    }
    if (worst <= 1 || !additions.length) break;
    for (const frame of additions) if (!keys.includes(frame)) keys.push(frame);
    keys.sort((a, b) => a - b);
  }
  if (worst > 1) return Array.from({ length: frames }, (_, i) => i);
  return keys;
}

async function refineLowerWorld(data, indices, keys, params, contacts, isCurrent, onProgress) {
  const feet = [...new Set([7, 8, 10, 11].map((j) => data.sourceNodes[j]).filter((i) => i >= 0))];
  if (!feet.length) return { keys, maxFootErrorM: 0, p95FootErrorM: 0 };
  const rootTol = Math.max(params.root_tol_m, 1e-6);
  const contactTol = Math.min(rootTol * 0.5, Math.max(0.001, params.contact_lower_tol_deg * Math.PI / 180));
  const errors = new Float64Array(data.frames);
  let worst = 0, worstFrame = -1;
  for (let iter = 0; iter < params.max_iters; iter++) {
    worst = 0; worstFrame = -1;
    let since = performance.now();
    for (let f = 0; f < data.frames; f++) {
      for (const i of indices) writeTargetLocalAt(data.sampleNodes[i], data, i, keys, f);
      data.sampleRoot.updateMatrixWorld(true);
      let frameError = 0;
      for (const i of feet) {
        const actual = data.sampleNodes[i].getWorldPosition(data.tempVector);
        const p = data.worldPositions[i], at = f * 3;
        frameError = Math.max(frameError, Math.hypot(actual.x - p[at], actual.y - p[at + 1], actual.z - p[at + 2]));
      }
      errors[f] = frameError;
      const ratio = frameError / (contacts[f] ? contactTol : rootTol);
      if (ratio > worst) { worst = ratio; worstFrame = f; }
      if (performance.now() - since > 24) {
        onProgress?.(0.82 + 0.16 * ((iter + f / data.frames) / params.max_iters));
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (!isCurrent()) throw new DOMException("Target reduction superseded", "AbortError");
        since = performance.now();
      }
    }
    if (worst <= 1 || worstFrame < 0 || keys.includes(worstFrame)) break;
    keys.push(worstFrame);
    keys.sort((a, b) => a - b);
  }
  const sorted = Array.from(errors).sort((a, b) => a - b);
  return { keys, maxFootErrorM: errors[worstFrame] || 0,
    p95FootErrorM: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] || 0,
    maxFootToleranceM: worst > 1 ? (contacts[worstFrame] ? contactTol : rootTol) : null };
}

function toleranceForGroup(group, params) {
  return group === "hand" ? params.hand_tol_deg : group === "arm" ? params.arm_tol_deg
    : group === "lower" ? params.lower_body_tol_deg : params.torso_tol_deg;
}

export async function reduceTargetMotion(data, params, { isCurrent = () => true, onProgress } = {}) {
  const { groups, lower } = buildTargetNodeGroups(data);
  const contacts = targetContactMask(data.contacts, data.frames);
  const lowerKeys = reduceLowerChain(data, lower, params, contacts);
  const framesByNode = new Array(data.parents.length);
  for (let i = 0; i < framesByNode.length; i++) {
    if (groups[i] === "lower") {
      framesByNode[i] = lowerKeys.slice();
      continue;
    }
    framesByNode[i] = reduceQuatPositionTrack(data.rotations[i], data.positions[i], data.frames, {
      rotationTolDeg: toleranceForGroup(groups[i], params),
      positionTol: params.root_tol_m / Math.max(data.positionScales[i], 1e-6),
      maxIters: params.max_iters, scales: data.scales?.[i],
      anchors: params.preserve_snap ? detectTargetSnapAnchors(data.rotations[i], data.frames, data.fps ?? 30) : [],
    });
  }
  onProgress?.(0.8);
  const refined = await refineLowerWorld(data, lower, lowerKeys, params, contacts, isCurrent, onProgress);
  const finalLower = refined.maxFootToleranceM != null
    ? Array.from({ length: data.frames }, (_, i) => i) : refined.keys;
  for (const i of lower) framesByNode[i] = finalLower.slice();
  return { framesByNode, groups, lowerFrames: finalLower, metrics: {
    maxFootErrorM: refined.maxFootToleranceM != null ? 0 : refined.maxFootErrorM,
    p95FootErrorM: refined.maxFootToleranceM != null ? 0 : refined.p95FootErrorM,
    lowerFallbackDense: refined.maxFootToleranceM != null,
  } };
}

function collectNodes(root) {
  const bones = [], seen = new Set();
  for (const bone of root.skeleton?.bones ?? []) if (!seen.has(bone)) { seen.add(bone); bones.push(bone); }
  root.traverse((node) => {
    if (node.isBone && !seen.has(node)) { seen.add(node); bones.push(node); }
  });
  return [root, ...bones];
}

export async function bakeTargetMotion(entry, { isCurrent = () => true, onProgress } = {}) {
  const sampleRoot = entry.asset.clone();
  let solver;
  try {
    const isPmx = entry.asset.kind === "pmx";
    const module = await import(isPmx ? "./pmx-retarget.js" : "./fbx-character-retarget.js");
    solver = isPmx ? module.createPmxRetarget(sampleRoot, entry.asset.rest, entry.motion, { poseOffsets: entry.poseOffsets })
      : module.createFbxCharacterRetarget(sampleRoot, entry.asset, entry.motion,
        { poseOffsets: entry.poseOffsets, libraryId: entry.libraryId });
    if (entry.standingCorrection) solver.setStandingPose(entry.standingCorrection);
    const sampleNodes = collectNodes(sampleRoot), nodes = collectNodes(entry.mesh);
    if (sampleNodes.length !== nodes.length) throw new Error("Target clone hierarchy mismatch");
    const frames = entry.motion.frames;
    const positions = sampleNodes.map(() => new Float32Array(frames * 3));
    const rotations = sampleNodes.map(() => new Float32Array(frames * 4));
    const scales = sampleNodes.map(() => new Float32Array(frames * 3));
    const worldPositions = sampleNodes.map(() => new Float32Array(frames * 3));
    const positionScales = new Float64Array(sampleNodes.length);
    const tempVector = sampleRoot.position.clone();
    sampleNodes.forEach((node, i) => {
      if (i === 0) positionScales[i] = 1;
      else {
        node.getWorldScale(tempVector);
        positionScales[i] = Math.max(1e-6, (Math.abs(tempVector.x) + Math.abs(tempVector.y) + Math.abs(tempVector.z)) / 3);
      }
    });
    let since = performance.now();
    for (let f = 0; f < frames; f++) {
      if (!solver.apply(f)) throw new Error(`Target retarget frame ${f + 1} failed`);
      sampleRoot.updateMatrixWorld(true);
      for (let i = 0; i < sampleNodes.length; i++) {
        const node = sampleNodes[i], p = positions[i], q = rotations[i], w = worldPositions[i];
        node.position.toArray(p, f * 3);
        node.scale.toArray(scales[i], f * 3);
        const at = f * 4, sign = f > 0 && node.quaternion.x * q[at - 4] + node.quaternion.y * q[at - 3] +
          node.quaternion.z * q[at - 2] + node.quaternion.w * q[at - 1] < 0 ? -1 : 1;
        q[at] = node.quaternion.x * sign; q[at + 1] = node.quaternion.y * sign;
        q[at + 2] = node.quaternion.z * sign; q[at + 3] = node.quaternion.w * sign;
        node.getWorldPosition(tempVector).toArray(w, f * 3);
      }
      if (performance.now() - since > 24) {
        onProgress?.(0.05 + 0.65 * (f + 1) / frames);
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (!isCurrent()) throw new DOMException("Target reduction superseded", "AbortError");
        since = performance.now();
      }
    }
    const parents = new Int32Array(sampleNodes.length).fill(-1);
    sampleNodes.forEach((node, i) => {
      if (i > 0) parents[i] = Math.max(0, sampleNodes.indexOf(node.parent));
    });
    let sourceNodes;
    if (isPmx) sourceNodes = solver.sourceToTarget.map((index) => index >= 0 ? index + 1 : -1);
    else {
      const rig = entry.asset.getRig(entry.mesh);
      const primary = entry.poseOffsets?.retarget ? rig.manualBones ?? rig.bones : rig.bones;
      sourceNodes = solver.sourceToTarget.map((index) => index >= 0 ? nodes.indexOf(primary[index]) : -1);
    }
    const rootBoneNode = isPmx && solver.vmd?.rootBoneIndex >= 0 ? solver.vmd.rootBoneIndex + 1 : 0;
    return { nodes, sampleNodes, sampleRoot, positions, rotations, scales, worldPositions, positionScales,
      parents, sourceNodes, rootBoneNode, frames, contacts: entry.motion.contacts, fps: entry.motion.fps ?? 30, tempVector,
      dispose: () => entry.asset.releaseClone(sampleRoot) };
  } catch (error) {
    entry.asset.releaseClone(sampleRoot);
    throw error;
  }
}

export function buildTargetChannels(data, framesByNode) {
  const { sourceNodes, rootBoneNode } = data;
  const definitions = [
    ["keyframes.left_hand", [13, 16, 18, 20], false],
    ["keyframes.right_hand", [14, 17, 19, 21], false],
    ["keyframes.left_fingers", Array.from({ length: 15 }, (_, i) => 22 + i), false],
    ["keyframes.right_fingers", Array.from({ length: 15 }, (_, i) => 37 + i), false],
    ["keyframes.torso_root", TORSO_JOINTS, true],
    ["keyframes.left_leg", [1, 4, 7, 10], false],
    ["keyframes.right_leg", [2, 5, 8, 11], false],
  ];
  const channels = [];
  for (const [key, joints, hasRoot] of definitions) {
    const bones = [...new Set(joints.map((j) => sourceNodes[j]).filter((i) => i >= 0))]
      .filter((i) => framesByNode[i]?.length > 1 && i !== rootBoneNode);
    if (hasRoot && framesByNode[rootBoneNode]?.length > 1) channels.push({ key, root: true, bones });
    else if (bones.length) channels.push({ key, bones });
  }
  return channels;
}
