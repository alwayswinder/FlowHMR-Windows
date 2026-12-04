import { Matrix4, Quaternion, Vector3 } from "three";
import { getStandingPose } from "./api.js";

// Order shared with the backend: pelvis, spine, neck, head and both leg chains.
export const STANDING_JOINTS = [0, 3, 12, 15, 1, 4, 7, 2, 5, 8];

export async function prepareStandingPose(rig, root, id, frames, signal) {
  const bones = rig.standingBones;
  if (!bones || bones.some((bone, i) => i !== 2 && !bone) || new Set(bones).size !== bones.length) return null;
  const samples = new Float32Array((frames + 1) * 70);
  for (const [i, bone] of bones.entries()) {
    if (bone) {
      bone.bindPosition.toArray(samples, i*7);
      bone.bindRotation.toArray(samples, i*7 + 3);
    } else samples[i*7 + 6] = 1;
  }
  const position = new Vector3(), rotation = new Quaternion(), scale = new Vector3();
  const inverseParent = new Matrix4(), local = new Matrix4();
  let nextYield = performance.now() + 18;
  for (let frame = 0; frame < frames; frame++) {
    if (!rig.apply(frame)) return null;
    root.updateWorldMatrix(true, true);
    if (root.parent) inverseParent.copy(root.parent.matrixWorld).invert();
    for (const [i, bone] of bones.entries()) {
      const at = (frame + 1)*70 + i*7;
      if (bone) {
        local.multiplyMatrices(inverseParent, bone.node.matrixWorld).decompose(position, rotation, scale);
        position.toArray(samples, at);
        rotation.normalize().toArray(samples, at + 3);
      } else samples[at + 6] = 1;
    }
    if (performance.now() >= nextYield) {
      await new Promise(resolve => setTimeout(resolve, 0));
      signal.throwIfAborted();
      nextYield = performance.now() + 18;
    }
  }
  return getStandingPose(id, samples, frames, !!bones[2], signal);
}

export function standingPosePlayer(root, bones, correction) {
  if (!correction?.tracks.length) return null;
  const { tracks, values } = correction;
  const width = 1 + 4 * tracks.length;
  const nodes = tracks.map((i, offset) => ({ node: bones[i].node, offset }));
  const depth = node => {
    let count = 0;
    for (let parent = node.parent; parent && parent !== root; parent = parent.parent) count++;
    return count;
  };
  nodes.sort((a, b) => depth(a.node) - depth(b.node));
  const actorRotation = new Quaternion(), parentRotation = new Quaternion(), desired = new Quaternion();
  const pelvis = bones[0].node, point = new Vector3();
  return frame => {
    const at = frame * width;
    root.updateWorldMatrix(true, false);
    if (root.parent) root.parent.getWorldQuaternion(actorRotation);
    const lift = values[at];
    if (lift) {
      point.set(0, lift, 0);
      if (root.parent) root.parent.localToWorld(point);
      pelvis.parent.worldToLocal(point);
      pelvis.position.add(point);
      point.set(0, 0, 0);
      if (root.parent) root.parent.localToWorld(point);
      pelvis.position.sub(pelvis.parent.worldToLocal(point));
      pelvis.updateMatrix();
    }
    for (const { node, offset } of nodes) {
      node.parent.getWorldQuaternion(parentRotation);
      desired.fromArray(values, at + 1 + offset*4);
      node.quaternion.copy(parentRotation.invert().multiply(actorRotation).multiply(desired)).normalize();
      node.updateMatrix();
    }
    root.updateMatrixWorld(true);
  };
}
