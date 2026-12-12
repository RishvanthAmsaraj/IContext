/**
 * The live view without a camera: the real components over a drawn scene.
 *
 * `?demo=1` exists so the overlay can be reviewed, tuned and compared against a
 * reference without hardware attached.
 */

import { useDetectionTracks, type DetectionSnapshot, type TrackView } from "./tracker";
import {
  DEMO_CONTEXT,
  DEMO_DETECTIONS,
  DEMO_OBJECTS,
  DEMO_PEOPLE,
  DEMO_READS,
} from "./demo";

export function useDemoTracks(): TrackView[] {
  const snapshot: DetectionSnapshot = {
    detections: DEMO_DETECTIONS.map((d) => ({
      box: d.box,
      state: d.state,
      trackId: d.trackId,
      label: d.label,
      displayName: d.displayName,
      confidence: d.confidence,
      reclassified: d.reclassified,
      interaction: d.interaction,
    })),
    at: typeof performance !== "undefined" ? performance.now() : 0,
  };
  return useDetectionTracks(snapshot);
}

export const DEMO_SCENE = {
  context: DEMO_CONTEXT,
  objects: DEMO_OBJECTS,
  people: DEMO_PEOPLE,
  reads: DEMO_READS,
};
