/**
 * A fixed scene for the live view, so the HUD can be checked with no camera.
 *
 * `?demo=1` draws the real components over a still frame with sample data. It
 * exists so the overlay can be reviewed and compared without hardware attached.
 */

import type { Box, DetectionState, PersonRead } from "../api/contract";

export interface DemoDetection {
  trackId: number;
  label: string;
  displayName: string;
  confidence: number;
  box: Box;
  state: DetectionState;
  reclassified: boolean;
  interaction: string | null;
}

export const DEMO_DETECTIONS: DemoDetection[] = [
  {
    trackId: 1,
    label: "person",
    displayName: "person",
    confidence: 0.93,
    // Kept below the live pill's band so the demo shows no tag colliding with it.
    box: { x: 560, y: 250, width: 270, height: 450 },
    state: "confirmed",
    reclassified: false,
    interaction: null,
  },
  {
    trackId: 2,
    label: "remote",
    displayName: "cell phone",
    confidence: 0.88,
    box: { x: 742, y: 340, width: 86, height: 132 },
    state: "confirmed",
    reclassified: true,
    interaction: "phone_to_ear",
  },
  {
    trackId: 3,
    label: "laptop",
    displayName: "laptop",
    confidence: 0.91,
    box: { x: 190, y: 520, width: 300, height: 190 },
    state: "confirmed",
    reclassified: false,
    interaction: null,
  },
  {
    trackId: 4,
    label: "cup",
    displayName: "cup",
    confidence: 0.52,
    box: { x: 1010, y: 590, width: 90, height: 110 },
    state: "tentative",
    reclassified: false,
    interaction: null,
  },
];

export const DEMO_CONTEXT = "Someone is likely working at a desk with a keyboard and mouse.";
export const DEMO_OBJECTS = ["person", "cell phone", "laptop", "cup"];
export const DEMO_PEOPLE = [{ track_id: 1, description: "a person has their hands near their face", has_face: true }];

export const DEMO_READS: PersonRead[] = [
  {
    track_id: 1,
    box: { x: 560, y: 250, width: 270, height: 450 },
    action: "standing",
    action_confidence: 0.86,
    movement: "still",
    movement_speed: 0.0,
    expressions: ["smile_shape"],
    expression_strength: { smile_shape: 0.62 },
    facing: "camera",
    depth: "near",
    hands: 1,
    description: "standing, still, mouth in a smile shape",
  },
];
