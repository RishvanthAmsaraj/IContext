/**
 * The TypeScript copy of `src/icontext/contract/`. Change both together.
 *
 * Every message is keyed on `type`, matching the Pydantic discriminated unions
 * on the server.
 */

export type DetectionState = "confirmed" | "tentative" | "unknown";

export type Interaction = "holding" | "typing" | "phone_to_ear";

export interface Box {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface FrameGeometry {
  frame_width: number;
  frame_height: number;
  video_width: number;
  video_height: number;
}

export interface Detection {
  track_id: number | null;
  label: string;
  display_name: string;
  confidence: number;
  box: Box;
  state: DetectionState;
  reclassified: boolean;
  interaction: Interaction | null;
}

export interface PersonState {
  track_id: number | null;
  description: string;
  has_face: boolean;
}

/* Scene understanding */

export type BodyAction =
  | "standing"
  | "sitting"
  | "walking"
  | "arms_raised"
  | "waving"
  | "reaching"
  | "leaning"
  | "crouching"
  | "unknown";

export type Movement = "still" | "slow" | "moving" | "fast" | "entering" | "leaving";

/**
 * Visible facial shape. These are deliberately not emotions: a camera can see
 * that a mouth curves, not what a person feels.
 */
export type Expression =
  | "neutral"
  | "mouth_open"
  | "smile_shape"
  | "brow_raised"
  | "brow_lowered"
  | "eyes_closed"
  | "eyes_wide";

export type DepthBand = "very_near" | "near" | "mid" | "far";

export type Relation =
  | "left_of"
  | "right_of"
  | "above"
  | "below"
  | "near"
  | "far_from"
  | "overlapping"
  | "in_front_of"
  | "behind";

export interface PersonRead {
  track_id: number | null;
  box: Box | null;
  action: BodyAction;
  action_confidence: number;
  movement: Movement;
  movement_speed: number;
  expressions: Expression[];
  expression_strength: Record<string, number>;
  facing: "camera" | "left" | "right" | null;
  depth: DepthBand;
  hands: number;
  description: string;
}

export interface SceneObject {
  id: string;
  label: string;
  display_name: string;
  confidence: number;
  box: Box;
  depth: DepthBand;
  movement: Movement;
  source: "detector" | "open_vocab" | "label";
}

export interface SceneEdge {
  subject: string;
  relation: Relation;
  target: string;
  strength: number;
}

/* Client -> server */

export interface FrameMessage {
  type: "frame";
  ts: number;
  jpeg: string;
}

export interface DescribeMessage {
  type: "describe";
  detailed: boolean;
}

export interface EndSessionMessage {
  type: "end_session";
}

export type ClientMessage = FrameMessage | DescribeMessage | EndSessionMessage;

/* Server -> client */

export interface PresentMessage {
  type: "present";
  ts: number;
  geometry: FrameGeometry;
  detections: Detection[];
  people: PersonState[];
  objects: string[];
  context: string;
  reads: PersonRead[];
  edges: SceneEdge[];
  scene: SceneObject[];
  latency_ms: number;
}

export interface CaptionMessage {
  type: "caption";
  text: string;
  final: boolean;
  objects: string[];
}

export type EventKind = "reclassify" | "reidentify" | "unknown_object" | "arrived" | "departed";

export interface EventMessage {
  type: "event";
  kind: EventKind;
  ts: number;
  track_id: number | null;
  before: string | null;
  after: string | null;
  reason: string | null;
  previous_id: number | null;
}

export interface HealthMessage {
  type: "health";
  detector: string;
  pose: string;
  describer: string;
  captions: "on" | "off";
  detail: Record<string, string>;
}

export interface SessionSavedMessage {
  type: "session_saved";
  frames: number;
  events: number;
  duration_s: number;
}

export interface ErrorMessage {
  type: "error";
  message: string;
  fatal: boolean;
}

export type ServerMessage =
  | PresentMessage
  | CaptionMessage
  | EventMessage
  | HealthMessage
  | SessionSavedMessage
  | ErrorMessage;
