// Mirrors the backend Pydantic models in src/models/toon_models.py and src/api/routes.py.

export type ChoiceKey = 'A' | 'B' | 'C' | 'D';

export interface QuestionChoices {
  A: string;
  B: string;
  C: string;
  D: string;
}

// Same shape as the original product's table output (backend/workflows/state.py TableData).
export interface QuestionTable {
  headers: string[];
  rows: string[][];
  caption?: string;
}

// A figure drawn from data. `description` is the original product's text `visual` field,
// used here as the caption and alt text.
//   function: an xy-plane with axes through the origin; each series is a curve or line
//             (curves need points every 0.25 units or closer, since they are joined by segments).
//   line:     a data line graph (e.g. over time); axes at the left and bottom; series as polylines with dots.
//   scatter:  dots from series[0].points; optional line of best fit y = slope * x + intercept.
//   bar:      one vertical bar per entry in `bars`.
export interface QuestionGraph {
  kind: 'function' | 'line' | 'scatter' | 'bar';
  title?: string;
  x_label: string;
  y_label: string;
  x_domain?: [number, number]; // required for function, line and scatter
  y_domain: [number, number];
  x_step?: number; // gridline spacing; the renderer picks one when absent
  y_step?: number;
  series?: { label?: string; points: [number, number][] }[];
  best_fit?: { slope: number; intercept: number };
  bars?: { label: string; value: number }[];
  description: string;
}

// A geometry figure (triangle, circle, solid...) in its own coordinates, y pointing up.
// The renderer fits `view` [xmin, ymin, xmax, ymax] into the figure keeping the aspect ratio,
// so shapes are drawn to scale unless `not_to_scale` (then the SAT note is shown under it).
export type DiagramPoint = [number, number];

export type DiagramShape =
  | { type: 'polygon'; points: DiagramPoint[]; shaded?: boolean } // closed; shaded = light fill
  | { type: 'segment'; from: DiagramPoint; to: DiagramPoint; dashed?: boolean } // dashed = hidden edge, height
  | { type: 'circle'; center: DiagramPoint; radius: number; shaded?: boolean }
  | { type: 'ellipse'; center: DiagramPoint; rx: number; ry: number; dashed?: boolean } // bases of cylinders and cones
  // Arc from start_deg to end_deg counterclockwise (0 = +x); sector = also draw both radii.
  | { type: 'arc'; center: DiagramPoint; radius: number; start_deg: number; end_deg: number; sector?: boolean; shaded?: boolean }
  | { type: 'point'; at: DiagramPoint } // a filled dot, e.g. a circle's center
  | { type: 'right_angle'; vertex: DiagramPoint; toward_a: DiagramPoint; toward_b: DiagramPoint } // small square
  | { type: 'angle_mark'; vertex: DiagramPoint; toward_a: DiagramPoint; toward_b: DiagramPoint }; // small arc inside the angle

// Text placed with its center at `at` (vertex names, side lengths, angle measures).
export interface DiagramLabel {
  at: DiagramPoint;
  text: string;
  italic?: boolean; // variables and vertex names are italic on the SAT
}

export interface QuestionDiagram {
  view: [number, number, number, number];
  shapes: DiagramShape[];
  labels?: DiagramLabel[];
  not_to_scale?: boolean;
  description: string; // alt text; never shown on screen (it can give answers away)
}

// ---- Symbolic verification (checked by public/verifier/verify.py; read its docstring) ----

export interface VerificationSymbol {
  name: string;
  assumptions?: ('positive' | 'nonnegative' | 'integer' | 'real')[]; // default: real
}

// A question's solution in SymPy terms. Every expr is a SymPy string; relations use the
// function forms Eq/Ne/Lt/Le/Gt/Ge. Numbers are read as exact rationals (0.85 = 17/20).
export interface VerificationSpec {
  symbols: VerificationSymbol[]; // every symbol used anywhere in the spec
  unknowns: string[]; // solved for from the Eq facts in `given`
  given: { expr: string; label: string }[]; // facts from the question and figure, and theorems used
  target: string; // the quantity the question asks for
  target_mode?: 'value' | 'set'; // 'set': the answer is the set of all values, bound to SOLUTIONS
  steps: { text: string; expr: string }[]; // the chain of thought: text as in the explanation, expr as a relation
  answer: string;
  choices: Record<ChoiceKey, string>; // a value (compared to target) or a relation claim
  correct_answer?: ChoiceKey; // copy for the command-line check; the page checks the question's own key
}

export type VerificationStatus = 'pass' | 'fail' | 'error';

export interface VerificationCheck {
  kind: 'well_posed' | 'step' | 'answer' | 'choices' | 'key' | 'error';
  label: string;
  detail: string;
  status: VerificationStatus;
  index?: number; // step index, for kind 'step'
}

export interface VerificationResult {
  verified: boolean;
  solution: string; // e.g. "x = 10"
  checks: VerificationCheck[];
  choice_truth?: Partial<Record<ChoiceKey, boolean>>; // whether each choice's claim is true; absent if the run stopped early
  ms: number;
}

// A real generator output that failed verification, shown as "caught before delivery".
export interface RejectedDraft {
  id: string;
  question: string;
  choices: QuestionChoices;
  correct_answer: ChoiceKey; // the draft's (wrong) key
  explanation: string; // the draft's chain of thought, as generated
  source: string; // where the draft came from, e.g. "Saved generator output, Feb 24, 2026"
  spec: VerificationSpec;
  result?: VerificationResult; // filled in by the live run
}

export interface SATQuestion {
  id: string;
  question: string;
  choices: QuestionChoices;
  correct_answer: ChoiceKey;
  explanation: string;
  difficulty: number; // 0-100
  category: string;
  subcategory?: string | null;
  predicted_correct_rate?: number | null; // 0-100
  style_match_score?: number | null; // 0-1
  is_real: boolean; // true = from the question bank
  equation?: string | null; // displayed on its own line, as in the original product
  table?: QuestionTable | null;
  graph?: QuestionGraph | null;
  diagram?: QuestionDiagram | null; // geometry figure
  visual?: string | null;
  verification?: VerificationSpec | null;
  verification_result?: VerificationResult | null; // set when the verifier has run on this question // text-only figure description from a backend that doesn't send `graph`
}

export interface GenerateRequest {
  description: string;
  num_questions: number;
  target_difficulty?: number;
  prefer_real?: boolean;
  file?: File;
}

// The live backend returns a free-form dict; every field is optional.
export interface GenerationMetadata {
  demo?: boolean;
  detected_category?: string;
  real_count?: number;
  generated_count?: number;
  duplicates_removed?: number;
  avg_style_match?: number; // 0-1
  validated_by?: string[];
  extracted_text?: string; // text read from the uploaded screenshot
  ocr_confidence?: number; // 0-100
  verified_count?: number; // delivered questions that passed symbolic verification
  verifier_unavailable?: boolean; // the in-browser verifier could not load
  rejected_drafts?: RejectedDraft[];
  [key: string]: unknown;
}

export interface GenerateResponse {
  questions: SATQuestion[];
  metadata: GenerationMetadata;
  errors: string[];
}

export interface SearchRequest {
  query: string;
  category?: string;
  difficulty_min?: number;
  difficulty_max?: number;
  limit?: number;
}

export interface ValidateResponse {
  is_valid: boolean;
  feedback: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  services: Record<string, unknown>;
}

// Stage ids match the LangGraph node names in src/graph/workflow.py.
export type PipelineStage =
  | 'ocr_extraction'
  | 'analyze_requirements'
  | 'search_question_bank'
  | 'generate_questions'
  | 'verify_reasoning'
  | 'validate_questions'
  | 'filter_questions';

export const PIPELINE_STAGES: { id: PipelineStage; label: string; detail: string }[] = [
  { id: 'ocr_extraction', label: 'Read examples', detail: 'OCR on uploaded example questions' },
  { id: 'analyze_requirements', label: 'Analyze style', detail: 'Topic, difficulty and style profile' },
  { id: 'search_question_bank', label: 'Search bank', detail: 'Find matching real questions' },
  { id: 'generate_questions', label: 'Generate', detail: 'Create AI variations in the same style' },
  { id: 'verify_reasoning', label: 'Verify reasoning', detail: 'Symbolic check of every solution step (SymPy)' },
  { id: 'validate_questions', label: 'Validate', detail: 'Cross-check answers with multiple models' },
  { id: 'filter_questions', label: 'Filter', detail: 'Calibrate difficulty and remove duplicates' },
];

// detail: optional progress within the stage, e.g. "Question 3 of 5".
export type StageCallback = (stage: PipelineStage, detail?: string) => void;

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  metadata?: {
    file_name?: string;
    image_url?: string; // object URL of an uploaded image, for the preview
    questions?: SATQuestion[];
    generation?: GenerationMetadata;
    errors?: string[];
  };
}
