// Mirrors the backend Pydantic models in src/models/toon_models.py and src/api/routes.py.

export type ChoiceKey = 'A' | 'B' | 'C' | 'D';

export interface QuestionChoices {
  A: string;
  B: string;
  C: string;
  D: string;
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
  | 'validate_questions'
  | 'filter_questions';

export const PIPELINE_STAGES: { id: PipelineStage; label: string; detail: string }[] = [
  { id: 'ocr_extraction', label: 'Read examples', detail: 'OCR on uploaded example questions' },
  { id: 'analyze_requirements', label: 'Analyze style', detail: 'Topic, difficulty and style profile' },
  { id: 'search_question_bank', label: 'Search bank', detail: 'Find matching real questions' },
  { id: 'generate_questions', label: 'Generate', detail: 'Create AI variations in the same style' },
  { id: 'validate_questions', label: 'Validate', detail: 'Cross-check answers with multiple models' },
  { id: 'filter_questions', label: 'Filter', detail: 'Calibrate difficulty and remove duplicates' },
];

export type StageCallback = (stage: PipelineStage) => void;

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  timestamp: Date;
  metadata?: {
    file_name?: string;
    questions?: SATQuestion[];
    generation?: GenerationMetadata;
  };
}
