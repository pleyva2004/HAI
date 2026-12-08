import { apiClient } from './client';
import type {
  GenerateRequest,
  GenerateResponse,
  HealthResponse,
  SATQuestion,
  SearchRequest,
  StageCallback,
  ValidateResponse,
} from './types';
import { DEMO_MODE } from '@/lib/config';
import { mockGenerate, mockSearch, mockValidate } from '@/lib/demo/mockApi';

export async function generateQuestions(
  req: GenerateRequest,
  onStage?: StageCallback
): Promise<GenerateResponse> {
  if (DEMO_MODE) return mockGenerate(req, onStage);

  const form = new FormData();
  // The backend rejects an empty description, but the UI allows a file on its own.
  form.append('description', req.description || 'Generate questions from uploaded file');
  form.append('num_questions', String(req.num_questions));
  if (req.target_difficulty !== undefined) {
    form.append('target_difficulty', String(req.target_difficulty));
  }
  if (req.prefer_real !== undefined) {
    form.append('prefer_real', String(req.prefer_real));
  }
  if (req.file) form.append('file', req.file);

  const { data } = await apiClient.post<GenerateResponse>('/api/v1/generate', form);
  return data;
}

export async function searchQuestions(req: SearchRequest): Promise<SATQuestion[]> {
  if (DEMO_MODE) return mockSearch(req);

  const { data } = await apiClient.post<SATQuestion[]>('/api/v1/search', req);
  return data;
}

export async function validateQuestion(q: SATQuestion): Promise<ValidateResponse> {
  if (DEMO_MODE) return mockValidate(q);

  const { data } = await apiClient.post<ValidateResponse>('/api/v1/validate', { question: q });
  return data;
}

export async function getHealth(): Promise<HealthResponse> {
  if (DEMO_MODE) return { status: 'demo', version: 'demo', services: {} };

  const { data } = await apiClient.get<HealthResponse>('/api/v1/health');
  return data;
}
