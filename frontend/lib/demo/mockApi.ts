import {
  PIPELINE_STAGES,
  type GenerateRequest,
  type GenerateResponse,
  type SATQuestion,
  type SearchRequest,
  type StageCallback,
  type ValidateResponse,
} from '@/lib/api/types';
import { QUESTION_POOL } from './questionPool';

// Order breaks ties: algebra words ("equation", "function") are generic, so it comes last.
const CATEGORY_KEYWORDS: [string, RegExp][] = [
  ['advanced_math', /\b(quadratic|exponential|polynomial|parabola|factor|root)\w*/g],
  ['geometry_trig', /\b(triangle|circle|angle|volume|geometr|trig|cosine|sine\b|areas?\b)\w*/g],
  [
    'problem_solving_data',
    /\b(percent|statistic|median|average|probabilit|survey|ratios?\b|rates?\b|means?\b|data\b|tables?\b)\w*/g,
  ],
  ['algebra', /\b(linear|equation|system|slope|function|lines?\b)\w*/g],
];

const SUBCATEGORY_KEYWORDS: Record<string, RegExp> = {
  linear_equations: /\blinear equation/,
  systems_of_equations: /\bsystems?\b/,
  linear_functions: /\b(linear function|slope|lines?\b)/,
  quadratics: /\b(quadratic|parabola)/,
  exponential_functions: /\bexponential/,
  polynomials: /\bpolynomial/,
  ratios_percentages: /\b(percent|ratios?\b)/,
  statistics: /\b(statistic|median|average|means?\b)/,
  probability: /\bprobabilit/,
  area_volume: /\b(volume|areas?\b)/,
  right_triangles: /\b(triangle|trig|cosine|sine\b)/,
  circles: /\bcircle/,
};

const STOPWORDS = new Set(['an', 'and', 'the', 'of', 'on', 'in', 'to', 'for', 'with', 'me', 'question', 'questions']);

let callCount = 0;

const delay = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

// Callers get copies so they can't mutate the shared pool.
const clone = (q: SATQuestion, suffix = ''): SATQuestion => ({
  ...q,
  id: q.id + suffix,
  choices: { ...q.choices },
});

function detectCategory(text: string): string | undefined {
  let best: string | undefined;
  let bestHits = 0;
  for (const [category, pattern] of CATEGORY_KEYWORDS) {
    const hits = text.match(pattern)?.length ?? 0;
    if (hits > bestHits) {
      best = category;
      bestHits = hits;
    }
  }
  return best;
}

// Takes up to n questions closest to the target, mixing bank and AI items.
function pick(pool: SATQuestion[], n: number, target: number, preferReal: boolean): SATQuestion[] {
  const sorted = [...pool].sort(
    (a, b) => Math.abs(a.difficulty - target) - Math.abs(b.difficulty - target),
  );
  const bank = sorted.filter((q) => q.is_real);
  const ai = sorted.filter((q) => !q.is_real);
  const fromBank = bank.slice(0, preferReal ? n : Math.ceil(n / 2));
  const fromAi = ai.slice(0, n - fromBank.length);
  // If AI items run short, make up the difference from the bank.
  const extraBank = bank.slice(fromBank.length, n - fromAi.length);
  return [...fromBank, ...extraBank, ...fromAi];
}

export async function mockGenerate(
  req: GenerateRequest,
  onStage?: StageCallback,
): Promise<GenerateResponse> {
  for (const stage of PIPELINE_STAGES) {
    onStage?.(stage.id);
    const skipped = stage.id === 'ocr_extraction' && !req.file;
    await delay(skipped ? 300 : 500 + Math.random() * 400);
  }

  const text = req.description.toLowerCase();
  const category = detectCategory(text);
  const n = Math.min(Math.max(Math.round(req.num_questions) || 1, 1), 20);
  const target = req.target_difficulty ?? 50;

  const inCategory = QUESTION_POOL.filter((q) => !category || q.category === category);
  // Off-target items in the named subcategory would otherwise beat on-target ones in the
  // same category (the pool is small), e.g. easy quadratics for "hard quadratic questions".
  const inSubcategory = inCategory.filter(
    (q) =>
      SUBCATEGORY_KEYWORDS[q.subcategory ?? '']?.test(text) &&
      Math.abs(q.difficulty - target) <= 25,
  );

  // Narrowest match first; wider tiers only fill what is still missing.
  const picked: SATQuestion[] = [];
  for (const tier of [inSubcategory, inCategory, QUESTION_POOL]) {
    const unused = tier.filter((q) => !picked.includes(q));
    picked.push(...pick(unused, n - picked.length, target, req.prefer_real ?? false));
  }

  callCount += 1;
  const questions = picked
    .sort((a, b) => a.difficulty - b.difficulty)
    .map((q) => clone(q, `_${callCount}`));
  const generated = questions.filter((q) => !q.is_real);
  const styleSum = generated.reduce((sum, q) => sum + (q.style_match_score ?? 0), 0);

  return {
    questions,
    metadata: {
      demo: true,
      detected_category: category,
      real_count: questions.length - generated.length,
      generated_count: generated.length,
      duplicates_removed: (text.length + n) % 3,
      ...(generated.length > 0 && { avg_style_match: styleSum / generated.length }),
      validated_by: ['GPT-4', 'Claude'],
    },
    errors: [],
  };
}

export async function mockSearch(req: SearchRequest): Promise<SATQuestion[]> {
  await delay(400);

  const query = req.query.trim().toLowerCase();
  const tokens = query
    .split(/[^a-z0-9²]+/)
    .filter((t) => t.length > 1 && !STOPWORDS.has(t))
    // Crude singularising so "circles" also finds "circle".
    .map((t) => (t.length > 3 ? t.replace(/s$/, '') : t));

  const score = (q: SATQuestion) => {
    const words = `${q.question} ${q.category} ${q.subcategory ?? ''} ${q.explanation}`
      .toLowerCase()
      .split(/[^a-z0-9²]+/);
    return tokens.filter((t) => words.some((w) => w.startsWith(t))).length;
  };

  return QUESTION_POOL.filter(
    (q) =>
      q.is_real &&
      (!req.category || q.category === req.category) &&
      q.difficulty >= (req.difficulty_min ?? 0) &&
      q.difficulty <= (req.difficulty_max ?? 100),
  )
    .map((q) => ({ q, hits: score(q) }))
    .filter(({ hits }) => !query || hits > 0)
    .sort((a, b) => b.hits - a.hits || a.q.difficulty - b.q.difficulty)
    .slice(0, req.limit ?? 10)
    .map(({ q }) => clone(q));
}

export async function mockValidate(_q: SATQuestion): Promise<ValidateResponse> {
  await delay(600);
  return { is_valid: true, feedback: 'Answer confirmed independently by GPT-4 and Claude (demo).' };
}
