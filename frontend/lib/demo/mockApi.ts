import {
  PIPELINE_STAGES,
  type GenerateRequest,
  type GenerateResponse,
  type RejectedDraft,
  type SATQuestion,
  type SearchRequest,
  type StageCallback,
  type ValidateResponse,
} from '@/lib/api/types';
import { verifySpec } from '@/lib/verify/client';
import { extractText } from './ocr';
import { QUESTION_POOL } from './questionPool';
import savedDrafts from './verification/rejected_drafts.json';

const REJECTED_DRAFTS = savedDrafts as unknown as RejectedDraft[];

// Order breaks ties: algebra words ("equation", "function") are generic, so it comes last.
const CATEGORY_KEYWORDS: [string, RegExp][] = [
  ['advanced_math', /\b(quadratic|exponential|polynomial|parabola|factor|root)\w*/g],
  [
    'geometry_trig',
    /\b(triangle|circle|angle|volume|geometr|trig|cosine|sine\b|areas?\b|tangent|transversal|supplementary|isosceles|sectors?\b|arcs?\b|parallel lines|intersecting lines)\w*/g,
  ],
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
  right_triangles: /\b(triangle|trig|cosine|sine\b|tangent)/,
  circles: /\b(circle|sectors?\b|arcs?\b)/,
  lines_angles: /\b(angles?\b|transversal|parallel lines|intersecting lines|supplementary|exterior|isosceles)/,
  // Not a bare "similar": "similar questions" is a common way to ask for more of anything.
  similar_triangles: /\b(similar triangles?|triangles? (are )?similar)/,
};

const WANTS_TABLE = /\btables?\b/;
const WANTS_GRAPH = /\b(graphs?|charts?|scatter ?plots?|plots?|figures?|bar|line of best fit)\b/;
const WANTS_DIAGRAM = /\b(diagrams?|shapes?|figures?|drawings?)\b/;

const STOPWORDS =new Set(['an', 'and', 'the', 'of', 'on', 'in', 'to', 'for', 'with', 'me', 'question', 'questions']);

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

// Takes up to n questions, those with a requested figure first and then closest to the target,
// mixing bank and AI items.
function pick(
  pool: SATQuestion[],
  n: number,
  target: number,
  preferReal: boolean,
  hasWantedFigure: (q: SATQuestion) => boolean,
): SATQuestion[] {
  const sorted = [...pool].sort(
    (a, b) =>
      Number(hasWantedFigure(b)) - Number(hasWantedFigure(a)) ||
      Math.abs(a.difficulty - target) - Math.abs(b.difficulty - target),
  );
  const bank = sorted.filter((q) => q.is_real);
  const ai = sorted.filter((q) => !q.is_real);
  const fromBank = bank.slice(0, preferReal ? n : Math.ceil(n / 2));
  const fromAi = ai.slice(0, n - fromBank.length);
  // If AI items run short, make up the difference from the bank.
  const extraBank = bank.slice(fromBank.length, n - fromAi.length);
  return [...fromBank, ...extraBank, ...fromAi];
}

function select(req: GenerateRequest, ocrText?: string) {
  const text = [req.description, ocrText].filter(Boolean).join(' ').toLowerCase();
  const category = detectCategory(text);
  const n = Math.min(Math.max(Math.round(req.num_questions) || 1, 1), 20);
  const target = req.target_difficulty ?? 50;
  const preferReal = req.prefer_real ?? false;
  const wantsTable = WANTS_TABLE.test(text);
  const wantsGraph = WANTS_GRAPH.test(text);
  // The SAT draws a figure with most geometry questions, so geometry wants one unasked.
  const wantsDiagram = category === 'geometry_trig' || WANTS_DIAGRAM.test(text);
  const hasWantedFigure = (q: SATQuestion) =>
    (wantsTable && Boolean(q.table)) ||
    (wantsGraph && Boolean(q.graph)) ||
    (wantsDiagram && Boolean(q.diagram));

  const inCategory = QUESTION_POOL.filter((q) => !category || q.category === category);
  // Off-target items in the named subcategory would otherwise beat on-target ones in the
  // same category (the pool is small), e.g. easy quadratics for "hard quadratic questions".
  const inSubcategory = inCategory.filter(
    (q) =>
      SUBCATEGORY_KEYWORDS[q.subcategory ?? '']?.test(text) &&
      Math.abs(q.difficulty - target) <= 25,
  );

  // A request for a table or graph (e.g. a screenshot of a table question) should get figure
  // questions in its topic before text-only questions from a narrower subcategory match.
  const figuresInCategory = inCategory.filter(hasWantedFigure);

  // Narrowest match first; wider tiers only fill what is still missing.
  const picked: SATQuestion[] = [];
  // Nearly every geometry question has a figure, so the named subcategory must still come first.
  const figuresInSubcategory = inSubcategory.filter(hasWantedFigure);
  const tiers = [figuresInSubcategory, figuresInCategory, inSubcategory, inCategory, QUESTION_POOL];
  for (const tier of tiers) {
    const unused = tier.filter((q) => !picked.includes(q));
    picked.push(...pick(unused, n - picked.length, target, preferReal, hasWantedFigure));
  }
  picked.sort((a, b) => a.difficulty - b.difficulty);

  // The next-best candidate, of the same kind (bank or AI) when there is one.
  const replacementFor = (failed: SATQuestion, used: SATQuestion[]): SATQuestion | undefined => {
    for (const tier of tiers) {
      const unused = tier.filter((q) => !used.includes(q));
      if (unused.length === 0) continue;
      const sameKind = unused.filter((q) => q.is_real === failed.is_real);
      return pick(sameKind.length ? sameKind : unused, 1, target, preferReal, hasWantedFigure)[0];
    }
  };

  return { text, category, n, picked, replacementFor };
}

// Runs the real verifier. A question that fails is replaced, never delivered.
async function verifySelection(
  { picked, replacementFor }: ReturnType<typeof select>,
  draft: RejectedDraft,
  onStage?: StageCallback,
) {
  let unavailable = false;
  const tryCheck = async (...args: Parameters<typeof verifySpec>) => {
    if (unavailable) return undefined;
    try {
      return await verifySpec(...args);
    } catch (error) {
      console.error('Verifier error:', error);
      unavailable = true;
    }
  };

  const delivered: SATQuestion[] = [];
  const rejected: RejectedDraft[] = [];
  const used = [...picked];
  for (const [i, first] of picked.entries()) {
    let q: SATQuestion | undefined = first;
    while (q) {
      onStage?.('verify_reasoning', `Question ${i + 1} of ${picked.length}`);
      const spec = q.verification;
      const result = spec ? await tryCheck(spec, q.correct_answer) : undefined;
      if (!spec || !result || result.verified) {
        delivered.push(result ? { ...q, verification_result: result } : q);
        break;
      }
      rejected.push({
        id: q.id,
        question: q.question,
        choices: { ...q.choices },
        correct_answer: q.correct_answer,
        explanation: q.explanation,
        source: 'Demo question pool, failed verification in this run',
        spec,
        result,
      });
      q = replacementFor(q, used);
      if (q) used.push(q);
    }
  }

  onStage?.('verify_reasoning', 'Re-checking a saved draft');
  const result = await tryCheck(draft.spec, draft.correct_answer);
  // Only call it caught if the verifier actually failed it just now.
  if (result && !result.verified) rejected.push({ ...draft, result });

  if (unavailable) {
    // The verifier died part way: claim nothing about any delivered question.
    for (const [i, q] of delivered.entries()) delivered[i] = { ...q, verification_result: undefined };
  }
  return { delivered, rejected, unavailable };
}

export async function mockGenerate(
  req: GenerateRequest,
  onStage?: StageCallback,
): Promise<GenerateResponse> {
  let ocr: { text: string; confidence: number } | undefined;
  let selection: ReturnType<typeof select> | undefined;
  let checked: Awaited<ReturnType<typeof verifySelection>> | undefined;
  let call = 0;
  const errors: string[] = [];
  for (const stage of PIPELINE_STAGES) {
    onStage?.(stage.id);
    if (stage.id === 'verify_reasoning') {
      const minimum = delay(500);
      call = ++callCount;
      selection = select(req, ocr?.text);
      checked = await verifySelection(
        selection,
        REJECTED_DRAFTS[(call - 1) % REJECTED_DRAFTS.length],
        onStage,
      );
      if (checked.unavailable) {
        errors.push(
          "The symbolic verifier couldn't load in this browser, so these questions were not re-verified.",
        );
      }
      await minimum;
    } else if (stage.id !== 'ocr_extraction') {
      await delay(500 + Math.random() * 400);
    } else if (!req.file) {
      await delay(300);
    } else {
      // The minimum delay keeps the step visible when the worker is already warm.
      const minimum = delay(400);
      let failure: string | undefined;
      try {
        ocr = await extractText(req.file);
        if (!ocr.text) failure = 'no text found';
      } catch (error) {
        // tesseract.js rejects with plain strings as well as Errors.
        failure = error instanceof Error ? error.message : String(error);
      }
      await minimum;
      if (failure) {
        const fallback = req.description.trim()
          ? 'so the description alone was used'
          : 'and there is no description, so questions come from all categories';
        errors.push(`Couldn't read text from the screenshot (${failure}), ${fallback}.`);
      }
    }
  }

  // PIPELINE_STAGES includes verify_reasoning, so both are set by now.
  const { text, category, n } = selection!;
  const { delivered, rejected, unavailable } = checked!;
  const questions = delivered
    .sort((a, b) => a.difficulty - b.difficulty)
    .map((q) => clone(q, `_${call}`));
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
      ...(unavailable
        ? { verifier_unavailable: true }
        : { verified_count: questions.filter((q) => q.verification_result?.verified).length }),
      ...(rejected.length > 0 && { rejected_drafts: rejected }),
      ...(ocr && { extracted_text: ocr.text, ocr_confidence: Math.round(ocr.confidence) }),
    },
    errors,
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
