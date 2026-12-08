'use client';

import { ShieldAlert, ShieldCheck, ShieldQuestion } from 'lucide-react';
import { create } from 'zustand';
import { Badge } from '@/components/ui/badge';
import type { SATQuestion, VerificationResult, VerificationSpec } from '@/lib/api/types';

// Results of checks run from the card (e.g. on the search page), kept here so the header badge
// and the trace agree without mutating the question.
const useLiveResults = create<{ results: Map<VerificationSpec, VerificationResult> }>()(() => ({
  results: new Map(),
}));

export function recordVerification(spec: VerificationSpec, result: VerificationResult) {
  useLiveResults.setState((state) => ({ results: new Map(state.results).set(spec, result) }));
}

export function useVerificationResult(question: SATQuestion): VerificationResult | null {
  const live = useLiveResults((state) =>
    question.verification ? state.results.get(question.verification) : undefined,
  );
  return question.verification_result ?? live ?? null;
}

export function VerificationBadge({ question }: { question: SATQuestion }) {
  const result = useVerificationResult(question);
  if (!question.verification) return null;

  if (!result) {
    return (
      <Badge variant="outline" className="border-gray-300 bg-gray-50 text-gray-600">
        <ShieldQuestion />
        Not yet verified
      </Badge>
    );
  }

  if (!result.verified) {
    return (
      <Badge variant="outline" className="border-red-300 bg-red-50 text-red-700">
        <ShieldAlert />
        Failed verification
      </Badge>
    );
  }

  const steps = result.checks.filter((check) => check.kind === 'step');
  const passed = steps.filter((check) => check.status === 'pass').length;
  return (
    <Badge variant="outline" className="border-green-300 bg-green-50 text-green-700">
      <ShieldCheck />
      Verified · {passed}/{steps.length} steps
    </Badge>
  );
}
