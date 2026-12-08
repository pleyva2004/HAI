'use client';

import { useRef, useState, type FormEvent, type ReactNode } from 'react';
import { Check, Circle, Loader2, X } from 'lucide-react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import type {
  ChoiceKey,
  SATQuestion,
  VerificationCheck,
  VerificationResult,
  VerificationSpec,
} from '@/lib/api/types';
import { verifySpec } from '@/lib/verify/client';
import { useVerifierStatus } from '@/lib/verify/useVerifierStatus';
import { cn } from '@/lib/utils';
import { VerificationBadge, recordVerification, useVerificationResult } from './VerificationBadge';

const CHOICE_KEYS: ChoiceKey[] = ['A', 'B', 'C', 'D'];

interface Edits {
  steps: string[];
  answer: string;
  key: ChoiceKey;
}

function trueChoices(result: VerificationResult): string[] | null {
  if (!result.choice_truth) return null;
  return Object.entries(result.choice_truth)
    .filter(([, isTrue]) => isTrue)
    .map(([key]) => key);
}

function claimText(spec: VerificationSpec, key: ChoiceKey) {
  const claim = spec.choices[key];
  return /^\s*(Eq|Ne|Lt|Le|Gt|Ge)\(/.test(claim) ? claim : `${spec.target} = ${claim}`;
}

function StatusIcon({ check }: { check?: VerificationCheck }) {
  if (!check) return <Circle className="mt-0.5 h-4 w-4 shrink-0 text-gray-300" aria-label="Not checked" />;
  if (check.status === 'pass') return <Check className="mt-0.5 h-4 w-4 shrink-0 text-green-600" aria-label="Passed" />;
  return <X className="mt-0.5 h-4 w-4 shrink-0 text-red-600" aria-label="Failed" />;
}

function CheckRow({ check, children }: { check?: VerificationCheck; children: ReactNode }) {
  const failed = check !== undefined && check.status !== 'pass';
  return (
    <div className={cn('flex gap-2 rounded px-1 py-1', failed && 'bg-red-50')}>
      <StatusIcon check={check} />
      <div className="min-w-0 flex-1">
        {children}
        <p className={cn('break-words text-xs', failed ? 'text-red-700' : 'text-gray-500')}>
          {check?.detail ?? 'Not checked'}
        </p>
      </div>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h4 className="mb-1 text-xs font-semibold uppercase tracking-wide text-gray-500">{title}</h4>
      {children}
    </section>
  );
}

export function VerificationTrace({ question }: { question: SATQuestion }) {
  const spec = question.verification;
  const original = useVerificationResult(question);
  const status = useVerifierStatus();
  const [edits, setEdits] = useState<Edits | null>(null);
  const [edited, setEdited] = useState<VerificationResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Lets Reset discard a run that is still in flight.
  const run = useRef(0);

  if (!spec) return null;

  async function check(target: VerificationSpec, key: ChoiceKey, onResult: (r: VerificationResult) => void) {
    const id = ++run.current;
    setBusy(true);
    setError(null);
    try {
      const result = await verifySpec(target, key);
      if (id === run.current) onResult(result);
    } catch (e) {
      if (id === run.current) setError(e instanceof Error ? e.message : String(e));
    } finally {
      if (id === run.current) setBusy(false);
    }
  }

  const checkOriginal = () => {
    if (spec) check(spec, question.correct_answer, (r) => recordVerification(spec, r));
  };

  function reverify(event: FormEvent) {
    event.preventDefault();
    if (!spec || !edits) return;
    const target: VerificationSpec = {
      ...spec,
      steps: spec.steps.map((step, i) => ({ ...step, expr: edits.steps[i] })),
      answer: edits.answer,
    };
    check(target, edits.key, setEdited);
  }

  function reset() {
    run.current++;
    setEdits(null);
    setEdited(null);
    setBusy(false);
    setError(null);
  }

  const result = edited ?? original;
  const find = (kind: VerificationCheck['kind']) => result?.checks.find((c) => c.kind === kind);
  const errorCheck = find('error');
  const wellPosed = find('well_posed');
  const choicesCheck = find('choices');
  const correct = choicesCheck && result ? trueChoices(result) : null;

  return (
    <details
      className="mt-4"
      onToggle={(e) => {
        if (e.currentTarget.open && !original && !busy) checkOriginal();
      }}
    >
      <summary className="cursor-pointer text-sm font-medium text-blue-600 hover:text-blue-800">
        <span className="mr-2">Symbolic verification</span>
        <VerificationBadge question={question} />
      </summary>

      <form onSubmit={reverify} className="mt-2 space-y-3 rounded-lg border bg-white p-3 text-sm text-gray-700">
        {busy && (
          <div className="flex items-start gap-2 text-gray-600" role="status">
            <Loader2 className="mt-0.5 h-4 w-4 shrink-0 animate-spin text-blue-600" />
            <div>
              <p>Checking with SymPy...</p>
              {status === 'loading' && (
                <p className="text-xs text-gray-500">Loading SymPy in your browser (first time only, about 12 MB)...</p>
              )}
            </div>
          </div>
        )}

        {error && (
          <div className="rounded border border-amber-300 bg-amber-50 p-2 text-xs text-amber-800" role="alert">
            The verifier could not run: {error}
            {!result && (
              <button type="button" onClick={checkOriginal} className="ml-2 font-semibold underline">
                Try again
              </button>
            )}
          </div>
        )}

        {edited && (
          <p
            role="status"
            className={cn(
              'rounded border p-2 font-semibold',
              edited.verified
                ? 'border-green-300 bg-green-50 text-green-800'
                : 'border-red-300 bg-red-50 text-red-800',
            )}
          >
            {edited.verified ? 'Still verified.' : 'Rejected: this question would not be delivered.'}
          </p>
        )}

        {result && (
          <>
            {errorCheck && (
              <CheckRow check={errorCheck}>
                <p>{errorCheck.label}</p>
              </CheckRow>
            )}

            <Section title="Facts used">
              <ul className="space-y-1">
                {spec.given.map((fact, i) => (
                  <li key={i}>
                    {fact.label}
                    <code className="ml-2 break-all font-mono text-xs text-gray-500">{fact.expr}</code>
                  </li>
                ))}
              </ul>
            </Section>

            <Section title="Reasoning steps">
              <ol className="space-y-1">
                {spec.steps.map((step, i) => (
                  <li key={i}>
                    <CheckRow check={result.checks.find((c) => c.kind === 'step' && c.index === i)}>
                      <p>{step.text}</p>
                      {edits && (
                        <Input
                          aria-label={`Step ${i + 1} expression`}
                          className="my-1 h-8 bg-white font-mono text-xs md:text-xs"
                          spellCheck={false}
                          value={edits.steps[i]}
                          onChange={(e) =>
                            setEdits({ ...edits, steps: edits.steps.map((s, j) => (j === i ? e.target.value : s)) })
                          }
                        />
                      )}
                    </CheckRow>
                  </li>
                ))}
              </ol>
            </Section>

            <Section title="Answer">
              {wellPosed && (
                <CheckRow check={wellPosed}>
                  <p>{wellPosed.label}</p>
                </CheckRow>
              )}
              <CheckRow check={find('answer')}>
                {edits ? (
                  <Input
                    aria-label="Answer expression"
                    className="my-1 h-8 bg-white font-mono text-xs md:text-xs"
                    spellCheck={false}
                    value={edits.answer}
                    onChange={(e) => setEdits({ ...edits, answer: e.target.value })}
                  />
                ) : (
                  <code className="break-all font-mono text-xs">{spec.answer}</code>
                )}
              </CheckRow>
            </Section>

            <Section title="Choices">
              <ul className="space-y-1">
                {CHOICE_KEYS.map((key) => {
                  const isTrue = correct?.includes(key);
                  return (
                    <li key={key} className="flex items-start justify-between gap-2 px-1">
                      <div className="min-w-0">
                        <span className="mr-1 font-semibold">{key}.</span>
                        {question.choices[key]}
                        <code className="ml-2 break-all font-mono text-xs text-gray-500">{claimText(spec, key)}</code>
                      </div>
                      <span className={cn('shrink-0 text-xs font-medium', isTrue ? 'text-green-700' : 'text-gray-500')}>
                        {isTrue === undefined ? 'not checked' : String(isTrue)}
                      </span>
                    </li>
                  );
                })}
              </ul>
              {choicesCheck && (
                <CheckRow check={choicesCheck}>
                  <p>{choicesCheck.label}</p>
                </CheckRow>
              )}
            </Section>

            <Section title="Answer key">
              <CheckRow check={find('key')}>
                {edits ? (
                  <select
                    aria-label="Answer key"
                    className="my-1 h-8 rounded-md border bg-white px-2 font-mono text-xs"
                    value={edits.key}
                    onChange={(e) => setEdits({ ...edits, key: e.target.value as ChoiceKey })}
                  >
                    {CHOICE_KEYS.map((key) => (
                      <option key={key} value={key}>
                        {key}
                      </option>
                    ))}
                  </select>
                ) : (
                  <p>Keyed answer: {question.correct_answer}</p>
                )}
              </CheckRow>
            </Section>

            <div className="flex flex-wrap items-center gap-2 border-t pt-3">
              {edits ? (
                <>
                  <Button type="submit" size="sm" disabled={busy} className="bg-blue-600 text-white hover:bg-blue-700">
                    Re-verify
                  </Button>
                  <Button type="button" size="sm" variant="outline" onClick={reset}>
                    Reset
                  </Button>
                  <p className="text-xs text-gray-500">Try changing the last step&apos;s number, or the answer key.</p>
                </>
              ) : (
                // Keyed so React doesn't reuse this node as the submit button mid-click.
                <Button
                  key="break"
                  type="button"
                  size="sm"
                  variant="outline"
                  onClick={() =>
                    setEdits({
                      steps: spec.steps.map((s) => s.expr),
                      answer: spec.answer,
                      key: question.correct_answer,
                    })
                  }
                >
                  Try to break it
                </Button>
              )}
            </div>

            <p className="text-xs text-gray-400">Checked by SymPy running in your browser · {result.ms} ms</p>
          </>
        )}
      </form>
    </details>
  );
}
