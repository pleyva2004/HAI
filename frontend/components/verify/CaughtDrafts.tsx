import { ShieldAlert, X } from 'lucide-react';
import type { RejectedDraft } from '@/lib/api/types';
import { cn } from '@/lib/utils';

export function CaughtDrafts({ drafts }: { drafts: RejectedDraft[] }) {
  return (
    <section className="mt-4 rounded-lg border border-red-300 bg-white p-3 text-sm text-gray-700">
      <h3 className="flex items-center gap-2 font-semibold text-red-700">
        <ShieldAlert className="h-4 w-4" />
        Caught before delivery
      </h3>
      <ul className="divide-y">
        {drafts.map((draft) => (
          <li key={draft.id} className="space-y-2 py-3 last:pb-0">
            <p className="text-xs text-gray-500">{draft.source}</p>
            <p className="whitespace-pre-line font-medium text-gray-900">{draft.question}</p>
            <ul>
              {Object.entries(draft.choices).map(([key, value]) => (
                <li key={key} className={cn(key === draft.correct_answer && 'text-red-700')}>
                  <span className="mr-1 font-semibold">{key}.</span>
                  {value}
                  {key === draft.correct_answer && (
                    <span className="ml-2 rounded border border-red-300 bg-red-50 px-1 text-xs">
                      draft&apos;s key
                    </span>
                  )}
                </li>
              ))}
            </ul>
            <details>
              <summary className="cursor-pointer text-xs font-medium text-blue-600 hover:text-blue-800">
                Draft&apos;s chain of thought
              </summary>
              <p className="mt-1 max-h-48 overflow-auto whitespace-pre-line rounded bg-gray-50 p-2 text-xs">
                {draft.explanation}
              </p>
            </details>
            <ul className="space-y-1">
              {draft.result?.checks
                .filter((check) => check.status !== 'pass')
                .map((check, i) => (
                  <li key={i} className="flex gap-2">
                    <X className="mt-0.5 h-4 w-4 shrink-0 text-red-600" />
                    <div className="min-w-0">
                      <p>{check.label}</p>
                      <p className="break-words text-xs text-gray-500">{check.detail}</p>
                    </div>
                  </li>
                ))}
            </ul>
            <p className="font-semibold text-red-700">Rejected: not delivered.</p>
          </li>
        ))}
      </ul>
    </section>
  );
}
