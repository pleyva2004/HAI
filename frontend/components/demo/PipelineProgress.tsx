'use client';

import { Check, Circle, Loader2 } from 'lucide-react';
import { PIPELINE_STAGES } from '@/lib/api/types';
import { useChatStore } from '@/lib/stores/chatStore';
import { useVerifierStatus } from '@/lib/verify/useVerifierStatus';
import { cn } from '@/lib/utils';

export function PipelineProgress() {
  const currentStage = useChatStore((state) => state.currentStage);
  const isGenerating = useChatStore((state) => state.isGenerating);
  const stageDetail = useChatStore((state) => state.stageDetail);
  const verifierStatus = useVerifierStatus();

  if (!isGenerating) return null;

  const currentIndex = PIPELINE_STAGES.findIndex((stage) => stage.id === currentStage);

  return (
    <ol className="space-y-3" aria-live="polite">
      {PIPELINE_STAGES.map((stage, index) => {
        const isDone = index < currentIndex;
        const isActive = index === currentIndex;
        const progress =
          stage.id === 'verify_reasoning' && verifierStatus === 'loading'
            ? 'Loading SymPy (first time only)...'
            : stageDetail;

        return (
          <li key={stage.id} className="flex items-start gap-3" aria-current={isActive ? 'step' : undefined}>
            {isDone ? (
              <Check className="w-5 h-5 shrink-0 text-green-600" />
            ) : isActive ? (
              <Loader2 className="w-5 h-5 shrink-0 animate-spin text-blue-600" />
            ) : (
              <Circle className="w-5 h-5 shrink-0 text-gray-300" />
            )}
            <div>
              <div className={cn('text-sm font-medium', isDone || isActive ? 'text-gray-900' : 'text-gray-400')}>
                {stage.label}
              </div>
              <div className={cn('text-xs', isDone || isActive ? 'text-gray-600' : 'text-gray-400')}>
                {stage.detail}
              </div>
              {isActive && progress && <div className="text-xs font-medium text-blue-600">{progress}</div>}
            </div>
          </li>
        );
      })}
    </ol>
  );
}
