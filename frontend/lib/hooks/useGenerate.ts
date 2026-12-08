'use client';

import { useMutation } from '@tanstack/react-query';
import { generateQuestions } from '@/lib/api/endpoints';
import type { GenerateRequest } from '@/lib/api/types';
import { useChatStore } from '@/lib/stores/chatStore';

export function useGenerate() {
  return useMutation({
    mutationFn: (req: GenerateRequest) =>
      generateQuestions(req, (stage) => useChatStore.getState().setStage(stage)),
  });
}
