'use client';

import { useMutation } from '@tanstack/react-query';
import { searchQuestions } from '@/lib/api/endpoints';
import type { SearchRequest } from '@/lib/api/types';

export function useSearch() {
  return useMutation({
    mutationFn: (req: SearchRequest) => searchQuestions(req),
  });
}
