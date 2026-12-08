import { create } from 'zustand';
import type { ChatMessage, PipelineStage } from '@/lib/api/types';

interface ChatState {
  messages: ChatMessage[];
  isGenerating: boolean;
  currentStage: PipelineStage | null;
  stageDetail: string | null;
  addMessage: (m: ChatMessage) => void;
  setGenerating: (v: boolean) => void;
  setStage: (stage: PipelineStage | null, detail?: string) => void;
  clearMessages: () => void;
}

export const useChatStore = create<ChatState>()((set) => ({
  messages: [],
  isGenerating: false,
  currentStage: null,
  stageDetail: null,
  addMessage: (m) => set((state) => ({ messages: [...state.messages, m] })),
  setGenerating: (v) =>
    set(v ? { isGenerating: true } : { isGenerating: false, currentStage: null, stageDetail: null }),
  setStage: (stage, detail) => set({ currentStage: stage, stageDetail: detail ?? null }),
  clearMessages: () => set({ messages: [] }),
}));
