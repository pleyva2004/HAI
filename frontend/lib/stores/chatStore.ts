import { create } from 'zustand';
import type { ChatMessage, PipelineStage } from '@/lib/api/types';

interface ChatState {
  messages: ChatMessage[];
  isGenerating: boolean;
  currentStage: PipelineStage | null;
  addMessage: (m: ChatMessage) => void;
  setGenerating: (v: boolean) => void;
  setStage: (s: PipelineStage | null) => void;
  clearMessages: () => void;
}

export const useChatStore = create<ChatState>()((set) => ({
  messages: [],
  isGenerating: false,
  currentStage: null,
  addMessage: (m) => set((state) => ({ messages: [...state.messages, m] })),
  setGenerating: (v) =>
    set(v ? { isGenerating: true } : { isGenerating: false, currentStage: null }),
  setStage: (s) => set({ currentStage: s }),
  clearMessages: () => set({ messages: [] }),
}));
