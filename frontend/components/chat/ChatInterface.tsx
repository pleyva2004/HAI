'use client';

import { InputPanel } from './InputPanel';
import { ChatMessage } from './ChatMessage';
import { PipelineProgress } from '@/components/demo/PipelineProgress';
import { Button } from '@/components/ui/button';
import { GenerationMetadata } from '@/lib/api/types';
import { useChatStore } from '@/lib/stores/chatStore';
import { useGenerate } from '@/lib/hooks/useGenerate';
import { toast } from 'sonner';

const EXAMPLE_PROMPTS = [
  { description: '5 medium linear equation word problems', numQuestions: 5, targetDifficulty: 45 },
  { description: 'Hard quadratic questions like the SAT', numQuestions: 5, targetDifficulty: 75 },
  { description: 'Statistics questions on mean and median', numQuestions: 4, targetDifficulty: 40 },
  { description: 'Geometry: circles and right triangles', numQuestions: 4, targetDifficulty: 60 },
];

const plural = (count: number, noun: string) => `${count} ${noun}${count === 1 ? '' : 's'}`;

// The live backend's metadata is free-form, so each clause appears only if its field does.
function summarize(total: number, metadata?: GenerationMetadata): string {
  const {
    real_count: realCount,
    generated_count: generatedCount,
    avg_style_match: styleMatch,
    validated_by: validators,
    duplicates_removed: duplicates,
  } = metadata ?? {};

  const sources: string[] = [];
  if (realCount != null) sources.push(`${realCount} from the question bank`);
  if (generatedCount != null) sources.push(plural(generatedCount, 'AI variation'));

  let summary = `Generated ${plural(total, 'question')}`;
  if (sources.length > 0) summary += `: ${sources.join(' and ')}`;
  if (styleMatch != null) summary += ` (average style match ${Math.round(styleMatch * 100)}%)`;
  summary += '.';

  const checks: string[] = [];
  if (validators?.length) checks.push(`answers cross-checked by ${validators.join(' and ')}`);
  if (duplicates) checks.push(`${plural(duplicates, 'near-duplicate')} removed`);
  if (checks.length > 0) {
    const sentence = checks.join('; ');
    summary += ` ${sentence.charAt(0).toUpperCase()}${sentence.slice(1)}.`;
  }

  return summary;
}

export function ChatInterface() {
  const { messages, addMessage, setGenerating, isGenerating } = useChatStore();
  const generateMutation = useGenerate();

  const handleSubmit = async (data: {
    description: string;
    numQuestions: number;
    targetDifficulty?: number;
    file?: File;
  }) => {
    // Add user message
    addMessage({
      id: Date.now().toString(),
      role: 'user',
      content: data.description || 'Generate questions from uploaded file',
      timestamp: new Date(),
      metadata: { file_name: data.file?.name },
    });

    setGenerating(true);

    try {
      const result = await generateMutation.mutateAsync({
        description: data.description,
        num_questions: data.numQuestions,
        target_difficulty: data.targetDifficulty,
        prefer_real: false,
        file: data.file,
      });

      // Add assistant response
      addMessage({
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: summarize(result.questions.length, result.metadata),
        timestamp: new Date(),
        metadata: { questions: result.questions, generation: result.metadata },
      });

      toast.success(`Generated ${result.questions.length} questions!`);
    } catch (error) {
      console.error('Generation error:', error);
      toast.error('Failed to generate questions. Please try again.');

      addMessage({
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: 'Sorry, there was an error generating questions. Please try again.',
        timestamp: new Date(),
      });
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto min-h-screen flex flex-col">
      {/* Messages */}
      <div className="flex-1 space-y-4 mb-6 py-8">
        {messages.length === 0 ? (
          <div className="text-center text-gray-500 py-12">
            <h2 className="text-2xl font-bold mb-2">Hilltop AI Coach</h2>
            <p className="mb-4">Upload example questions or describe what you need</p>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-8 text-left">
              <div className="p-4 border rounded-lg bg-white">
                <h3 className="font-semibold mb-2">📝 Style Matching</h3>
                <p className="text-sm">90%+ match to your uploaded examples</p>
              </div>
              <div className="p-4 border rounded-lg bg-white">
                <h3 className="font-semibold mb-2">🎯 Precise Difficulty</h3>
                <p className="text-sm">Calibrated on 0-100 scale, not vague labels</p>
              </div>
              <div className="p-4 border rounded-lg bg-white">
                <h3 className="font-semibold mb-2">✅ Multi-Model Validation</h3>
                <p className="text-sm">Cross-checked by GPT-4 and Claude</p>
              </div>
            </div>

            <p className="mt-8 mb-3 text-sm font-medium">Or try an example</p>
            <div className="flex flex-wrap justify-center gap-2">
              {EXAMPLE_PROMPTS.map((prompt) => (
                <Button
                  key={prompt.description}
                  variant="outline"
                  className="h-auto whitespace-normal bg-white text-gray-700"
                  disabled={isGenerating}
                  onClick={() => handleSubmit(prompt)}
                >
                  {prompt.description}
                </Button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((message) => (
            <ChatMessage key={message.id} message={message} />
          ))
        )}

        {isGenerating && (
          <div className="flex justify-start mb-4">
            <div className="bg-gray-100 rounded-lg p-4">
              <div className="text-sm text-gray-600 mb-3">AI Assistant</div>
              <PipelineProgress />
            </div>
          </div>
        )}
      </div>

      {/* Input Panel */}
      <InputPanel onSubmit={handleSubmit} isGenerating={isGenerating} />
    </div>
  );
}
