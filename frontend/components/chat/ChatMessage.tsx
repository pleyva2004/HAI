'use client';

import { ChatMessage as ChatMessageType } from '@/lib/api/types';
import { ExportButton } from '@/components/export/ExportButton';
import { QuestionList } from '../questions/QuestionList';
import { CaughtDrafts } from '@/components/verify/CaughtDrafts';

interface ChatMessageProps {
  message: ChatMessageType;
}

export function ChatMessage({ message }: ChatMessageProps) {
  const isUser = message.role === 'user';
  const extractedText = message.metadata?.generation?.extracted_text;
  const confidence = message.metadata?.generation?.ocr_confidence;
  const rejectedDrafts = message.metadata?.generation?.rejected_drafts;

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'} mb-4`}>
      <div className={`max-w-3xl ${isUser ? 'bg-blue-100' : 'bg-gray-100'} rounded-lg p-4`}>
        <div className="text-sm text-gray-600 mb-1">
          {isUser ? 'You' : 'AI Assistant'}
        </div>
        <div className="text-gray-900">{message.content}</div>

        {message.metadata?.image_url && (
          // eslint-disable-next-line @next/next/no-img-element
          <img
            src={message.metadata.image_url}
            alt={message.metadata.file_name ?? 'Uploaded screenshot'}
            className="mt-2 max-h-48 max-w-full rounded-md border"
          />
        )}

        {message.metadata?.file_name && !message.metadata.image_url && (
          <div className="text-xs text-gray-500 mt-2">
            📎 {message.metadata.file_name}
          </div>
        )}

        {!isUser && extractedText && (
          <details className="mt-3 text-sm text-gray-600">
            <summary className="cursor-pointer">
              Text read from your screenshot
              {confidence != null && ` · ${Math.round(confidence)}% OCR confidence`}
            </summary>
            <div className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap rounded border bg-white p-2 font-mono text-xs">
              {extractedText}
            </div>
          </details>
        )}

        {message.metadata?.errors?.map((error, index) => (
          <div
            key={index}
            className="mt-2 rounded border border-amber-300 bg-amber-50 px-2 py-1 text-xs text-amber-800"
          >
            {error}
          </div>
        ))}

        {!isUser && rejectedDrafts && rejectedDrafts.length > 0 && <CaughtDrafts drafts={rejectedDrafts} />}

        {message.metadata?.questions && (
          <div className="mt-4 space-y-4">
            <ExportButton questions={message.metadata.questions} />
            <QuestionList questions={message.metadata.questions} />
          </div>
        )}
      </div>
    </div>
  );
}
