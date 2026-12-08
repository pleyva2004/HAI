'use client';

import { useCallback, useEffect, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Textarea } from '@/components/ui/textarea';
import { Slider } from '@/components/ui/slider';
import { Card } from '@/components/ui/card';
import { FileText, Send, Upload, X } from 'lucide-react';
import { DEMO_MODE } from '@/lib/config';
import { loadSampleScreenshot } from '@/lib/demo/sampleScreenshot';

// The in-browser demo can only OCR images; the backend also takes PDFs.
const ACCEPT: Record<string, string[]> = {
  'image/png': ['.png'],
  'image/jpeg': ['.jpg', '.jpeg'],
  ...(DEMO_MODE ? { 'image/webp': ['.webp'] } : { 'application/pdf': ['.pdf'] }),
};

function FilePreview({ file }: { file: File }) {
  // A ref callback ties the object URL's lifetime to the <img> showing it.
  const showImage = useCallback(
    (img: HTMLImageElement) => {
      const url = URL.createObjectURL(file);
      img.src = url;
      return () => URL.revokeObjectURL(url);
    },
    [file]
  );

  if (!file.type.startsWith('image/')) {
    return <FileText className="w-8 h-8 shrink-0 text-gray-500" />;
  }

  return (
    // eslint-disable-next-line @next/next/no-img-element
    <img
      ref={showImage}
      alt="Preview of the uploaded file"
      className="h-14 w-20 shrink-0 rounded border object-cover object-top"
    />
  );
}

interface InputPanelProps {
  onSubmit: (data: {
    description: string;
    numQuestions: number;
    targetDifficulty?: number;
    file?: File;
  }) => void;
  isGenerating?: boolean;
}

export function InputPanel({ onSubmit, isGenerating = false }: InputPanelProps) {
  const [description, setDescription] = useState('');
  const [numQuestions, setNumQuestions] = useState(5);
  const [targetDifficulty, setTargetDifficulty] = useState<number>(50);
  const [file, setFile] = useState<File | undefined>();

  // Drag handlers stay active while generating: a drop on a disabled zone would
  // make the browser open the file and lose the chat.
  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    accept: ACCEPT,
    multiple: false,
    noClick: isGenerating,
    noKeyboard: isGenerating,
    onDrop: (accepted, rejected) => {
      if (isGenerating) return;
      if (accepted[0]) {
        setFile(accepted[0]);
      } else if (rejected.length > 0) {
        toast.error(
          DEMO_MODE
            ? 'Please add a single PNG, JPG or WebP image.'
            : 'Please add a single PDF, PNG or JPG file.'
        );
      }
    },
  });

  useEffect(() => {
    if (isGenerating) return;

    const handlePaste = (e: ClipboardEvent) => {
      // Excel and Word put an image of the selection on the clipboard next to the text; pasting
      // into a text field should keep the text rather than attach that image.
      const target = e.target as HTMLElement | null;
      const inTextField = target?.closest('textarea, input, [contenteditable="true"]');
      if (inTextField && e.clipboardData?.types.includes('text/plain')) return;

      const item = Array.from(e.clipboardData?.items ?? []).find(
        (i) => i.kind === 'file' && i.type.startsWith('image/') && i.type in ACCEPT
      );
      const pasted = item?.getAsFile();
      if (!pasted) return;

      e.preventDefault();
      setFile(
        pasted.name ? pasted : new File([pasted], 'pasted-screenshot.png', { type: pasted.type })
      );
    };

    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
  }, [isGenerating]);

  const handleUseSample = async () => {
    try {
      setFile(await loadSampleScreenshot());
    } catch (error) {
      console.error('Sample screenshot error:', error);
      toast.error('Could not load the sample screenshot.');
    }
  };

  const handleSubmit = () => {
    if (!description && !file) return;

    onSubmit({
      description,
      numQuestions,
      targetDifficulty,
      file,
    });

    // Reset form
    setDescription('');
    setFile(undefined);
  };

  return (
    <Card className="p-6 sticky bottom-0 bg-white border-t shadow-lg">
      <div className="space-y-4">
        {/* Description Input */}
        <Textarea
          placeholder="Describe the questions you want, or just upload a screenshot..."
          value={description}
          onChange={(e) => setDescription(e.target.value)}
          rows={3}
          disabled={isGenerating}
        />

        {/* File Upload */}
        <div>
          <div
            {...getRootProps({
              role: 'button',
              'aria-label': 'Upload a screenshot of the kind of question you want',
              className:`rounded-lg border-2 border-dashed p-3 transition-colors ${
                isDragActive ? 'border-blue-500 bg-blue-50' : 'border-gray-300'
              } ${isGenerating ? 'cursor-not-allowed opacity-50' : 'cursor-pointer hover:border-gray-400'}`,
              'aria-disabled': isGenerating,
            })}
          >
            <input {...getInputProps({ disabled: isGenerating })} />
            {file ? (
              <div className="flex items-center gap-3">
                <FilePreview file={file} />
                <span className="flex-1 truncate text-sm text-gray-600">{file.name}</span>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  aria-label="Remove file"
                  disabled={isGenerating}
                  onClick={(e) => {
                    e.stopPropagation();
                    setFile(undefined);
                  }}
                >
                  <X className="w-4 h-4" />
                </Button>
              </div>
            ) : (
              <div className="flex items-center justify-center gap-2 text-center text-sm text-gray-600">
                <Upload className="w-4 h-4 shrink-0" />
                Drop a screenshot of the kind of question you want, click to choose one, or paste it
                (⌘V / Ctrl+V)
              </div>
            )}
          </div>
          <Button
            type="button"
            variant="link"
            className="h-auto px-0 pt-1 text-xs"
            disabled={isGenerating}
            onClick={handleUseSample}
          >
            No screenshot handy? Use a sample
          </Button>
        </div>

        {/* Configuration */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {/* Number of Questions */}
          <div>
            <label className="text-sm font-medium mb-2 block">
              Number of Questions: {numQuestions}
            </label>
            <Slider
              value={[numQuestions]}
              onValueChange={(value) => setNumQuestions(value[0])}
              min={1}
              max={20}
              step={1}
              disabled={isGenerating}
            />
          </div>

          {/* Target Difficulty */}
          <div>
            <label className="text-sm font-medium mb-2 block">
              Target Difficulty: {targetDifficulty}/100
            </label>
            <Slider
              value={[targetDifficulty]}
              onValueChange={(value) => setTargetDifficulty(value[0])}
              min={0}
              max={100}
              step={5}
              disabled={isGenerating}
            />
          </div>
        </div>

        {/* Submit Button */}
        <Button
          onClick={handleSubmit}
          disabled={(!description && !file) || isGenerating}
          className="w-full"
        >
          <Send className="w-4 h-4 mr-2" />
          {isGenerating ? 'Generating...' : 'Generate Questions'}
        </Button>
      </div>
    </Card>
  );
}
