import type { Worker } from 'tesseract.js';

// Shared across calls: the first one downloads several MB of engine and language data.
let workerPromise: Promise<Worker> | null = null;

const OCR_TIMEOUT_MS = 45_000;

function getWorker(): Promise<Worker> {
  workerPromise ??= (async () => {
    const { createWorker } = await import('tesseract.js');
    // If the language data fails to load, tesseract.js only calls errorHandler and leaves
    // the createWorker promise pending forever.
    return new Promise<Worker>((resolve, reject) => {
      createWorker('eng', undefined, { errorHandler: reject }).then(resolve, reject);
    });
  })().catch((error: unknown) => {
    workerPromise = null;
    throw error;
  });
  return workerPromise;
}

export async function extractText(file: File): Promise<{ text: string; confidence: number }> {
  if (!file.type.startsWith('image/')) {
    throw new Error('only images can be read in the demo; PDF OCR is in the full service');
  }

  // A stalled engine download would otherwise leave the "Read examples" step spinning forever.
  const pending = getWorker();
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => {
      // Shut the stuck worker down (once it exists) so retries don't pile up WASM workers.
      if (workerPromise === pending) workerPromise = null;
      pending.then((w) => w.terminate()).catch(() => {});
      reject(new Error('timed out reading the image'));
    }, OCR_TIMEOUT_MS);
  });

  try {
    const { data } = await Promise.race([pending.then((w) => w.recognize(file)), timeout]);
    return {
      text: data.text.replace(/\n\s*\n+/g, '\n\n').trim(),
      confidence: data.confidence,
    };
  } finally {
    clearTimeout(timer);
  }
}
