// Talks to the verifier worker (public/verifier/worker.js). Browser only.
import type { ChoiceKey, VerificationResult, VerificationSpec } from '@/lib/api/types';
import { BASE_PATH } from '@/lib/config';

export type VerifierStatus = 'idle' | 'loading' | 'ready' | 'failed';

const LOAD_TIMEOUT_MS = 90_000;

interface Pending {
  resolve: (result: VerificationResult) => void;
  reject: (error: Error) => void;
}

let worker: Worker | null = null;
let status: VerifierStatus = 'idle';
let loadTimer: ReturnType<typeof setTimeout> | undefined;
let nextId = 0;
const pending = new Map<number, Pending>();
const listeners = new Set<(s: VerifierStatus) => void>();

function setStatus(next: VerifierStatus) {
  if (status === next) return;
  status = next;
  listeners.forEach((listener) => listener(next));
}

// Drops the worker, so a later call starts again from scratch.
function fail(reason: string) {
  clearTimeout(loadTimer);
  worker?.terminate();
  worker = null;
  const waiting = [...pending.values()];
  pending.clear();
  setStatus('failed');
  waiting.forEach(({ reject }) => reject(new Error(reason)));
}

function handleMessage({ data }: MessageEvent) {
  if (data?.type === 'status') {
    if (data.status === 'ready') {
      clearTimeout(loadTimer);
      setStatus('ready');
    } else {
      fail(data.error ?? 'The verifier failed to load.');
    }
    return;
  }
  const request = pending.get(data?.id);
  if (!request) return;
  pending.delete(data.id);
  if (data.result) request.resolve(data.result);
  else request.reject(new Error(data.error ?? 'The verifier returned no result.'));
}

export function preloadVerifier(): void {
  if (worker || typeof window === 'undefined') return;
  try {
    worker = new Worker(`${BASE_PATH}/verifier/worker.js`);
  } catch (error) {
    fail(error instanceof Error ? error.message : String(error));
    return;
  }
  worker.onmessage = handleMessage;
  worker.onerror = () => fail('The verifier worker crashed.');
  loadTimer = setTimeout(() => fail('The verifier took too long to load.'), LOAD_TIMEOUT_MS);
  setStatus('loading');
}

export function verifySpec(spec: VerificationSpec, keyed?: ChoiceKey): Promise<VerificationResult> {
  preloadVerifier();
  return new Promise((resolve, reject) => {
    if (!worker) {
      reject(new Error('The verifier is not available.'));
      return;
    }
    const id = ++nextId;
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, spec, keyed });
  });
}

export function getVerifierStatus(): VerifierStatus {
  return status;
}

export function subscribeVerifierStatus(cb: (s: VerifierStatus) => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}
