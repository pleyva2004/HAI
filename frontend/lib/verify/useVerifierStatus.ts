'use client';

import { useSyncExternalStore } from 'react';
import { getVerifierStatus, subscribeVerifierStatus, type VerifierStatus } from './client';

// The static export pre-renders with no worker, hence 'idle' on the server.
const getServerStatus = (): VerifierStatus => 'idle';

export function useVerifierStatus(): VerifierStatus {
  return useSyncExternalStore(subscribeVerifierStatus, getVerifierStatus, getServerStatus);
}
