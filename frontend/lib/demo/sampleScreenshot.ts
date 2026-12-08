import { BASE_PATH, SAMPLE_SCREENSHOT_PATH } from '@/lib/config';

export async function loadSampleScreenshot(): Promise<File> {
  const response = await fetch(`${BASE_PATH}${SAMPLE_SCREENSHOT_PATH}`);
  if (!response.ok) throw new Error(`Sample screenshot request failed: ${response.status}`);
  const blob = await response.blob();
  return new File([blob], 'sample-question.png', { type: blob.type || 'image/png' });
}
