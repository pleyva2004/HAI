// Demo mode serves sample data from lib/demo instead of calling the backend.
// The GitHub Pages build sets NEXT_PUBLIC_DEMO_MODE=true; there is no backend there.
export const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE === 'true';

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';

// Files in public/ must be fetched with the base path the site is served under (/HAI on Pages).
export const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

export const SAMPLE_SCREENSHOT_PATH = '/samples/sample-question.png';
