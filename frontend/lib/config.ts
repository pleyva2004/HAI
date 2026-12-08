// Demo mode serves sample data from lib/demo instead of calling the backend.
// The GitHub Pages build sets NEXT_PUBLIC_DEMO_MODE=true; there is no backend there.
export const DEMO_MODE = process.env.NEXT_PUBLIC_DEMO_MODE === 'true';

export const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000';
