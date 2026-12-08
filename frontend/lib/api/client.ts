import axios from 'axios';
import { API_BASE_URL } from '@/lib/config';

// No default Content-Type: axios must pick it per request so FormData stays multipart.
export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  // Generation runs several LLM calls in one request.
  timeout: 120_000,
});

// FastAPI sends `detail` as a string for HTTPException and as a list for 422s.
function readDetail(detail: unknown): string | null {
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item: { loc?: (string | number)[]; msg?: string }) =>
        [item.loc?.slice(1).join('.'), item.msg].filter(Boolean).join(': ')
      )
      .join('; ');
  }
  return null;
}

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    if (axios.isAxiosError(error)) {
      const detail = readDetail(error.response?.data?.detail);
      return Promise.reject(new Error(detail || error.message));
    }
    return Promise.reject(error);
  }
);
