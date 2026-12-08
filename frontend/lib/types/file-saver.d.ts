// @types/file-saver is not installed.
declare module 'file-saver' {
  export function saveAs(data: Blob | string, filename?: string): void;
}
