// Classic Web Worker that runs verify.py with SymPy on Pyodide. Served as is from public/.
// In: { id, spec, keyed }. Out: { id, result } or { id, error }, and { type: 'status', status }.
const PYODIDE_URL = 'https://cdn.jsdelivr.net/pyodide/v0.29.3/full/';

async function load() {
  importScripts(`${PYODIDE_URL}pyodide.js`);
  const pyodide = await self.loadPyodide({ indexURL: PYODIDE_URL });
  await pyodide.loadPackage('sympy');
  const response = await fetch(new URL('verify.py', self.location));
  if (!response.ok) throw new Error(`verify.py: HTTP ${response.status}`);
  // Under the default name "__main__", verify.py would run its command line and exit.
  const globals = pyodide.toPy({ __name__: 'verifier' });
  pyodide.runPython(await response.text(), { globals });
  return globals.get('verify_json');
}

const message = (error) => String((error && error.message) || error);

const ready = load();
ready.then(
  () => self.postMessage({ type: 'status', status: 'ready' }),
  (error) => self.postMessage({ type: 'status', status: 'failed', error: message(error) }),
);

self.onmessage = async ({ data }) => {
  const { id, spec, keyed } = data;
  try {
    const verifyJson = await ready;
    // undefined becomes Python None; null would not.
    const result = JSON.parse(verifyJson(JSON.stringify(spec), keyed || undefined));
    self.postMessage({ id, result });
  } catch (error) {
    self.postMessage({ id, error: message(error) });
  }
};
