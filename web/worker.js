// Runs the GridPilot Python package inside the browser, off the main thread.

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const MODULES = ["__init__.py", "world.py", "agents.py", "training.py", "session.py"];

async function boot() {
  postMessage({ status: "Loading Python for the browser…" });
  const { loadPyodide } = await import(`${PYODIDE}pyodide.mjs`);
  const python = await loadPyodide({ indexURL: PYODIDE });
  postMessage({ status: "Loading NumPy…" });
  await python.loadPackage("numpy");
  postMessage({ status: "Loading GridPilot…" });
  python.FS.mkdirTree("gridpilot");
  for (const name of MODULES) {
    const response = await fetch(`gridpilot/${name}`);
    if (!response.ok) throw new Error(`could not load gridpilot/${name} (${response.status})`);
    python.FS.writeFile(`gridpilot/${name}`, await response.text());
  }
  return python.runPython("from gridpilot.session import Session\nSession()");
}

const ready = boot();
ready.then(() => postMessage({ ready: true }), (error) => postMessage({ failed: String(error.message ?? error) }));

onmessage = async ({ data }) => {
  try {
    const session = await ready;
    postMessage({ id: data.id, reply: JSON.parse(session.handle_json(JSON.stringify(data.command))) });
  } catch (error) {
    postMessage({ id: data.id, reply: { ok: false, error: String(error.message ?? error) } });
  }
};
