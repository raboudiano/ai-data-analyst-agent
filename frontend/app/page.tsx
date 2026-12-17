"use client";

import { useEffect, useState } from "react";
import Chat from "./Chat";

type RecordItem = {
  file_id: string; filename: string; file_type: string; size_bytes: number; uploaded_at: string;
  content_metadata: {
    row_count?: number; column_count?: number; page_count?: number; pages_with_text?: number;
    text_character_count?: number;
    columns?: { name: string; dtype: string; null_count: number; unique_count: number }[];
    preview?: Record<string, unknown>[]; sheet_names?: string[] | null;
  };
};
const API = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";
const size = (n: number) => n < 1048576 ? `${(n/1024).toFixed(1)} KB` : `${(n/1048576).toFixed(2)} MB`;

export default function Home() {
  const [items, setItems] = useState<RecordItem[]>([]);
  const [selected, setSelected] = useState<RecordItem | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  async function refresh() {
    try {
      const r = await fetch(`${API}/api/v1/uploads`);
      if (!r.ok) throw new Error("Could not load files. Check that FastAPI is running.");
      const data = await r.json(); setItems(data.items);
    } catch (e) { setMessage(e instanceof Error ? e.message : "Backend connection failed."); }
  }
  useEffect(() => { void refresh(); }, []);
  async function upload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0]; if (!file) return;
    setBusy(true); setMessage("");
    const body = new FormData(); body.append("file", file);
    try {
      const r = await fetch(`${API}/api/v1/uploads`, { method: "POST", body });
      const data = await r.json(); if (!r.ok) throw new Error(data.detail ?? "Upload failed.");
      setMessage(`Processed ${data.filename}`); await refresh(); setSelected(data);
    } catch (err) { setMessage(err instanceof Error ? err.message : "Upload failed."); }
    finally { setBusy(false); e.target.value = ""; }
  }
  async function indexFile(id: string) {
    setMessage("Indexing for document search…");
    try {
      const r = await fetch(`${API}/api/v1/rag/index/${id}`, { method: "POST" });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail ?? "Indexing failed.");
      setMessage(`Indexed ${data.chunks_indexed} chunks from ${data.filename}.`);
    } catch (err) { setMessage(err instanceof Error ? err.message : "Indexing failed."); }
  }
  async function remove(id: string) {
    const r = await fetch(`${API}/api/v1/uploads/${id}`, { method: "DELETE" });
    if (r.ok) { setItems(old => old.filter(x => x.file_id !== id)); if (selected?.file_id === id) setSelected(null); setMessage("File deleted."); }
    else setMessage("Could not delete file.");
  }
  return <main className="shell">
    <nav className="nav"><div className="brand"><span className="brand-mark">A</span> Analyst Agent</div><span className="status">● Agent ready</span></nav>
    <section className="hero"><p className="eyebrow">DATA WORKSPACE</p><h1>Bring your data.<br/><span>Find the insight.</span></h1>
      <p className="intro">Upload a CSV, Excel or PDF file, click it to select it, then ask questions in plain language. The agent uses safe tools to compute answers and cites PDF sources.</p>
      <label className="upload-button">{busy ? "Processing…" : "+ Upload a file"}<input type="file" accept=".csv,.xlsx,.xls,.pdf" onChange={upload} disabled={busy}/></label>
      <p className="hint">CSV · XLSX · XLS · PDF · Maximum 20 MB</p>{message && <p className="message" role="status">{message}</p>}
    </section>
    <section className="panel"><div className="section-heading"><div><p className="eyebrow">YOUR FILES</p><h2>Ingestion library</h2></div><span className="muted">{items.length} files</span></div>
      {items.length === 0 ? <div className="empty">No files yet. Upload a dataset or PDF to begin.</div> :
      <div className="file-list">{items.map(x => <article className="file-row" key={x.file_id}>
        <button className="file-info" onClick={() => setSelected(x)}><span className="file-icon">{x.file_type === "pdf" ? "PDF" : "DATA"}</span><span><strong>{x.filename}</strong><small>{size(x.size_bytes)} · {new Date(x.uploaded_at).toLocaleString()}</small></span></button>
        <span className="row-actions"><button className="delete" onClick={() => void indexFile(x.file_id)}>Index for search</button><button className="delete" onClick={() => void remove(x.file_id)}>Delete</button></span>
      </article>)}</div>}
    </section>
    <Chat fileId={selected?.file_id ?? null} fileName={selected?.filename ?? null} fileType={selected?.file_type ?? null} />
    {selected && <section className="panel"><div className="section-heading"><div><p className="eyebrow">FILE PROFILE</p><h2>{selected.filename}</h2></div><button className="delete" onClick={() => setSelected(null)}>Close</button></div>
      {selected.file_type === "tabular" ? <>
        <div className="stats"><div><small>Rows</small><strong>{selected.content_metadata.row_count}</strong></div><div><small>Columns</small><strong>{selected.content_metadata.column_count}</strong></div><div><small>Sheets</small><strong>{selected.content_metadata.sheet_names?.length ?? 1}</strong></div></div>
        <h3>Column metadata</h3><div className="table-wrap"><table><thead><tr><th>Column</th><th>Type</th><th>Nulls</th><th>Unique</th></tr></thead><tbody>{selected.content_metadata.columns?.map(c => <tr key={c.name}><td>{c.name}</td><td>{c.dtype}</td><td>{c.null_count}</td><td>{c.unique_count}</td></tr>)}</tbody></table></div>
        <h3>Preview — first 10 rows</h3><div className="table-wrap"><table><thead><tr>{Object.keys(selected.content_metadata.preview?.[0] ?? {}).map(k => <th key={k}>{k}</th>)}</tr></thead><tbody>{selected.content_metadata.preview?.map((row,i) => <tr key={i}>{Object.values(row).map((v,j) => <td key={j}>{String(v ?? "—")}</td>)}</tr>)}</tbody></table></div>
      </> : <div className="stats"><div><small>Pages</small><strong>{selected.content_metadata.page_count}</strong></div><div><small>Pages with text</small><strong>{selected.content_metadata.pages_with_text}</strong></div><div><small>Characters</small><strong>{selected.content_metadata.text_character_count}</strong></div></div>}
    </section>}
    <footer><span>AI Data Analyst Agent</span><span>FastAPI · LangGraph · Qdrant · Pandas · Next.js</span></footer>
  </main>;
}
