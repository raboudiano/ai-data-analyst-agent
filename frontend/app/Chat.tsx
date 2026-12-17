"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

type Step = { tool: string; args: Record<string, unknown>; result_preview: string };
type ChartSpec = {
  type: "bar" | "line"; title: string; x_label: string; y_label: string;
  points: { x: string; y: number }[];
};
type Turn = {
  question: string; answer?: string; steps?: Step[]; chart?: ChartSpec | null; error?: string;
};

const SUGGESTIONS = [
  "Describe this dataset",
  "What are the top 5 values by the main numeric column?",
  "Show a chart of the main numeric column by the main category",
];

function Chart({ spec }: { spec: ChartSpec }) {
  const W = 640, H = 260, L = 56, B = 56, T = 16, R = 12;
  const max = Math.max(...spec.points.map(p => p.y), 0) || 1;
  const min = Math.min(...spec.points.map(p => p.y), 0);
  const range = max - min || 1;
  const n = spec.points.length;
  const slot = (W - L - R) / n;
  const yOf = (v: number) => T + (H - T - B) * (1 - (v - min) / range);
  const fmt = (v: number) => Math.abs(v) >= 1000 ? v.toLocaleString("en", { maximumFractionDigits: 0 }) : String(Math.round(v * 100) / 100);
  return (
    <figure className="chart">
      <figcaption>{spec.title}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={spec.title}>
        {[0, 0.5, 1].map(t => {
          const v = min + range * t;
          return <g key={t}><line x1={L} x2={W - R} y1={yOf(v)} y2={yOf(v)} stroke="#242a3a" />
            <text x={L - 6} y={yOf(v) + 4} textAnchor="end" fontSize="10" fill="#9ba3b7">{fmt(v)}</text></g>;
        })}
        {spec.type === "bar" ? spec.points.map((p, i) => {
          const x = L + i * slot + slot * 0.15, w = slot * 0.7;
          const y0 = yOf(Math.max(0, min)), y1 = yOf(p.y);
          return <rect key={i} x={x} y={Math.min(y0, y1)} width={w} height={Math.abs(y0 - y1)} rx="3" fill="#a78bfa"><title>{`${p.x}: ${fmt(p.y)}`}</title></rect>;
        }) : <>
          <polyline fill="none" stroke="#a78bfa" strokeWidth="2.5" points={spec.points.map((p, i) => `${L + i * slot + slot / 2},${yOf(p.y)}`).join(" ")} />
          {spec.points.map((p, i) => <circle key={i} cx={L + i * slot + slot / 2} cy={yOf(p.y)} r="3.5" fill="#c4b5fd"><title>{`${p.x}: ${fmt(p.y)}`}</title></circle>)}
        </>}
        {spec.points.map((p, i) => (
          <text key={i} transform={`translate(${L + i * slot + slot / 2},${H - B + 14}) rotate(${n > 6 ? 35 : 0})`}
            textAnchor={n > 6 ? "start" : "middle"} fontSize="10" fill="#9ba3b7">{p.x.length > 14 ? p.x.slice(0, 13) + "…" : p.x}</text>
        ))}
      </svg>
      <small className="muted">{spec.x_label} → {spec.y_label}</small>
    </figure>
  );
}

export default function Chat({ fileId, fileName, fileType }: { fileId: string | null; fileName: string | null; fileType: string | null }) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);

  async function ask(q: string) {
    const text = q.trim();
    if (!text || busy) return;
    setBusy(true); setQuestion("");
    setTurns(t => [...t, { question: text }]);
    try {
      const r = await fetch(`${API}/api/v1/agent/chat`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: text, file_id: fileId }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data.detail ?? "The agent failed.");
      setTurns(t => t.map((x, i) => i === t.length - 1 ? { ...x, answer: data.answer, steps: data.steps, chart: data.chart } : x));
    } catch (e) {
      const msg = e instanceof Error ? e.message : "Backend connection failed.";
      setTurns(t => t.map((x, i) => i === t.length - 1 ? { ...x, error: msg } : x));
    } finally { setBusy(false); }
  }

  return (
    <section className="panel chat">
      <div className="section-heading">
        <div><p className="eyebrow">ASK THE AGENT</p><h2>Chat with your data</h2></div>
        <span className="muted">{fileName ? `File: ${fileName}` : "No file selected (documents only)"}</span>
      </div>
      {fileType === "tabular" && turns.length === 0 && (
        <div className="chips">{SUGGESTIONS.map(s => <button key={s} className="chip" onClick={() => void ask(s)}>{s}</button>)}</div>
      )}
      <div className="turns">
        {turns.map((t, i) => (
          <div key={i} className="turn">
            <p className="q">{t.question}</p>
            {!t.answer && !t.error && <p className="muted">Thinking… the agent is calling its tools.</p>}
            {t.error && <p className="err">{t.error}</p>}
            {t.answer && <p className="a">{t.answer}</p>}
            {t.chart && <Chart spec={t.chart} />}
            {t.steps && t.steps.length > 0 && (
              <details className="steps"><summary>{t.steps.length} tool call{t.steps.length > 1 ? "s" : ""} (how the answer was computed)</summary>
                {t.steps.map((s, j) => <div key={j} className="step"><code>{s.tool}({JSON.stringify(s.args)})</code><pre>{s.result_preview}</pre></div>)}
              </details>
            )}
          </div>
        ))}
      </div>
      <form className="ask" onSubmit={e => { e.preventDefault(); void ask(question); }}>
        <input value={question} onChange={e => setQuestion(e.target.value)} disabled={busy}
          placeholder={fileType === "pdf" ? "Ask a question about this PDF (index it first)…" : "Ask a question about your data…"} />
        <button className="upload-button" disabled={busy || !question.trim()}>{busy ? "…" : "Ask"}</button>
      </form>
    </section>
  );
}
