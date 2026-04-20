import { useState, useRef, useCallback, useEffect } from "react";

const W = 560, H = 480;
const PAD = 40;
const LEARN_RATE = 0.05;
const EPOCH_DELAY = 60;

function rand(a, b) { return Math.random() * (b - a) + a; }
function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

function toCanvas(px, py) {
  return [PAD + px / 10 * (W - 2 * PAD), H - PAD - py / 10 * (H - 2 * PAD)];
}
function fromCanvas(cx, cy) {
  return [
    ((cx - PAD) / (W - 2 * PAD)) * 10,
    ((H - PAD - cy) / (H - 2 * PAD)) * 10,
  ];
}

const PRESETS = {
  none: { label: "Empty", data: [] },
  linear: {
    label: "Linearly Separable",
    data: [
      ...[...Array(8)].map(() => ({ x: rand(1, 4), y: rand(5, 9), c: 0 })),
      ...[...Array(8)].map(() => ({ x: rand(5, 9), y: rand(1, 5), c: 1 })),
    ],
  },
  cluster: {
    label: "Two Clusters",
    data: [
      ...[...Array(8)].map(() => ({ x: rand(1, 4), y: rand(1, 4), c: 0 })),
      ...[...Array(8)].map(() => ({ x: rand(6, 9), y: rand(6, 9), c: 1 })),
    ],
  },
  mixed: {
    label: "Overlapping",
    data: [
      ...[...Array(6)].map(() => ({ x: rand(2, 6), y: rand(4, 8), c: 0 })),
      ...[...Array(6)].map(() => ({ x: rand(4, 8), y: rand(2, 6), c: 1 })),
    ],
  },
};

function NeuronDiagram({ w1, w2, bias }) {
  return (
    <svg viewBox="0 0 260 160" style={{ width: "100%", maxWidth: 280, display: "block", margin: "0 auto" }}>
      <defs>
        <linearGradient id="ng" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#34d399" />
          <stop offset="100%" stopColor="#06b6d4" />
        </linearGradient>
        <filter id="glow">
          <feGaussianBlur stdDeviation="3" result="blur" />
          <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
        </filter>
      </defs>
      {/* inputs */}
      <circle cx="36" cy="48" r="16" fill="none" stroke="#94a3b8" strokeWidth="1.5" />
      <text x="36" y="52" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="'JetBrains Mono',monospace">x₁</text>
      <circle cx="36" cy="112" r="16" fill="none" stroke="#94a3b8" strokeWidth="1.5" />
      <text x="36" y="116" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="'JetBrains Mono',monospace">x₂</text>
      {/* bias */}
      <circle cx="130" cy="16" r="12" fill="none" stroke="#fbbf24" strokeWidth="1.2" strokeDasharray="3 2" />
      <text x="130" y="20" textAnchor="middle" fill="#fbbf24" fontSize="9" fontFamily="'JetBrains Mono',monospace">b</text>
      {/* lines */}
      <line x1="52" y1="48" x2="108" y2="76" stroke="#94a3b8" strokeWidth="1.2" />
      <line x1="52" y1="112" x2="108" y2="86" stroke="#94a3b8" strokeWidth="1.2" />
      <line x1="130" y1="28" x2="130" y2="62" stroke="#fbbf24" strokeWidth="1" strokeDasharray="3 2" />
      {/* weight labels */}
      <text x="74" y="56" fill="#67e8f9" fontSize="9" fontFamily="'JetBrains Mono',monospace">{w1.toFixed(3)}</text>
      <text x="74" y="108" fill="#67e8f9" fontSize="9" fontFamily="'JetBrains Mono',monospace">{w2.toFixed(3)}</text>
      <text x="146" y="24" fill="#fbbf24" fontSize="9" fontFamily="'JetBrains Mono',monospace">{bias.toFixed(3)}</text>
      {/* neuron */}
      <circle cx="130" cy="80" r="22" fill="url(#ng)" opacity="0.18" filter="url(#glow)" />
      <circle cx="130" cy="80" r="22" fill="none" stroke="url(#ng)" strokeWidth="2" />
      <text x="130" y="84" textAnchor="middle" fill="#e2e8f0" fontSize="10" fontFamily="'JetBrains Mono',monospace">Σ</text>
      {/* output */}
      <line x1="152" y1="80" x2="200" y2="80" stroke="#34d399" strokeWidth="1.5" markerEnd="url(#arrowG)" />
      <defs>
        <marker id="arrowG" markerWidth="8" markerHeight="6" refX="8" refY="3" orient="auto">
          <path d="M0,0 L8,3 L0,6" fill="#34d399" />
        </marker>
      </defs>
      <text x="216" y="84" textAnchor="middle" fill="#e2e8f0" fontSize="11" fontFamily="'JetBrains Mono',monospace">ŷ</text>
      {/* equation */}
      <text x="130" y="148" textAnchor="middle" fill="#94a3b8" fontSize="10" fontFamily="'JetBrains Mono',monospace">
        ŷ = w₁x₁ + w₂x₂ + b
      </text>
    </svg>
  );
}

export default function App() {
  const [points, setPoints] = useState([]);
  const [activeClass, setActiveClass] = useState(0);
  const [w1, setW1] = useState(rand(-1, 1));
  const [w2, setW2] = useState(rand(-1, 1));
  const [bias, setBias] = useState(rand(-1, 1));
  const [training, setTraining] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [loss, setLoss] = useState(null);
  const [accuracy, setAccuracy] = useState(null);
  const [history, setHistory] = useState([]);
  const trainRef = useRef(false);
  const weightsRef = useRef({ w1, w2, bias });

  useEffect(() => { weightsRef.current = { w1, w2, bias }; }, [w1, w2, bias]);

  const handleCanvasClick = useCallback((e) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scaleX = W / rect.width;
    const scaleY = H / rect.height;
    const cx = (e.clientX - rect.left) * scaleX;
    const cy = (e.clientY - rect.top) * scaleY;
    const [px, py] = fromCanvas(cx, cy);
    if (px < 0 || px > 10 || py < 0 || py > 10) return;
    setPoints((p) => [...p, { x: px, y: py, c: activeClass }]);
  }, [activeClass]);

  const reset = () => {
    trainRef.current = false;
    setTraining(false);
    setPoints([]);
    setW1(rand(-1, 1));
    setW2(rand(-1, 1));
    setBias(rand(-1, 1));
    setEpoch(0);
    setLoss(null);
    setAccuracy(null);
    setHistory([]);
  };

  const loadPreset = (key) => {
    trainRef.current = false;
    setTraining(false);
    setPoints(PRESETS[key].data.map((d) => ({ ...d })));
    const nw1 = rand(-1, 1), nw2 = rand(-1, 1), nb = rand(-1, 1);
    setW1(nw1); setW2(nw2); setBias(nb);
    setEpoch(0); setLoss(null); setAccuracy(null); setHistory([]);
  };

  const trainStep = useCallback(() => {
    if (!trainRef.current) return;
    setPoints((pts) => {
      if (pts.length < 2) { trainRef.current = false; setTraining(false); return pts; }
      let { w1: cw1, w2: cw2, bias: cb } = weightsRef.current;
      let totalLoss = 0;
      let correct = 0;
      // mini-batch gradient descent (full batch)
      let dw1 = 0, dw2 = 0, db = 0;
      for (const p of pts) {
        const z = cw1 * p.x + cw2 * p.y + cb;
        const pred = sigmoid(z);
        const err = pred - p.c;
        dw1 += err * p.x;
        dw2 += err * p.y;
        db += err;
        totalLoss += -(p.c * Math.log(pred + 1e-9) + (1 - p.c) * Math.log(1 - pred + 1e-9));
        if ((pred >= 0.5 ? 1 : 0) === p.c) correct++;
      }
      const n = pts.length;
      cw1 -= LEARN_RATE * dw1 / n;
      cw2 -= LEARN_RATE * dw2 / n;
      cb -= LEARN_RATE * db / n;
      setW1(cw1); setW2(cw2); setBias(cb);
      const avgLoss = totalLoss / n;
      const acc = correct / n;
      setLoss(avgLoss);
      setAccuracy(acc);
      setEpoch((e) => e + 1);
      setHistory((h) => {
        const next = [...h, avgLoss];
        return next.length > 120 ? next.slice(-120) : next;
      });
      return pts;
    });
    setTimeout(trainStep, EPOCH_DELAY);
  }, []);

  const toggleTrain = () => {
    if (training) {
      trainRef.current = false;
      setTraining(false);
    } else {
      trainRef.current = true;
      setTraining(true);
      setTimeout(trainStep, EPOCH_DELAY);
    }
  };

  // decision boundary line: w1*x + w2*y + b = 0 => y = -(w1*x + b) / w2
  const linePoints = (() => {
    if (Math.abs(w2) < 1e-8 && Math.abs(w1) < 1e-8) return null;
    const pts = [];
    if (Math.abs(w2) > 1e-8) {
      for (let xi = -1; xi <= 11; xi += 0.5) {
        const yi = -(w1 * xi + bias) / w2;
        pts.push(toCanvas(xi, yi));
      }
    } else {
      const xb = -bias / w1;
      pts.push(toCanvas(xb, -1));
      pts.push(toCanvas(xb, 11));
    }
    return pts;
  })();

  // background shading
  const GRID = 28;
  const bgCells = [];
  for (let i = 0; i < GRID; i++) {
    for (let j = 0; j < GRID; j++) {
      const px = (i + 0.5) / GRID * 10;
      const py = (j + 0.5) / GRID * 10;
      const z = w1 * px + w2 * py + bias;
      const prob = sigmoid(z);
      const [cx, cy] = toCanvas(px, py);
      const cw = (W - 2 * PAD) / GRID;
      const ch = (H - 2 * PAD) / GRID;
      const color = prob >= 0.5
        ? `rgba(251,146,60,${0.06 + (prob - 0.5) * 0.28})`
        : `rgba(56,189,248,${0.06 + (0.5 - prob) * 0.28})`;
      bgCells.push(
        <rect key={`${i}-${j}`} x={cx - cw / 2} y={cy - ch / 2} width={cw} height={ch} fill={color} />
      );
    }
  }

  // Loss mini-chart
  const lossChart = history.length > 1 ? (() => {
    const maxL = Math.max(...history, 0.01);
    const cw = 220, ch = 60;
    const step = cw / (history.length - 1);
    const pathD = history.map((v, i) => {
      const x = i * step;
      const y = ch - (v / maxL) * (ch - 4) - 2;
      return `${i === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return (
      <svg viewBox={`0 0 ${cw} ${ch}`} style={{ width: "100%", height: 60, display: "block" }}>
        <path d={pathD} fill="none" stroke="#f472b6" strokeWidth="1.5" />
      </svg>
    );
  })() : null;

  const font = "'JetBrains Mono', 'Fira Code', 'SF Mono', monospace";

  return (
    <div style={{
      minHeight: "100vh", background: "#0c0f1a",
      fontFamily: font, color: "#e2e8f0", padding: "24px 12px",
      display: "flex", justifyContent: "center",
    }}>
      <div style={{ maxWidth: 920, width: "100%" }}>
        {/* Header */}
        <div style={{ textAlign: "center", marginBottom: 20 }}>
          <h1 style={{
            fontSize: 22, fontWeight: 700, letterSpacing: 1.5,
            background: "linear-gradient(135deg, #34d399, #06b6d4, #a78bfa)",
            WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent",
            margin: 0,
          }}>
            SINGLE NEURON CLASSIFIER
          </h1>
          <p style={{ fontSize: 11, color: "#64748b", margin: "6px 0 0" }}>
            Click the grid to place points · Train to find the linear decision boundary
          </p>
        </div>

        <div style={{ display: "flex", gap: 20, flexWrap: "wrap", justifyContent: "center" }}>
          {/* Canvas */}
          <div>
            <svg
              viewBox={`0 0 ${W} ${H}`}
              style={{
                width: "100%", maxWidth: W, height: "auto",
                cursor: "crosshair", borderRadius: 12,
                background: "#111827",
                border: "1px solid #1e293b",
                boxShadow: "0 0 40px rgba(6,182,212,0.06)",
              }}
              onClick={handleCanvasClick}
            >
              {/* bg shading */}
              {bgCells}
              {/* grid */}
              {[...Array(11)].map((_, i) => {
                const [gx, gy] = toCanvas(i, 0);
                const [, gy2] = toCanvas(i, 10);
                return <line key={`v${i}`} x1={gx} y1={gy} x2={gx} y2={gy2} stroke="#1e293b" strokeWidth={i === 0 || i === 10 ? 1.2 : 0.5} />;
              })}
              {[...Array(11)].map((_, i) => {
                const [gx, gy] = toCanvas(0, i);
                const [gx2] = toCanvas(10, i);
                return <line key={`h${i}`} x1={gx} y1={gy} x2={gx2} y2={gy} stroke="#1e293b" strokeWidth={i === 0 || i === 10 ? 1.2 : 0.5} />;
              })}
              {/* axis labels */}
              {[0, 2, 4, 6, 8, 10].map((v) => {
                const [lx, ly] = toCanvas(v, 0);
                return <text key={`xl${v}`} x={lx} y={ly + 16} textAnchor="middle" fill="#475569" fontSize="9" fontFamily={font}>{v}</text>;
              })}
              {[0, 2, 4, 6, 8, 10].map((v) => {
                const [lx, ly] = toCanvas(0, v);
                return <text key={`yl${v}`} x={lx - 12} y={ly + 4} textAnchor="middle" fill="#475569" fontSize="9" fontFamily={font}>{v}</text>;
              })}
              {/* decision boundary */}
              {linePoints && (
                <polyline
                  points={linePoints.map(([x, y]) => `${x},${y}`).join(" ")}
                  fill="none" stroke="#f472b6" strokeWidth="2.5"
                  strokeDasharray="8 4"
                  clipPath="url(#plotClip)"
                  style={{ filter: "drop-shadow(0 0 6px rgba(244,114,182,0.5))" }}
                />
              )}
              <defs>
                <clipPath id="plotClip">
                  <rect x={PAD} y={PAD} width={W - 2 * PAD} height={H - 2 * PAD} />
                </clipPath>
              </defs>
              {/* points */}
              {points.map((p, i) => {
                const [cx, cy] = toCanvas(p.x, p.y);
                const isClassA = p.c === 0;
                return (
                  <g key={i}>
                    <circle cx={cx} cy={cy} r="9" fill={isClassA ? "#38bdf8" : "#fb923c"} opacity="0.2" />
                    <circle cx={cx} cy={cy} r="5.5"
                      fill={isClassA ? "#38bdf8" : "#fb923c"}
                      stroke={isClassA ? "#7dd3fc" : "#fdba74"} strokeWidth="1.2"
                    />
                    {!isClassA && (
                      <>
                        <line x1={cx - 3} y1={cy - 3} x2={cx + 3} y2={cy + 3} stroke="#fff" strokeWidth="1.3" />
                        <line x1={cx + 3} y1={cy - 3} x2={cx - 3} y2={cy + 3} stroke="#fff" strokeWidth="1.3" />
                      </>
                    )}
                  </g>
                );
              })}
              {/* legend */}
              <circle cx={PAD + 10} cy={PAD + 14} r="5" fill="#38bdf8" />
              <text x={PAD + 20} y={PAD + 18} fill="#94a3b8" fontSize="10" fontFamily={font}>Class 0</text>
              <circle cx={PAD + 80} cy={PAD + 14} r="5" fill="#fb923c" />
              <line x1={PAD + 77} y1={PAD + 11} x2={PAD + 83} y2={PAD + 17} stroke="#fff" strokeWidth="1" />
              <line x1={PAD + 83} y1={PAD + 11} x2={PAD + 77} y2={PAD + 17} stroke="#fff" strokeWidth="1" />
              <text x={PAD + 90} y={PAD + 18} fill="#94a3b8" fontSize="10" fontFamily={font}>Class 1</text>
            </svg>
          </div>

          {/* Controls panel */}
          <div style={{ flex: "1 1 260px", minWidth: 240, maxWidth: 320, display: "flex", flexDirection: "column", gap: 14 }}>
            {/* Class selector */}
            <div style={{ background: "#111827", borderRadius: 10, border: "1px solid #1e293b", padding: "12px 14px" }}>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 8 }}>Brush Class</div>
              <div style={{ display: "flex", gap: 8 }}>
                {[0, 1].map((c) => (
                  <button key={c} onClick={() => setActiveClass(c)} style={{
                    flex: 1, padding: "8px 0", borderRadius: 8, fontSize: 12,
                    fontFamily: font, fontWeight: 600, cursor: "pointer",
                    border: activeClass === c ? `2px solid ${c === 0 ? "#38bdf8" : "#fb923c"}` : "2px solid #1e293b",
                    background: activeClass === c ? (c === 0 ? "rgba(56,189,248,0.12)" : "rgba(251,146,60,0.12)") : "#0c0f1a",
                    color: c === 0 ? "#38bdf8" : "#fb923c",
                    transition: "all 0.2s",
                  }}>
                    {c === 0 ? "● Class 0" : "✕ Class 1"}
                  </button>
                ))}
              </div>
            </div>

            {/* Presets */}
            <div style={{ background: "#111827", borderRadius: 10, border: "1px solid #1e293b", padding: "12px 14px" }}>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 8 }}>Presets</div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                {Object.entries(PRESETS).filter(([k]) => k !== "none").map(([k, v]) => (
                  <button key={k} onClick={() => loadPreset(k)} style={{
                    padding: "6px 10px", borderRadius: 6, fontSize: 10,
                    fontFamily: font, cursor: "pointer", border: "1px solid #334155",
                    background: "#0c0f1a", color: "#94a3b8", transition: "all 0.2s",
                  }}>
                    {v.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Neuron diagram */}
            <div style={{ background: "#111827", borderRadius: 10, border: "1px solid #1e293b", padding: "12px 14px" }}>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 4 }}>Neuron</div>
              <NeuronDiagram w1={w1} w2={w2} bias={bias} />
            </div>

            {/* Stats */}
            <div style={{ background: "#111827", borderRadius: 10, border: "1px solid #1e293b", padding: "12px 14px" }}>
              <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: 1.2, marginBottom: 8 }}>Training Stats</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <div>
                  <div style={{ fontSize: 9, color: "#475569" }}>Epoch</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#a78bfa" }}>{epoch}</div>
                </div>
                <div>
                  <div style={{ fontSize: 9, color: "#475569" }}>Points</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#67e8f9" }}>{points.length}</div>
                </div>
                <div>
                  <div style={{ fontSize: 9, color: "#475569" }}>Loss</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#f472b6" }}>{loss !== null ? loss.toFixed(4) : "—"}</div>
                </div>
                <div>
                  <div style={{ fontSize: 9, color: "#475569" }}>Accuracy</div>
                  <div style={{ fontSize: 16, fontWeight: 700, color: "#34d399" }}>{accuracy !== null ? (accuracy * 100).toFixed(1) + "%" : "—"}</div>
                </div>
              </div>
              {lossChart && (
                <div style={{ marginTop: 8 }}>
                  <div style={{ fontSize: 9, color: "#475569", marginBottom: 2 }}>Loss curve</div>
                  {lossChart}
                </div>
              )}
            </div>

            {/* Equation */}
            <div style={{
              background: "#111827", borderRadius: 10, border: "1px solid #1e293b", padding: "10px 14px",
              fontSize: 11, color: "#94a3b8", textAlign: "center", lineHeight: 1.7,
            }}>
              <span style={{ color: "#f472b6" }}>Decision boundary:</span><br />
              <span style={{ color: "#67e8f9" }}>{w1.toFixed(3)}</span>·x₁ +{" "}
              <span style={{ color: "#67e8f9" }}>{w2.toFixed(3)}</span>·x₂ +{" "}
              <span style={{ color: "#fbbf24" }}>{bias.toFixed(3)}</span> = 0
            </div>

            {/* Action buttons */}
            <div style={{ display: "flex", gap: 8 }}>
              <button onClick={toggleTrain} disabled={points.length < 2} style={{
                flex: 1, padding: "10px 0", borderRadius: 8, fontSize: 12,
                fontFamily: font, fontWeight: 700, cursor: points.length < 2 ? "not-allowed" : "pointer",
                border: "none",
                background: training
                  ? "linear-gradient(135deg, #dc2626, #f87171)"
                  : "linear-gradient(135deg, #059669, #34d399)",
                color: "#fff",
                opacity: points.length < 2 ? 0.4 : 1,
                transition: "all 0.3s",
                letterSpacing: 0.8,
              }}>
                {training ? "■ STOP" : "▶ TRAIN"}
              </button>
              <button onClick={reset} style={{
                padding: "10px 16px", borderRadius: 8, fontSize: 12,
                fontFamily: font, fontWeight: 600, cursor: "pointer",
                border: "1px solid #334155", background: "#0c0f1a", color: "#94a3b8",
                transition: "all 0.2s", letterSpacing: 0.5,
              }}>
                RESET
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
