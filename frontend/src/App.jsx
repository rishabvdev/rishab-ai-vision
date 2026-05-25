/* Created by Rishab Vishwakarma */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import { AnimatePresence, motion } from "framer-motion";
import "./App.css";

const API_BASE = "http://127.0.0.1:8000";
const BOOT_LINES = [
  "Rishab AI Vision System initializing",
  "CPU inference profile: Intel UHD 620 optimized",
  "YOLOv8s detector handshake",
  "Phi-3 Mini reasoning channel prepared",
  "Camera matrix synchronization online",
];

function confidenceTone(value) {
  if (value >= 85) return "high";
  if (value >= 65) return "mid";
  return "low";
}

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const busyRef = useRef(false);

  const [booting, setBooting] = useState(true);
  const [bootStep, setBootStep] = useState(0);
  const [detections, setDetections] = useState([]);
  const [metrics, setMetrics] = useState({});
  const [system, setSystem] = useState(null);
  const [sessionId, setSessionId] = useState("");
  const [browserCameras, setBrowserCameras] = useState([]);
  const [backendCameras, setBackendCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState("");
  const [error, setError] = useState("");
  const [processing, setProcessing] = useState(false);

  const terminalLines = useMemo(
    () => [
      "Created by Rishab Vishwakarma",
      system?.model || "Vision model awaiting backend status",
      metrics.blip_scene_caption || "BLIP scene caption stream pending",
      sessionId ? `Session ${sessionId}` : "Session will bind on first detection",
    ],
    [metrics.blip_scene_caption, sessionId, system?.model],
  );

  useEffect(() => {
    const timer = setInterval(() => {
      setBootStep((step) => {
        if (step >= BOOT_LINES.length - 1) {
          clearInterval(timer);
          setTimeout(() => setBooting(false), 700);
          return step;
        }
        return step + 1;
      });
    }, 520);
    return () => clearInterval(timer);
  }, []);

  const loadSystem = useCallback(async () => {
    try {
      const [statusResponse, cameraResponse] = await Promise.all([
        axios.get(`${API_BASE}/status`),
        axios.get(`${API_BASE}/cameras`),
      ]);
      setSystem(statusResponse.data);
      setBackendCameras(cameraResponse.data.cameras || []);
    } catch (requestError) {
      setError(`Backend offline: ${requestError.message}`);
    }
  }, []);

  const loadBrowserCameras = useCallback(async () => {
    try {
      await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter((device) => device.kind === "videoinput");
      setBrowserCameras(cameras);
      setSelectedCamera((current) => current || cameras[0]?.deviceId || "");
    } catch (cameraError) {
      setError(`Camera permission required: ${cameraError.message}`);
    }
  }, []);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  }, []);

  const startCamera = useCallback(async () => {
    if (!selectedCamera) return;
    stopStream();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          deviceId: { exact: selectedCamera },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
      setError("");
    } catch (cameraError) {
      setError(`Unable to open selected camera: ${cameraError.message}`);
    }
  }, [selectedCamera, stopStream]);

  useEffect(() => {
    loadSystem();
    loadBrowserCameras();
    return stopStream;
  }, [loadBrowserCameras, loadSystem, stopStream]);

  useEffect(() => {
    startCamera();
  }, [startCamera]);

  const detectFrame = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current || busyRef.current) return;
    if (!videoRef.current.videoWidth || !videoRef.current.videoHeight) return;

    busyRef.current = true;
    setProcessing(true);

    const canvas = canvasRef.current;
    const context = canvas.getContext("2d");
    canvas.width = videoRef.current.videoWidth;
    canvas.height = videoRef.current.videoHeight;
    context.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

    try {
      const response = await axios.post(`${API_BASE}/detect`, {
        image: canvas.toDataURL("image/jpeg", 0.82),
        camera_source:
          browserCameras.find((camera) => camera.deviceId === selectedCamera)?.label || "browser-webcam",
        session_id: sessionId || undefined,
      });
      setDetections(response.data.detections || []);
      setMetrics(response.data.metrics || {});
      setSessionId(response.data.session_id);
      setSystem((current) => ({ ...(current || {}), model: response.data.model_status }));
      setError("");
    } catch (requestError) {
      setError(`Detection pipeline error: ${requestError.message}`);
    } finally {
      busyRef.current = false;
      setProcessing(false);
    }
  }, [browserCameras, selectedCamera, sessionId]);

  useEffect(() => {
    const interval = setInterval(detectFrame, 1400);
    return () => clearInterval(interval);
  }, [detectFrame]);

  const exportUrl = sessionId ? `${API_BASE}/export/session/${sessionId}` : "";
  const reportUrl = sessionId ? `${API_BASE}/export/report/${sessionId}` : "";

  return (
    <main className="app-shell">
      <AnimatePresence>
        {booting && (
          <motion.section
            className="boot-screen"
            initial={{ opacity: 1 }}
            exit={{ opacity: 0, transition: { duration: 0.65 } }}
          >
            <motion.div className="boot-core" animate={{ scale: [1, 1.04, 1] }} transition={{ repeat: Infinity, duration: 1.8 }}>
              <span>RA</span>
            </motion.div>
            <div className="boot-copy">
              <p>Created by Rishab Vishwakarma</p>
              <h1>Rishab AI Vision System</h1>
              <div className="boot-terminal">
                {BOOT_LINES.slice(0, bootStep + 1).map((line) => (
                  <motion.div key={line} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
                    {">"} {line}
                  </motion.div>
                ))}
              </div>
            </div>
          </motion.section>
        )}
      </AnimatePresence>

      <aside className="sidebar glass-panel">
        <div className="brand-mark">RA</div>
        <div>
          <p className="eyebrow">Created by</p>
          <h2>Rishab Vishwakarma</h2>
        </div>
        <nav>
          <span className="active">Vision Core</span>
          <span>AI Reasoning</span>
          <span>Session Logs</span>
          <span>Exports</span>
        </nav>
        <div className="system-pill">
          <span className="pulse" />
          {system?.status || "syncing"}
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar glass-panel">
          <div>
            <p className="eyebrow">Production AI Dashboard</p>
            <h1>Rishab AI Vision System</h1>
          </div>
          <div className="topbar-actions">
            <select value={selectedCamera} onChange={(event) => setSelectedCamera(event.target.value)}>
              {browserCameras.map((camera, index) => (
                <option key={camera.deviceId} value={camera.deviceId}>
                  {camera.label || `Camera ${index + 1}`}
                </option>
              ))}
            </select>
            <a className={!sessionId ? "disabled" : ""} href={exportUrl}>JSON</a>
            <a className={!sessionId ? "disabled" : ""} href={reportUrl}>Report</a>
          </div>
        </header>

        <section className="dashboard-grid">
          <motion.div className="vision-stage glass-panel" initial={{ opacity: 0, y: 18 }} animate={{ opacity: 1, y: 0 }}>
            <div className="stage-header">
              <span className={processing ? "scanner-dot active" : "scanner-dot"} />
              <span>{processing ? "Analyzing frame" : "Live camera feed"}</span>
              <span>{Math.round(metrics.latency_ms || 0)} ms</span>
            </div>
            <div className="video-frame">
              <video ref={videoRef} autoPlay playsInline muted />
              <canvas ref={canvasRef} />
              <div className="scan-line" />
              {detections.map((item) => {
                const [x1, y1, x2, y2] = item.bbox;
                const width = metrics.frame_width || 1;
                const height = metrics.frame_height || 1;
                return (
                  <motion.div
                    className="bbox"
                    key={item.id}
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    style={{
                      left: `${(x1 / width) * 100}%`,
                      top: `${(y1 / height) * 100}%`,
                      width: `${((x2 - x1) / width) * 100}%`,
                      height: `${((y2 - y1) / height) * 100}%`,
                    }}
                  >
                    <span>{item.object}</span>
                  </motion.div>
                );
              })}
            </div>
            {error && <div className="error-strip">{error}</div>}
          </motion.div>

          <div className="right-rail">
            <section className="glass-panel metric-grid">
              <div>
                <span>{detections.length}</span>
                <p>Objects</p>
              </div>
              <div>
                <span>{metrics.active_tracks || 0}</span>
                <p>Tracks</p>
              </div>
              <div>
                <span>{backendCameras.filter((camera) => camera.available).length}</span>
                <p>Inputs</p>
              </div>
            </section>

            <section className="glass-panel terminal-panel">
              <p className="eyebrow">Startup Terminal</p>
              {terminalLines.map((line) => (
                <div key={line}>{">"} {line}</div>
              ))}
            </section>
          </div>
        </section>

        <section className="detection-panel">
          <div className="section-title">
            <p className="eyebrow">AI Analysis</p>
            <h2>Live Detection Intelligence</h2>
          </div>
          <div className="cards">
            <AnimatePresence mode="popLayout">
              {detections.length === 0 ? (
                <motion.article className="detection-card glass-panel empty" initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
                  Awaiting high-confidence objects
                </motion.article>
              ) : (
                detections.map((item) => (
                  <motion.article
                    className="detection-card glass-panel"
                    key={item.id}
                    layout
                    initial={{ opacity: 0, y: 18 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -12 }}
                  >
                    <div className="card-head">
                      <div>
                        <p className="eyebrow">Object</p>
                        <h3>{item.object}</h3>
                      </div>
                      <div className={`confidence ${confidenceTone(item.confidence_percent)}`}>
                        <svg viewBox="0 0 40 40">
                          <circle cx="20" cy="20" r="16" />
                          <circle
                            cx="20"
                            cy="20"
                            r="16"
                            style={{ strokeDashoffset: 100 - item.confidence_percent }}
                          />
                        </svg>
                        <span>{item.confidence_percent}%</span>
                      </div>
                    </div>
                    <dl>
                      <div><dt>Material</dt><dd>{item.likely_material}</dd></div>
                      <div><dt>Category</dt><dd>{item.category}</dd></div>
                      <div><dt>Description</dt><dd>{item.description}</dd></div>
                    </dl>
                    <p className="analysis">{item.ai_reasoning_summary}</p>
                  </motion.article>
                ))
              )}
            </AnimatePresence>
          </div>
        </section>
      </section>
    </main>
  );
}
