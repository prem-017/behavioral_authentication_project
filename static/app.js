let timer = null;
let mode = null;
let profiles = [];
let activeProfileId = null;
let activeWindowSize = 256;
let isLocked = false;
let consecutiveAnomalies = 0;
const ANOMALY_LOCK_THRESHOLD = 1;

const featureLabels = {
  accel_magnitude_mean: "Acceleration Magnitude Mean",
  accel_magnitude_std: "Acceleration Magnitude Variation",
  gyro_magnitude_mean: "Gyroscope Magnitude Mean",
  gyro_magnitude_std: "Gyroscope Magnitude Variation",
  accel_jerk_rms: "Acceleration Jerk RMS",
  accelerometer_missing: "Accelerometer Missing",
  gyroscope_missing: "Gyroscope Missing"
};

function log(message) {
  const el = document.getElementById("log");
  const line = document.createElement("div");
  line.className = "log-line";
  line.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
  el.prepend(line);
}

function authHeaders() {
  const headers = {};
  if (window.BEHAVIORAL_AUTH_TOKEN) {
    headers.Authorization = "Bearer " + window.BEHAVIORAL_AUTH_TOKEN;
  }
  return headers;
}

async function readJson(response) {
  const contentType = response.headers.get("content-type") || "";
  const text = await response.text();
  if (!contentType.includes("application/json")) {
    const summary = text.replace(/\s+/g, " ").trim().slice(0, 160);
    throw new Error(summary
      ? `Server returned non-JSON response (${response.status}): ${summary}`
      : `Server returned non-JSON response (${response.status}).`);
  }
  try {
    return JSON.parse(text || "{}");
  } catch (_) {
    throw new Error(`Server returned invalid JSON (${response.status}).`);
  }
}

function randomNormal(mean, std) {
  let u = 1 - Math.random(), v = Math.random();
  return mean + std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function makeFeatures(kind) {
  const legit = [1.20, 0.16, 0.31, 0.05, 0.08, 0, 0];
  const legitStd = [0.16, 0.05, 0.08, 0.02, 0.04, 0, 0];
  const imp = [2.15, 0.35, 0.82, 0.24, 0.30, 0, 0];
  const impStd = [0.30, 0.10, 0.15, 0.08, 0.12, 0, 0];
  const means = kind === "legitimate" ? legit : imp;
  const stds = kind === "legitimate" ? legitStd : impStd;
  return means.map((m, i) => (i >= 5 ? 0 : Math.max(0.001, randomNormal(m, stds[i]))));
}

async function analyze(kind, unlockAttempt = false) {
  if (isLocked && !unlockAttempt) return;
  const values = makeFeatures(kind);
  const featureNames = [
    "accel_magnitude_mean",
    "accel_magnitude_std",
    "gyro_magnitude_mean",
    "gyro_magnitude_std",
    "accel_jerk_rms",
    "accelerometer_missing",
    "gyroscope_missing"
  ];
  const features = Object.fromEntries(featureNames.map((name, index) => [name, values[index]]));
  const sampledFrom = null;
  const payload = {
    feature_schema_version: "motion-window-v1",
    window_size: activeWindowSize,
    features
  };
  if (activeProfileId) payload.user_id = activeProfileId;
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: {"Content-Type": "application/json", ...authHeaders()},
    body: JSON.stringify(payload)
  });
  const data = await readJson(res);
  if (!res.ok) throw new Error(data.error || "Analysis failed.");
  if (isLocked && !unlockAttempt) return;
  updateDashboard(data, kind, sampledFrom, unlockAttempt);
  if (unlockAttempt && data.access) unlockApplication();
}

function updateDashboard(data, kind, sampledFrom, unlockAttempt = false) {
  document.getElementById("score").textContent = data.anomaly_score.toFixed(1);
  document.getElementById("threshold").textContent = data.threshold;
  document.getElementById("gaugeFill").style.width = `${data.anomaly_score}%`;
  const gauge = document.querySelector(".gauge");
  gauge.setAttribute("aria-valuenow", data.anomaly_score);
  gauge.setAttribute(
    "aria-valuetext",
    `Anomaly score ${data.anomaly_score.toFixed(1)} out of 100`
  );

  const decision = document.getElementById("decision");
  decision.textContent = data.decision;
  decision.className = "decision " + (data.access ? "legitimate" : "impostor");

  const grid = document.getElementById("featureGrid");
  grid.innerHTML = "";
  Object.entries(data.features).forEach(([key, value]) => {
    const item = document.createElement("div");
    const label = document.createElement("b");
    const featureValue = document.createElement("span");
    item.className = "feature";
    // Render API data as text so feature names cannot be interpreted as HTML.
    label.textContent = featureLabels[key] || key.replaceAll("_", " ");
    featureValue.textContent = Number(value).toFixed(4);
    item.append(label, featureValue);
    grid.appendChild(item);
  });

  if (data.access) {
    consecutiveAnomalies = 0;
    log(`${kind === "impostor" ? "Impostor sample accepted" : "Legitimate behavior accepted"}. Score: ${data.anomaly_score}`);
  } else {
    const source = sampledFrom ? ` Participant ${sampledFrom}.` : "";
    if (unlockAttempt) {
      log(`⚠ Unlock verification did not pass.${source} Score: ${data.anomaly_score}`);
      return;
    }

    consecutiveAnomalies += 1;
    log(`⚠ HIGH ANOMALY SCORE — locking immediately.${source} Score: ${data.anomaly_score}`);
    if (consecutiveAnomalies >= ANOMALY_LOCK_THRESHOLD) {
      log("Session locked after an anomaly was detected.");
      lockApplication();
      document.getElementById("statusDot").style.background = "#ef4444";
    }
  }
}

function startSimulation(kind) {
  if (isLocked) return;
  stopSimulation();
  mode = kind;
  consecutiveAnomalies = 0;
  log(`Started ${kind} simulation.`);
  analyze(kind).catch(error => log(`Analysis failed: ${error.message}`));
  timer = setInterval(() => {
    analyze(kind).catch(error => log(`Analysis failed: ${error.message}`));
  }, 2000);
}

function stopSimulation() {
  if (timer) clearInterval(timer);
  timer = null;
  mode = null;
  log("Monitoring paused.");
}

function lockApplication() {
  if (isLocked) return;
  isLocked = true;
  stopSimulation();
  document.body.classList.add("is-locked");
  document.querySelector("header").inert = true;
  document.querySelector("main").inert = true;
  document.getElementById("statusText").textContent = "Session locked";
  document.getElementById("statusDot").style.background = "#ef4444";
  document.getElementById("lockOverlay").hidden = false;
  document.getElementById("unlockButton").focus();
}

function unlockApplication() {
  isLocked = false;
  consecutiveAnomalies = 0;
  document.body.classList.remove("is-locked");
  document.querySelector("header").inert = false;
  document.querySelector("main").inert = false;
  document.getElementById("statusText").textContent = "Monitoring available";
  document.getElementById("statusDot").style.background = "#22c55e";
  document.getElementById("lockOverlay").hidden = true;
  log("Legitimate behavior verified. Session unlocked.");
}

async function verifyAndUnlock() {
  const button = document.getElementById("unlockButton");
  button.disabled = true;
  button.textContent = "Verifying...";
  try {
    await analyze("legitimate", true);
  } catch (error) {
    log(`Unlock verification failed: ${error.message}`);
  } finally {
    button.disabled = false;
    button.textContent = "Verify legitimate user and unlock";
  }
}

document.getElementById("unlockButton").addEventListener("click", verifyAndUnlock);
document.querySelectorAll("[data-simulation-kind]").forEach(button => {
  button.addEventListener("click", () => {
    startSimulation(button.dataset.simulationKind);
  });
});
document.getElementById("stopSimulationButton").addEventListener("click", stopSimulation);

if ("serviceWorker" in navigator && window.isSecureContext) {
  navigator.serviceWorker.register("/static/service-worker.js").catch(error => {
    log(`PWA installation support unavailable: ${error.message}`);
  });
}

async function loadProfiles() {
  const response = await fetch("/api/profile", {headers: authHeaders()});
  const data = await readJson(response);
  if (!response.ok) throw new Error(data.error || "Could not load participant profiles.");
  profiles = data.profiles || [];
  const selector = document.getElementById("profileSelect");
  const selectorLabel = selector.closest(".profile-selector");
  selector.replaceChildren();
  selectorLabel.hidden = profiles.length === 0;
  profiles.forEach(profile => {
    const option = document.createElement("option");
    option.value = profile.participant_id;
    option.textContent = `Participant ${profile.participant_id}`;
    selector.appendChild(option);
  });
  activeProfileId = profiles.length ? profiles[0].participant_id : null;
  activeWindowSize = profiles.length ? profiles[0].window_size : 256;
  selector.addEventListener("change", () => {
    activeProfileId = selector.value;
    log(`Selected participant ${activeProfileId}.`);
    updateProfileThreshold().catch(error => log(`Threshold loading failed: ${error.message}`));
  });
  if (activeProfileId) await updateProfileThreshold();
}

async function updateProfileThreshold() {
  const response = await fetch(
    `/api/profile?user_id=${encodeURIComponent(activeProfileId)}`,
    {headers: authHeaders()}
  );
  const data = await readJson(response);
  if (!response.ok) throw new Error(data.error || "Could not load participant threshold.");
  document.getElementById("threshold").textContent = data.threshold.toFixed(2);
  activeWindowSize = data.window_size;
}

loadProfiles().catch(error => log(`Profile loading failed: ${error.message}`));
log("System ready. Model loaded and continuous monitoring is available.");
