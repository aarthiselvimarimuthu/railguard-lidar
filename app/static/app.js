const BADGE = { RED: "🔴 EMERGENCY", AMBER: "🟠 CAUTION", GREEN: "🟢 LINE CLEAR" };
const form = document.getElementById("controls");
const $ = (id) => document.getElementById(id);

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function analyse(ev) {
  if (ev) ev.preventDefault();
  $("run").disabled = true;
  $("run").textContent = "Analysing…";
  $("error").hidden = true;
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: new FormData(form) });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
    render(data);
  } catch (e) {
    $("error").textContent = "Error: " + e.message;
    $("error").hidden = false;
  } finally {
    $("run").disabled = false;
    $("run").textContent = "Analyse scan";
  }
}

function render(d) {
  $("status").textContent = BADGE[d.overall];
  $("status-card").className = "card " + d.overall;
  $("stop").textContent = Math.round(d.stopping_distance_m) + " m";
  $("conf").textContent = Math.round(d.track_confidence * 100) + "%";
  $("lat").textContent = Math.round(d.timings_ms.total) + " ms";
  $("bev").src = "data:image/png;base64," + d.image_png_base64;

  const shown = d.alerts.filter((a) => a.level !== "GREEN");
  $("n_alerts").textContent = `(${shown.length} active, ${d.alerts.length - shown.length} clear)`;
  $("alerts").innerHTML = shown.length
    ? shown.map((a) => `<tr>
        <td class="lvl ${a.level}">${a.level}</td><td>${esc(a.class)}</td><td>${a.zone}</td>
        <td>${a.distance_m}</td><td>${a.lateral_m}</td><td>${a.ttc_s}</td>
        <td>${a.can_stop ? "yes" : "no"}</td><td>${esc(a.reason)}</td></tr>`).join("")
    : `<tr><td colspan="8" class="muted">No obstacles in or near the clearance corridor.</td></tr>`;

  const { image_png_base64, ...rest } = d;
  $("raw").textContent = JSON.stringify(rest, null, 2);
}

form.addEventListener("submit", analyse);
analyse();
