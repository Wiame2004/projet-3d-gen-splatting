import * as THREE from "three";
import { OrbitControls } from "./OrbitControls.js";

const $ = (id) => document.getElementById(id);
const api = async (url, body) => {
  const r = await fetch(url, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
};

/* ---------------------------------------------------------------- visionneuses */
const viewers = [];

class View {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setClearColor(0x0f1626);
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(45, 1, 0.01, 1000);
    this.camera.position.set(0, 0.7, 2.6);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.autoRotate = true;
    this.controls.autoRotateSpeed = 1.2;
    this.group = new THREE.Group();
    this.scene.add(this.group);
    new ResizeObserver(() => this.resize()).observe(el);
    viewers.push(this);
  }
  resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.onResize?.();
  }
  get visible() { return this.el.clientWidth > 0 && this.el.offsetParent !== null; }
  frame() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

class PointViewer extends View {
  constructor(el, color = 0x6fb1ff) {
    super(el);
    this.material = new THREE.PointsMaterial({ size: 0.022, color, sizeAttenuation: true });
  }
  set(flat, upAxis = "z") {
    this.group.clear();
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(flat), 3));
    this.group.add(new THREE.Points(geo, this.material));
    // ModelNet est Z-up, ShapeNet est Y-up : on remet l'objet debout dans Three.js (Y-up)
    this.group.rotation.x = upAxis === "z" ? -Math.PI / 2 : 0;
  }
}

class SplatViewer extends View {
  constructor(el) {
    super(el);
    this.material = new THREE.ShaderMaterial({
      uniforms: { uSize: { value: 1.2 }, uViewH: { value: 600 }, uMaxScale: { value: 1e9 }, uMinAlpha: { value: 0.0 } },
      vertexShader: `
        attribute float aScale; attribute vec4 aColor;
        uniform float uSize, uViewH, uMaxScale, uMinAlpha; varying vec4 vColor;
        void main() {
          if (aScale > uMaxScale || aColor.a < uMinAlpha) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; vColor = aColor; return;
          }
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_Position = projectionMatrix * mv;
          float px = aScale * uSize * uViewH * projectionMatrix[1][1] / max(-mv.z, 0.001);
          gl_PointSize = clamp(px, 1.5, 80.0);
          vColor = aColor;
        }`,
      fragmentShader: `
        varying vec4 vColor;
        void main() {
          vec2 c = gl_PointCoord - 0.5;
          float d = dot(c, c) * 4.0;
          if (d > 1.0) discard;
          float a = vColor.a * exp(-d * 2.5);
          if (a < 0.12) discard;
          gl_FragColor = vec4(vColor.rgb, 1.0);
        }`,
    });
    this.onResize = () => { this.material.uniforms.uViewH.value = this.renderer.domElement.height; };
    this.controls.autoRotate = false;
  }
  async load(url) {
    const buf = await (await fetch(url + "?t=" + Date.now())).arrayBuffer();
    const total = Math.floor(buf.byteLength / 32);
    const step = Math.max(1, Math.ceil(total / 400000));
    const n = Math.ceil(total / step);
    const f32 = new Float32Array(buf, 0, total * 8);
    const u8 = new Uint8Array(buf);
    const pos = new Float32Array(n * 3), col = new Float32Array(n * 4), sc = new Float32Array(n);
    let cx = 0, cy = 0, cz = 0;
    for (let k = 0, i = 0; i < total; i += step, k++) {
      const b = i * 8;
      pos[k * 3] = f32[b]; pos[k * 3 + 1] = f32[b + 1]; pos[k * 3 + 2] = f32[b + 2];
      sc[k] = (f32[b + 3] + f32[b + 4] + f32[b + 5]) / 3;
      const o = i * 32 + 24;
      col[k * 4] = u8[o] / 255; col[k * 4 + 1] = u8[o + 1] / 255;
      col[k * 4 + 2] = u8[o + 2] / 255; col[k * 4 + 3] = u8[o + 3] / 255;
    }
    const med = (axis) => {
      const a = new Float32Array(n);
      for (let k = 0; k < n; k++) a[k] = pos[k * 3 + axis];
      a.sort();
      return a[n >> 1];
    };
    cx = med(0); cy = med(1); cz = med(2);
    const dist = new Float32Array(n);
    for (let k = 0; k < n; k++)
      dist[k] = Math.hypot(pos[k * 3] - cx, pos[k * 3 + 1] - cy, pos[k * 3 + 2] - cz);
    const r = [...dist].sort((a, b) => a - b)[Math.floor(n * 0.7)] || 1;
    this.maxScale = [...sc].sort((a, b) => a - b)[Math.floor(n * 0.97)] || 1e9;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("aColor", new THREE.BufferAttribute(col, 4));
    geo.setAttribute("aScale", new THREE.BufferAttribute(sc, 1));
    this.group.clear();
    const pts = new THREE.Points(geo, this.material);
    pts.frustumCulled = false;
    pts.position.set(-cx, -cy, -cz);
    this.group.add(pts);
    this.controls.target.set(0, 0, 0);
    this.camera.position.set(0, r * 0.6, r * 4.2);
    this.camera.far = r * 100; this.camera.updateProjectionMatrix();
    this.resize();
    return { total, shown: n };
  }
}

(function loop() {
  requestAnimationFrame(loop);
  for (const v of viewers) if (v.visible) v.frame();
})();

/* ---------------------------------------------------------------- onglets */
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + b.dataset.tab));
}));

/* ---------------------------------------------------------------- utilitaires listes */
const fillSelect = (sel, items, withAll) => {
  sel.innerHTML = (withAll ? '<option value="">toutes</option>' : "") +
    items.map((c) => `<option value="${c}">${c}</option>`).join("");
};
const latest = () => { let t = 0; return { next: () => ++t, ok: (x) => x === t }; };

async function main() {
  const info = await api("/api/info");
  $("f-source").textContent = info.dataset?.source || "aucune donnée";
  if (!info.dataset) {
    document.querySelector("#tab-data .grid2").innerHTML =
      '<div class="warn">Aucune donnée dans <code>data/processed/</code>. Lancez ' +
      "<code>python -m src.fetch_shapenet</code> ou <code>python -m src.dataset_3d</code>.</div>";
  } else {
    await setupData(info);
    await setupModel(info);
  }
  await setupScene(info);
}

/* ---------------------------------------------------------------- onglet données */
async function setupData(info) {
  const cats = info.dataset.categories;
  fillSelect($("d-cat"), cats, true);
  const view = new PointViewer($("v-data"));
  const tok = latest();
  let list = [];

  const show = async () => {
    const t = tok.next();
    const it = list[+$("d-idx").value];
    if (!it) return;
    const d = await api(`/api/points/${$("d-split").value}/${it.idx}`);
    if (!tok.ok(t)) return;
    view.set(d.points, d.up_axis);
    $("d-name").textContent = d.name;
  };
  const reload = async () => {
    list = await api(`/api/samples?split=${$("d-split").value}&category=${$("d-cat").value}`);
    $("d-idx").max = Math.max(0, list.length - 1);
    $("d-idx").value = 0;
    $("d-count").textContent = `(${list.length} objets)`;
    show();
  };
  $("d-split").onchange = $("d-cat").onchange = reload;
  $("d-idx").oninput = show;
  $("d-rot").onchange = () => { view.controls.autoRotate = $("d-rot").checked; };
  await reload();

  const st = await api("/api/stats");
  $("s-source").textContent = `Source : ${st.source} · ${st.total} objets · ${st.num_points} points par objet`;
  $("s-table").tBodies[0].innerHTML = st.categories.map((c) => {
    const r = st.rows[c];
    return `<tr><td>${c}</td><td>${r.train}</td><td>${r.val}</td><td>${r.test}</td>` +
      `<td>${r.extent ? r.extent.map((v) => v.toFixed(2)).join(" · ") : "—"}</td></tr>`;
  }).join("");
}

/* ---------------------------------------------------------------- onglet modèle */
async function setupModel(info) {
  const cats = info.dataset.categories;
  fillSelect($("m-cat"), cats, true);
  fillSelect($("g-cat"), cats, true);
  const vo = new PointViewer($("v-orig"), 0x6fb1ff);
  const vr = new PointViewer($("v-rec"), 0xffa94d);
  const vg = new PointViewer($("v-gen"), 0x6fd49a);
  const vi = new PointViewer($("v-int"), 0xd49aff);
  let list = [];
  const tok = latest();

  if (!info.model.available) {
    $("model-warn").hidden = false;
    $("model-warn").innerHTML = "Modèle non disponible : exécutez <code>python -m src.train_gen3d</code> " +
      "pour l'entraîner et créer <code>results/checkpoints/pointnet_ae.pt</code>. L'aperçu des formes réelles reste actif.";
    ["m-run", "g-run", "i-run"].forEach((id) => { $(id).disabled = true; });
  }

  if (info.model.available && (info.model.epochs || 0) < 30) {
    $("model-warn").hidden = false;
    $("model-warn").innerHTML = `Le modèle fourni n'a été entraîné que ${info.model.epochs} époques sur CPU ` +
      "(simple aperçu : les reconstructions restent floues). Relancez " +
      "<code>python -m src.train_gen3d --epochs 50</code>, idéalement sur GPU (Colab), puis rechargez la page.";
  }

  const cur = () => list[+$("m-idx").value];
  const showOrig = async () => {
    const t = tok.next(); const it = cur(); if (!it) return;
    const d = await api(`/api/points/${$("m-split").value}/${it.idx}`);
    if (!tok.ok(t)) return;
    vo.set(d.points, d.up_axis);
  };
  const reload = async () => {
    list = await api(`/api/samples?split=${$("m-split").value}&category=${$("m-cat").value}`);
    $("m-idx").max = Math.max(0, list.length - 1); $("m-idx").value = 0;
    await showOrig();
    if (info.model.available) await reconstruct();
  };
  const reconstruct = async () => {
    const it = cur(); if (!it) return;
    try {
      const d = await api("/api/reconstruct", { split: $("m-split").value, idx: it.idx });
      vr.set(d.points, d.up_axis);
      $("m-cd").textContent = d.chamfer.toFixed(5);
    } catch (e) { $("m-cd").textContent = e.message; }
  };
  $("m-split").onchange = $("m-cat").onchange = reload;
  $("m-idx").oninput = showOrig;
  $("m-idx").onchange = reconstruct;
  $("m-run").onclick = reconstruct;
  await reload();

  $("g-run").onclick = async () => {
    try {
      const d = await api("/api/generate", {
        category: $("g-cat").value || null, seed: +$("g-seed").value, temperature: +$("g-temp").value,
      });
      vg.set(d.points, d.up_axis);
    } catch (e) { alert(e.message); }
  };
  $("g-seed").onchange = $("g-temp").onchange = () => $("g-run").click();

  let shapes = null, upAxis = "z";
  $("i-run").onclick = async () => {
    const all = await api(`/api/samples?split=${$("m-split").value}`);
    const b = all[Math.floor(Math.random() * all.length)];
    const a = cur(); if (!a) return;
    try {
      const d = await api("/api/interpolate", {
        a: { split: $("m-split").value, idx: a.idx }, b: { split: $("m-split").value, idx: b.idx },
        ts: Array.from({ length: 11 }, (_, i) => i / 10),
      });
      shapes = d.shapes; upAxis = d.up_axis;
      $("i-target").textContent = `${a.name} → ${b.name}`;
      $("i-t").disabled = false; $("i-t").value = 0;
      vi.set(shapes[0], upAxis);
    } catch (e) { alert(e.message); }
  };
  $("i-t").oninput = () => { if (shapes) vi.set(shapes[+$("i-t").value], upAxis); };
}

/* ---------------------------------------------------------------- onglet scène */
async function setupScene(info) {
  const view = new SplatViewer($("v-splat"));
  const apply = () => {
    view.group.rotation.x = $("sp-flip").checked ? Math.PI : 0;
    view.material.uniforms.uSize.value = +$("sp-size").value;
    const f = $("sp-filter").checked;
    view.material.uniforms.uMaxScale.value = f ? (view.maxScale || 1e9) : 1e9;
    view.material.uniforms.uMinAlpha.value = f ? 0.3 : 0.0;
  };
  $("sp-flip").onchange = $("sp-size").oninput = $("sp-filter").onchange = apply;

  const loadSplat = async () => {
    $("sc-empty").hidden = true;
    const r = await view.load("/demo/model.splat");
    apply();
    $("sp-info").textContent = `${r.total.toLocaleString("fr-FR")} gaussiennes` +
      (r.shown < r.total ? ` (${r.shown.toLocaleString("fr-FR")} affichées)` : "");
  };
  if (info.splat.available) await loadSplat(); else $("sc-empty").hidden = false;

  if (info.video) { $("video-card").hidden = false; $("video").src = info.video; }

  $("up-form").onsubmit = async (e) => {
    e.preventDefault();
    const fd = new FormData(); fd.append("file", $("up-file").files[0]);
    $("up-res").textContent = "Conversion en cours…";
    const r = await fetch("/api/splat/upload", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) { $("up-res").textContent = j.error; return; }
    const s = j.stats;
    $("up-res").textContent = s.ply_size_mb
      ? `${s.num_gaussians.toLocaleString("fr-FR")} gaussiennes · .ply ${s.ply_size_mb} Mo → .splat ` +
        `${s.splat_size_mb} Mo (−${s.size_reduction_pct} %)`
      : `Scène chargée (${s.splat_size_mb} Mo).`;
    await loadSplat();
  };
}

main().catch((e) => console.error(e));
