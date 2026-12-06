(() => {
  "use strict";

  const EPS = 1e-6;
  const SHARP_CORNER_RAD = (20 * Math.PI) / 180;

  // ---------------------------------------------------------------------------
  // Vector & Matrix Utilities
  // ---------------------------------------------------------------------------
  const v3 = (x = 0, y = 0, z = 0) => [x, y, z];
  const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const vlen = (a) => Math.hypot(a[0], a[1], a[2]);
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  const norm = (a) => {
    const l = vlen(a);
    return l > EPS ? [a[0] / l, a[1] / l, a[2] / l] : [0, 0, 0];
  };
  const lerp = (a, b, t) => [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t,
  ];

  // 2D 3x3 affine matrix stored row-major [a, c, e, b, d, f]
  const mIdent = () => [1, 0, 0, 0, 1, 0];
  const mMul = (m1, m2) => [
    m1[0] * m2[0] + m1[1] * m2[3],
    m1[0] * m2[1] + m1[1] * m2[4],
    m1[0] * m2[2] + m1[1] * m2[5] + m1[2],
    m1[3] * m2[0] + m1[4] * m2[3],
    m1[3] * m2[1] + m1[4] * m2[4],
    m1[3] * m2[2] + m1[4] * m2[5] + m1[5],
  ];
  const mApply = (m, x, y) => [m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5], 0];

  function parseSvgTransform(attr) {
    let mat = mIdent();
    if (!attr) return mat;
    const re = /([A-Za-z]+)\s*\(([^)]*)\)/g;
    let match;
    while ((match = re.exec(attr)) !== null) {
      const fn = match[1].toLowerCase();
      const vals = (match[2].match(/[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g) || []).map(Number);
      let step = mIdent();
      if (fn === "matrix" && vals.length >= 6) {
        step = [vals[0], vals[2], vals[4], vals[1], vals[3], vals[5]];
      } else if (fn === "translate" && vals.length >= 1) {
        step = [1, 0, vals[0], 0, 1, vals[1] || 0];
      } else if (fn === "scale" && vals.length >= 1) {
        const sx = vals[0];
        const sy = vals.length > 1 ? vals[1] : sx;
        step = [sx, 0, 0, 0, sy, 0];
      } else if (fn === "rotate" && vals.length >= 1) {
        const rad = (vals[0] * Math.PI) / 180;
        const c = Math.cos(rad);
        const s = Math.sin(rad);
        const cx = vals.length >= 3 ? vals[1] : 0;
        const cy = vals.length >= 3 ? vals[2] : 0;
        step = mMul([1, 0, cx, 0, 1, cy], mMul([c, -s, 0, s, c, 0], [1, 0, -cx, 0, 1, -cy]));
      } else if (fn === "skewx" && vals.length >= 1) {
        step = [1, Math.tan((vals[0] * Math.PI) / 180), 0, 0, 1, 0];
      } else if (fn === "skewy" && vals.length >= 1) {
        step = [1, 0, 0, Math.tan((vals[0] * Math.PI) / 180), 1, 0];
      }
      mat = mMul(mat, step);
    }
    return mat;
  }

  // ---------------------------------------------------------------------------
  // SVG Parser (mirrors ladder_generator.py)
  // ---------------------------------------------------------------------------
  function tokenizeSvgPath(d) {
    const tokens = [];
    const numRe = /[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/y;
    let i = 0;
    let cmd = "";
    let argIdx = 0;
    while (i < d.length) {
      const ch = d[i];
      if (/\s|,/.test(ch)) {
        i++;
        continue;
      }
      if ("MmLlHhVvCcSsQqTtAaZz".includes(ch)) {
        tokens.push(ch);
        cmd = ch;
        argIdx = 0;
        i++;
        continue;
      }
      if ((cmd === "A" || cmd === "a") && (argIdx % 7 === 3 || argIdx % 7 === 4) && (ch === "0" || ch === "1")) {
        tokens.push(ch);
        argIdx++;
        i++;
        continue;
      }
      numRe.lastIndex = i;
      const m = numRe.exec(d);
      if (m) {
        tokens.push(m[0]);
        argIdx++;
        i = numRe.lastIndex;
      } else {
        i++;
      }
    }
    return tokens;
  }

  function vecAngle2D(ux, uy, vx, vy) {
    const d = ux * vx + uy * vy;
    const mag = Math.hypot(ux, uy) * Math.hypot(vx, vy);
    if (mag <= EPS) return 0;
    let ang = Math.acos(Math.max(-1, Math.min(1, d / mag)));
    if (ux * vy - uy * vx < 0) ang = -ang;
    return ang;
  }

  function sampleSvgArc(x1, y1, rx, ry, xRotDeg, largeArc, sweep, x2, y2, res) {
    if (Math.hypot(x2 - x1, y2 - y1) <= EPS) return [];
    rx = Math.abs(rx);
    ry = Math.abs(ry);
    if (rx <= EPS || ry <= EPS) return [[x2, y2, 0]];
    const phi = ((xRotDeg % 360) * Math.PI) / 180;
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const dx2 = (x1 - x2) * 0.5;
    const dy2 = (y1 - y2) * 0.5;
    const x1p = cosPhi * dx2 + sinPhi * dy2;
    const y1p = -sinPhi * dx2 + cosPhi * dy2;
    const lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if (lam > 1) {
      const s = Math.sqrt(lam);
      rx *= s;
      ry *= s;
    }
    const rx2 = rx * rx;
    const ry2 = ry * ry;
    const x1p2 = x1p * x1p;
    const y1p2 = y1p * y1p;
    const denom = rx2 * y1p2 + ry2 * x1p2;
    const num = Math.max(0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2);
    let factor = denom > EPS ? Math.sqrt(num / denom) : 0;
    if (largeArc === sweep) factor = -factor;
    const cxp = factor * ((rx * y1p) / ry);
    const cyp = factor * ((-ry * x1p) / rx);
    const cx = cosPhi * cxp - sinPhi * cyp + (x1 + x2) * 0.5;
    const cy = sinPhi * cxp + cosPhi * cyp + (y1 + y2) * 0.5;
    const ux = (x1p - cxp) / rx;
    const uy = (y1p - cyp) / ry;
    const vx = (-x1p - cxp) / rx;
    const vy = (-y1p - cyp) / ry;
    const theta1 = vecAngle2D(1, 0, ux, uy);
    let dtheta = vecAngle2D(ux, uy, vx, vy);
    if (sweep === 0 && dtheta > 0) dtheta -= 2 * Math.PI;
    else if (sweep === 1 && dtheta < 0) dtheta += 2 * Math.PI;

    const steps = Math.max(4, Math.ceil((Math.abs(dtheta) / (Math.PI * 0.5)) * Math.max(4, res)));
    const pts = [];
    for (let i = 1; i <= steps; i++) {
      const ang = theta1 + dtheta * (i / steps);
      const px = rx * Math.cos(ang);
      const py = ry * Math.sin(ang);
      pts.push([cosPhi * px - sinPhi * py + cx, sinPhi * px + cosPhi * py + cy, 0]);
    }
    pts[pts.length - 1] = [x2, y2, 0];
    return pts;
  }

  function sampleCubic(p0, p1, p2, p3, steps) {
    const out = [];
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const u = 1 - t;
      out.push([
        u ** 3 * p0[0] + 3 * u ** 2 * t * p1[0] + 3 * u * t ** 2 * p2[0] + t ** 3 * p3[0],
        u ** 3 * p0[1] + 3 * u ** 2 * t * p1[1] + 3 * u * t ** 2 * p2[1] + t ** 3 * p3[1],
        0,
      ]);
    }
    return out;
  }

  function sampleQuad(p0, p1, p2, steps) {
    const out = [];
    for (let i = 1; i <= steps; i++) {
      const t = i / steps;
      const u = 1 - t;
      out.push([
        u ** 2 * p0[0] + 2 * u * t * p1[0] + t ** 2 * p2[0],
        u ** 2 * p0[1] + 2 * u * t * p1[1] + t ** 2 * p2[1],
        0,
      ]);
    }
    return out;
  }

  function parseSvgPathData(d, resolution) {
    const tokens = tokenizeSvgPath(d);
    const subpaths = [];
    let cur = [];
    let cx = 0;
    let cy = 0;
    let sx = 0;
    let sy = 0;
    let lastCmd = "";
    let lastCtrl = null;
    let i = 0;
    const steps = Math.max(4, resolution);
    const isCmd = (t) => "MmLlHhVvCcSsQqTtAaZz".includes(t);
    const isNumAhead = (k = 1) => {
      if (i + k > tokens.length) return false;
      for (let j = 0; j < k; j++) if (isCmd(tokens[i + j])) return false;
      return true;
    };
    const nextNum = () => parseFloat(tokens[i++]);
    const flush = (closed) => {
      if (cur.length) {
        subpaths.push({ points: cur, closed });
        cur = [];
      }
    };

    let cmd = "";
    while (i < tokens.length) {
      const tok = tokens[i];
      if (isCmd(tok)) {
        cmd = tok;
        i++;
      } else if (!cmd) {
        i++;
        continue;
      }

      if (cmd === "Z" || cmd === "z") {
        flush(true);
        cx = sx;
        cy = sy;
        lastCtrl = null;
        lastCmd = cmd;
        cmd = "";
        continue;
      }
      if (cmd === "M" || cmd === "m") {
        let first = true;
        while (isNumAhead(2)) {
          let x = nextNum();
          let y = nextNum();
          if (cmd === "m") {
            x += cx;
            y += cy;
          }
          if (first) {
            flush(false);
            sx = x;
            sy = y;
            cur = [[x, y, 0]];
            first = false;
          } else {
            cur.push([x, y, 0]);
          }
          cx = x;
          cy = y;
          lastCtrl = null;
          lastCmd = cmd;
        }
        cmd = cmd === "M" ? "L" : "l";
        continue;
      }
      if (cmd === "L" || cmd === "l") {
        while (isNumAhead(2)) {
          let x = nextNum();
          let y = nextNum();
          if (cmd === "l") {
            x += cx;
            y += cy;
          }
          if (!cur.length) cur = [[cx, cy, 0]];
          cur.push([x, y, 0]);
          cx = x;
          cy = y;
          lastCtrl = null;
          lastCmd = cmd;
        }
      } else if (cmd === "H" || cmd === "h") {
        while (isNumAhead(1)) {
          const x = nextNum() + (cmd === "h" ? cx : 0);
          if (!cur.length) cur = [[cx, cy, 0]];
          cur.push([x, cy, 0]);
          cx = x;
          lastCtrl = null;
          lastCmd = cmd;
        }
      } else if (cmd === "V" || cmd === "v") {
        while (isNumAhead(1)) {
          const y = nextNum() + (cmd === "v" ? cy : 0);
          if (!cur.length) cur = [[cx, cy, 0]];
          cur.push([cx, y, 0]);
          cy = y;
          lastCtrl = null;
          lastCmd = cmd;
        }
      } else if (cmd === "C" || cmd === "c") {
        while (isNumAhead(6)) {
          let [x1, y1, x2, y2, x, y] = [nextNum(), nextNum(), nextNum(), nextNum(), nextNum(), nextNum()];
          if (cmd === "c") {
            x1 += cx;
            y1 += cy;
            x2 += cx;
            y2 += cy;
            x += cx;
            y += cy;
          }
          const p0 = [cx, cy, 0];
          const p1 = [x1, y1, 0];
          const p2 = [x2, y2, 0];
          const p3 = [x, y, 0];
          if (!cur.length) cur = [p0];
          cur.push(...sampleCubic(p0, p1, p2, p3, steps));
          cx = x;
          cy = y;
          lastCtrl = p2;
          lastCmd = cmd;
        }
      } else if (cmd === "S" || cmd === "s") {
        while (isNumAhead(4)) {
          let [x2, y2, x, y] = [nextNum(), nextNum(), nextNum(), nextNum()];
          if (cmd === "s") {
            x2 += cx;
            y2 += cy;
            x += cx;
            y += cy;
          }
          const p0 = [cx, cy, 0];
          const p1 = "CcSs".includes(lastCmd) && lastCtrl ? [2 * p0[0] - lastCtrl[0], 2 * p0[1] - lastCtrl[1], 0] : p0;
          const p2 = [x2, y2, 0];
          const p3 = [x, y, 0];
          if (!cur.length) cur = [p0];
          cur.push(...sampleCubic(p0, p1, p2, p3, steps));
          cx = x;
          cy = y;
          lastCtrl = p2;
          lastCmd = cmd;
        }
      } else if (cmd === "Q" || cmd === "q") {
        while (isNumAhead(4)) {
          let [x1, y1, x, y] = [nextNum(), nextNum(), nextNum(), nextNum()];
          if (cmd === "q") {
            x1 += cx;
            y1 += cy;
            x += cx;
            y += cy;
          }
          const p0 = [cx, cy, 0];
          const p1 = [x1, y1, 0];
          const p2 = [x, y, 0];
          if (!cur.length) cur = [p0];
          cur.push(...sampleQuad(p0, p1, p2, steps));
          cx = x;
          cy = y;
          lastCtrl = p1;
          lastCmd = cmd;
        }
      } else if (cmd === "T" || cmd === "t") {
        while (isNumAhead(2)) {
          let [x, y] = [nextNum(), nextNum()];
          if (cmd === "t") {
            x += cx;
            y += cy;
          }
          const p0 = [cx, cy, 0];
          const p1 = "QqTt".includes(lastCmd) && lastCtrl ? [2 * p0[0] - lastCtrl[0], 2 * p0[1] - lastCtrl[1], 0] : p0;
          const p2 = [x, y, 0];
          if (!cur.length) cur = [p0];
          cur.push(...sampleQuad(p0, p1, p2, steps));
          cx = x;
          cy = y;
          lastCtrl = p1;
          lastCmd = cmd;
        }
      } else if (cmd === "A" || cmd === "a") {
        while (isNumAhead(7)) {
          let [rx, ry, rot, la, sw, x, y] = [
            nextNum(),
            nextNum(),
            nextNum(),
            nextNum(),
            nextNum(),
            nextNum(),
            nextNum(),
          ];
          if (cmd === "a") {
            x += cx;
            y += cy;
          }
          if (!cur.length) cur = [[cx, cy, 0]];
          cur.push(...sampleSvgArc(cx, cy, rx, ry, rot, Math.round(la), Math.round(sw), x, y, steps));
          cx = x;
          cy = y;
          lastCtrl = null;
          lastCmd = cmd;
        }
      } else {
        break;
      }
    }
    flush(false);
    return subpaths;
  }

  function deduplicatePts(pts, tol = 1e-5) {
    const out = [];
    for (const p of pts) {
      if (!out.length || dist(p, out[out.length - 1]) > tol) out.push([p[0], p[1], p[2]]);
    }
    return out;
  }

  function simplifyCollinear(pts, closed, tol = 1e-4) {
    const n = pts.length;
    if (n <= 2) return pts;
    const keep = [];
    for (let i = 0; i < n; i++) {
      if (!closed && (i === 0 || i === n - 1)) {
        keep.push(pts[i]);
        continue;
      }
      const pPrev = pts[(i - 1 + n) % n];
      const pCurr = pts[i];
      const pNext = pts[(i + 1) % n];
      const v1 = sub(pCurr, pPrev);
      const v2 = sub(pNext, pCurr);
      if (vlen(v1) <= EPS || vlen(v2) <= EPS) continue;
      if (vlen(cross(norm(v1), norm(v2))) > tol || dot(v1, v2) < 0) {
        keep.push(pCurr);
      }
    }
    return keep.length >= (closed ? 3 : 2) ? keep : pts;
  }

  function parseSvgDocument(svgText, cfg) {
    const parser = new DOMParser();
    const doc = parser.parseFromString(svgText, "image/svg+xml");
    const root = doc.documentElement;
    if (!root || root.nodeName === "parsererror") {
      throw new Error("Invalid SVG markup");
    }

    const idMap = new Map();
    doc.querySelectorAll("[id]").forEach((el) => idMap.set(el.getAttribute("id"), el));

    const skipTags = new Set(["defs", "clipPath", "mask", "pattern", "symbol", "marker", "title", "desc", "metadata"]);
    const rawShapes = [];
    const res = Math.max(4, cfg.curve_resolution || 16);
    const numAttr = (el, k, def = 0) => {
      const v = el.getAttribute(k);
      if (!v) return def;
      const m = v.trim().match(/^[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/);
      return m ? parseFloat(m[0]) : def;
    };

    function walk(el, parentMat) {
      const tag = el.localName || el.nodeName;
      if (skipTags.has(tag)) return;
      if ((el.getAttribute("display") || "").trim().toLowerCase() === "none") return;
      if ((el.getAttribute("visibility") || "").trim().toLowerCase() === "hidden") return;

      const mat = mMul(parentMat, parseSvgTransform(el.getAttribute("transform")));
      const label = (el.getAttribute("id") || "").trim() || tag;

      if (tag === "svg" || tag === "g" || tag === "a") {
        for (const child of el.children) walk(child, mat);
        return;
      }
      if (tag === "use") {
        const href = el.getAttribute("href") || el.getAttribute("xlink:href") || "";
        const target = idMap.get(href.replace(/^#/, "").trim());
        if (target) {
          const ux = numAttr(el, "x", 0);
          const uy = numAttr(el, "y", 0);
          walk(target, ux || uy ? mMul(mat, [1, 0, ux, 0, 1, uy]) : mat);
        }
        return;
      }

      let items = [];
      let kind = tag;
      if (tag === "line") {
        items.push({ points: [[numAttr(el, "x1"), numAttr(el, "y1"), 0], [numAttr(el, "x2"), numAttr(el, "y2"), 0]], closed: false });
      } else if (tag === "polyline" || tag === "polygon") {
        const nums = ((el.getAttribute("points") || "").match(/[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?/g) || []).map(Number);
        const pts = [];
        for (let i = 0; i < nums.length - 1; i += 2) pts.push([nums[i], nums[i + 1], 0]);
        if (pts.length >= (tag === "polygon" ? 3 : 2)) items.push({ points: pts, closed: tag === "polygon" });
      } else if (tag === "rect") {
        const x = numAttr(el, "x");
        const y = numAttr(el, "y");
        const w = numAttr(el, "width");
        const h = numAttr(el, "height");
        if (w > EPS && h > EPS) {
          let rx = Math.min(numAttr(el, "rx"), w * 0.5);
          let ry = Math.min(numAttr(el, "ry"), h * 0.5);
          if (rx > 0 && ry <= 0) ry = Math.min(rx, h * 0.5);
          else if (ry > 0 && rx <= 0) rx = Math.min(ry, w * 0.5);
          if (rx > EPS && ry > EPS) {
            const dRect = `M ${x + rx} ${y} H ${x + w - rx} A ${rx} ${ry} 0 0 1 ${x + w} ${y + ry} V ${y + h - ry} A ${rx} ${ry} 0 0 1 ${x + w - rx} ${y + h} H ${x + rx} A ${rx} ${ry} 0 0 1 ${x} ${y + h - ry} V ${y + ry} A ${rx} ${ry} 0 0 1 ${x + rx} ${y} Z`;
            items.push(...parseSvgPathData(dRect, Math.max(4, Math.floor(res / 2))));
          } else {
            items.push({ points: [[x, y, 0], [x + w, y, 0], [x + w, y + h, 0], [x, y + h, 0]], closed: true });
          }
        }
      } else if (tag === "circle") {
        const cx = numAttr(el, "cx");
        const cy = numAttr(el, "cy");
        const r = numAttr(el, "r");
        if (r > EPS) {
          const segs = Math.max(16, res * 2);
          const pts = [];
          for (let k = 0; k < segs; k++) {
            const a = (2 * Math.PI * k) / segs;
            pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a), 0]);
          }
          items.push({ points: pts, closed: true });
        }
      } else if (tag === "ellipse") {
        const cx = numAttr(el, "cx");
        const cy = numAttr(el, "cy");
        const rx = numAttr(el, "rx");
        const ry = numAttr(el, "ry");
        if (rx > EPS && ry > EPS) {
          const segs = Math.max(16, res * 2);
          const pts = [];
          for (let k = 0; k < segs; k++) {
            const a = (2 * Math.PI * k) / segs;
            pts.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a), 0]);
          }
          items.push({ points: pts, closed: true });
        }
      } else if (tag === "path") {
        const d = el.getAttribute("d") || "";
        if (d.trim()) items.push(...parseSvgPathData(d, res));
        kind = "arc/path";
      }

      items.forEach((it, idx) => {
        const pts = it.points.map((p) => mApply(mat, p[0], p[1]));
        const itemLabel = items.length > 1 ? `${label}_${String(idx + 1).padStart(2, "0")}` : label;
        rawShapes.push({ points: pts, closed: it.closed, label: itemLabel, kind });
      });
    }

    walk(root, mIdent());
    if (!rawShapes.length) return [];

    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    const flipped = rawShapes.map((s) => {
      const fPts = s.points.map((p) => {
        const fp = [p[0], -p[1], 0];
        if (fp[0] < minX) minX = fp[0];
        if (fp[0] > maxX) maxX = fp[0];
        if (fp[1] < minY) minY = fp[1];
        if (fp[1] > maxY) maxY = fp[1];
        return fp;
      });
      return { ...s, points: fPts };
    });

    const cx = cfg.svg_center ? (minX + maxX) * 0.5 : 0;
    const cy = cfg.svg_center ? (minY + maxY) * 0.5 : 0;
    const span = Math.max(maxX - minX, maxY - minY);
    const scale = cfg.svg_scale_mode === "AUTO_FIT" && span > EPS ? cfg.svg_fit_size / span : cfg.svg_scale;

    const out = [];
    for (const s of flipped) {
      let pts = s.points.map((p) => [(p[0] - cx) * scale, (p[1] - cy) * scale, 0]);
      pts = deduplicatePts(pts, 1e-5);
      if (s.closed && pts.length > 2 && dist(pts[pts.length - 1], pts[0]) <= 1e-5) pts.pop();
      pts = simplifyCollinear(pts, s.closed);
      if (pts.length >= (s.closed ? 3 : 2)) {
        out.push({ id: crypto.randomUUID ? crypto.randomUUID() : String(Math.random()), points: pts, closed: s.closed, label: s.label, kind: s.kind });
      }
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // 3D Ladder Geometry Builder (client-side preview mirror of ladder_generator.py)
  // ---------------------------------------------------------------------------
  function detectPlaneNormal(points, planeMode) {
    if (planeMode === "XY") return [0, 0, 1];
    if (planeMode === "XZ") return [0, 1, 0];
    if (planeMode === "YZ") return [1, 0, 0];
    const n = points.length;
    if (n >= 3) {
      let nx = 0, ny = 0, nz = 0;
      for (let i = 0; i < n; i++) {
        const p0 = points[i];
        const p1 = points[(i + 1) % n];
        nx += (p0[1] - p1[1]) * (p0[2] + p1[2]);
        ny += (p0[2] - p1[2]) * (p0[0] + p1[0]);
        nz += (p0[0] - p1[0]) * (p0[1] + p1[1]);
      }
      const l = Math.hypot(nx, ny, nz);
      if (l > 1e-6) {
        let normal = [nx / l, ny / l, nz / l];
        if (Math.abs(normal[2]) > 0.5 && normal[2] < 0) normal = mul(normal, -1);
        else if (Math.abs(normal[2]) <= 0.5 && Math.abs(normal[1]) > 0.5 && normal[1] < 0) normal = mul(normal, -1);
        else if (Math.abs(normal[2]) <= 0.5 && Math.abs(normal[1]) <= 0.5 && normal[0] < 0) normal = mul(normal, -1);
        return normal;
      }
    }
    if (n >= 2) {
      for (let i = 0; i < n - 1; i++) {
        const d = sub(points[i + 1], points[i]);
        if (vlen(d) > EPS) {
          const dn = norm(d);
          if (Math.abs(dn[2]) < 0.98) {
            const side = norm(cross(dn, [0, 0, 1]));
            return norm(cross(side, dn));
          }
          return [0, 1, 0];
        }
      }
    }
    return [0, 0, 1];
  }

  function computeCornerFrames(points, closed, normal, miterLimit) {
    const n = points.length;
    const miters = [];
    const turnAngles = [];
    const segDir = (i0, i1) => {
      let d = sub(points[i1], points[i0]);
      d = sub(d, mul(normal, dot(d, normal)));
      return vlen(d) > EPS ? norm(d) : [1, 0, 0];
    };

    for (let i = 0; i < n; i++) {
      let dIn, dOut;
      if (closed) {
        dIn = segDir((i - 1 + n) % n, i);
        dOut = segDir(i, (i + 1) % n);
      } else if (i === 0) {
        dIn = dOut = segDir(0, 1);
      } else if (i === n - 1) {
        dIn = dOut = segDir(n - 2, n - 1);
      } else {
        dIn = segDir(i - 1, i);
        dOut = segDir(i, i + 1);
      }
      let nIn = cross(dIn, normal);
      nIn = vlen(nIn) > EPS ? norm(nIn) : [0, 1, 0];
      let nOut = cross(dOut, normal);
      nOut = vlen(nOut) > EPS ? norm(nOut) : [...nIn];

      const dDot = Math.max(-1, Math.min(1, dot(dIn, dOut)));
      turnAngles.push(Math.acos(dDot));

      const avgTan = add(dIn, dOut);
      if (vlen(avgTan) <= EPS) {
        miters.push(nOut);
        continue;
      }
      const mDir = add(nIn, nOut);
      if (vlen(mDir) <= EPS) {
        miters.push(nOut);
        continue;
      }
      const mNorm = norm(mDir);
      const denom = dot(mNorm, nOut);
      const scale = Math.min(miterLimit, Math.abs(denom) > 1e-4 ? 1 / denom : miterLimit);
      miters.push(mul(mNorm, scale));
    }
    return { miters, turnAngles };
  }

  function splitIntoSmoothChains(n, closed, isSharp) {
    if (!closed) {
      const chains = [];
      let current = [0];
      for (let i = 1; i < n; i++) {
        current.push(i);
        if (isSharp[i] && i < n - 1) {
          chains.push(current);
          current = [i];
        }
      }
      chains.push(current);
      return chains;
    }
    const sharpIndices = [];
    for (let i = 0; i < n; i++) if (isSharp[i]) sharpIndices.push(i);
    if (!sharpIndices.length) {
      const arr = [];
      for (let i = 0; i < n; i++) arr.push(i);
      arr.push(0);
      return [arr];
    }
    const chains = [];
    for (let k = 0; k < sharpIndices.length; k++) {
      const start = sharpIndices[k];
      const end = sharpIndices[(k + 1) % sharpIndices.length];
      const chain = [start];
      let idx = (start + 1) % n;
      while (idx !== end) {
        chain.push(idx);
        idx = (idx + 1) % n;
      }
      chain.push(end);
      chains.push(chain);
    }
    return chains;
  }

  function computeRungs(path, leftRail, rightRail, turnAngles, normal, cfg) {
    const pts = path.points;
    const n = pts.length;
    const closed = path.closed;
    const segCount = closed ? n : n - 1;
    if (segCount <= 0) return [];

    const isSharp = pts.map((_, i) => (closed || (i > 0 && i < n - 1) ? turnAngles[i] > SHARP_CORNER_RAD : false));
    const rungs = [];
    const halfW = cfg.ladder_width * 0.5;
    const rungClear = cfg.rung_radius * 1.15;

    if (closed && !isSharp.some(Boolean)) {
      const cum = [0];
      for (let i = 0; i < segCount; i++) cum.push(cum[cum.length - 1] + dist(pts[(i + 1) % n], pts[i]));
      const total = cum[cum.length - 1];
      if (total > EPS && cfg.rung_spacing > EPS) {
        const count = Math.max(3, Math.round(total / cfg.rung_spacing));
        const step = total / count;
        for (let r = 0; r < count; r++) {
          const s = r * step;
          for (let i = 0; i < segCount; i++) {
            if (s <= cum[i + 1] + EPS || i === segCount - 1) {
              const span = cum[i + 1] - cum[i];
              const t = span <= EPS ? 0 : Math.max(0, Math.min(1, (s - cum[i]) / span));
              const i1 = (i + 1) % n;
              rungs.push([lerp(leftRail[i], leftRail[i1], t), lerp(rightRail[i], rightRail[i1], t)]);
              break;
            }
          }
        }
      }
      return rungs;
    }

    const chains = splitIntoSmoothChains(n, closed, isSharp);
    for (const chainIdx of chains) {
      const startIdx = chainIdx[0];
      const endIdx = chainIdx[chainIdx.length - 1];
      let startTrim = cfg.end_margin;
      let endTrim = cfg.end_margin;
      if (isSharp[startIdx]) {
        startTrim = cfg.offset_mode === "IN_PLANE"
          ? halfW * Math.tan(Math.min(Math.PI * 0.45, turnAngles[startIdx] * 0.5)) + rungClear
          : rungClear;
      }
      if (isSharp[endIdx]) {
        endTrim = cfg.offset_mode === "IN_PLANE"
          ? halfW * Math.tan(Math.min(Math.PI * 0.45, turnAngles[endIdx] * 0.5)) + rungClear
          : rungClear;
      }
      const cum = [0];
      for (let k = 0; k < chainIdx.length - 1; k++) {
        cum.push(cum[cum.length - 1] + dist(pts[chainIdx[k + 1]], pts[chainIdx[k]]));
      }
      const total = cum[cum.length - 1];
      const usable = total - startTrim - endTrim;
      let sVals = [];
      if (usable <= EPS) {
        if (total >= Math.max(startTrim, endTrim) && total >= cfg.rung_radius * 2.5) sVals = [total * 0.5];
      } else {
        const count = Math.max(1, Math.floor(usable / cfg.rung_spacing) + 1);
        if (count === 1) sVals = [startTrim + usable * 0.5];
        else {
          const step = usable / (count - 1);
          for (let r = 0; r < count; r++) sVals.push(startTrim + r * step);
        }
      }

      for (const s of sVals) {
        for (let k = 0; k < chainIdx.length - 1; k++) {
          const s0 = cum[k];
          const s1 = cum[k + 1];
          if (s <= s1 + EPS || k === chainIdx.length - 2) {
            const i0 = chainIdx[k];
            const i1 = chainIdx[k + 1];
            if (isSharp[i0] || isSharp[i1]) {
              const segVec = sub(pts[i1], pts[i0]);
              const segLen = vlen(segVec);
              if (segLen > EPS) {
                const segDir = mul(segVec, 1 / segLen);
                const perp = cfg.offset_mode === "IN_PLANE"
                  ? mul(norm(cross(segDir, normal)), halfW)
                  : mul(normal, halfW);
                const localS = Math.max(0, Math.min(segLen, s - s0));
                const center = add(pts[i0], mul(segDir, localS));
                rungs.push([sub(center, perp), add(center, perp)]);
                break;
              }
            }
            const span = s1 - s0;
            const t = span <= EPS ? 0 : Math.max(0, Math.min(1, (s - s0) / span));
            rungs.push([lerp(leftRail[i0], leftRail[i1], t), lerp(rightRail[i0], rightRail[i1], t)]);
            break;
          }
        }
      }
    }

    if (cfg.corner_rungs) {
      for (let i = 0; i < n; i++) {
        if (isSharp[i]) rungs.push([[...leftRail[i]], [...rightRail[i]]]);
      }
    }
    return rungs;
  }

  function unitProfile(profile, segments) {
    if (profile === "RECTANGLE") {
      return [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    }
    const seg = Math.max(4, segments);
    const pts = [];
    for (let i = 0; i < seg; i++) {
      const a = (2 * Math.PI * i) / seg;
      pts.push([Math.cos(a), Math.sin(a)]);
    }
    return pts;
  }

  function buildPreviewGeometry(paths, cfg) {
    const pos = [];
    const nrm = [];
    const wire = [];
    const rails2D = [];
    const rungs2D = [];
    let rungCount = 0;

    const pushTri = (a, b, c) => {
      const fn = norm(cross(sub(b, a), sub(c, a)));
      pos.push(...a, ...b, ...c);
      nrm.push(...fn, ...fn, ...fn);
      wire.push(...a, ...b, ...b, ...c, ...c, ...a);
    };

    const pushQuad = (a, b, c, d) => {
      pushTri(a, b, c);
      pushTri(a, c, d);
    };

    const pushCap = (ring, reverse) => {
      const c = [0, 0, 0];
      for (const p of ring) {
        c[0] += p[0];
        c[1] += p[1];
        c[2] += p[2];
      }
      c[0] /= ring.length;
      c[1] /= ring.length;
      c[2] /= ring.length;
      for (let i = 0; i < ring.length; i++) {
        const a = ring[i];
        const b = ring[(i + 1) % ring.length];
        if (reverse) pushTri(c, b, a);
        else pushTri(c, a, b);
      }
    };

    const sweepRail = (railPts, miters, normal, closed) => {
      const n = railPts.length;
      if (n < (closed ? 3 : 2)) return;
      const prof = unitProfile(cfg.rail_profile, cfg.rail_segments);
      const rU = cfg.rail_radius;
      const rV = cfg.rail_profile === "ROUND" ? cfg.rail_radius : cfg.rail_depth;
      const rings = [];

      for (let i = 0; i < n; i++) {
        let uVec;
        if (cfg.offset_mode === "IN_PLANE") {
          uVec = mul(miters[i], rU);
        } else {
          const dIn = closed
            ? sub(railPts[i], railPts[(i - 1 + n) % n])
            : i === 0
              ? sub(railPts[1], railPts[0])
              : sub(railPts[i], railPts[i - 1]);
          const dOut = closed
            ? sub(railPts[(i + 1) % n], railPts[i])
            : i === n - 1
              ? sub(railPts[n - 1], railPts[n - 2])
              : sub(railPts[i + 1], railPts[i]);
          const nIn = vlen(dIn) > EPS ? norm(cross(norm(dIn), normal)) : [1, 0, 0];
          const nOut = vlen(dOut) > EPS ? norm(cross(norm(dOut), normal)) : nIn;
          const m = add(nIn, nOut);
          if (vlen(m) > EPS) {
            const mn = norm(m);
            const den = dot(mn, nOut);
            const sc = Math.min(cfg.miter_limit, Math.abs(den) > 1e-4 ? 1 / den : cfg.miter_limit);
            uVec = mul(mn, sc * rU);
          } else {
            uVec = mul(nOut, rU);
          }
        }
        const vVec = mul(normal, rV);
        rings.push(prof.map(([u, v]) => add(railPts[i], add(mul(uVec, u), mul(vVec, v)))));
      }

      const segCount = closed ? n : n - 1;
      const rLen = prof.length;
      for (let i = 0; i < segCount; i++) {
        const r0 = rings[i];
        const r1 = rings[(i + 1) % n];
        for (let j = 0; j < rLen; j++) {
          const jn = (j + 1) % rLen;
          pushQuad(r0[j], r0[jn], r1[jn], r1[j]);
        }
      }
      if (!closed) {
        pushCap(rings[0], true);
        pushCap(rings[rings.length - 1], false);
      }
    };

    const addRung = (p0, p1, normal) => {
      const axis = sub(p1, p0);
      const l = vlen(axis);
      if (l <= EPS) return;
      const dir = mul(axis, 1 / l);
      const a = cfg.rung_extension ? sub(p0, mul(dir, cfg.rung_extension)) : p0;
      const b = cfg.rung_extension ? add(p1, mul(dir, cfg.rung_extension)) : p1;

      let vVec = sub(normal, mul(dir, dot(normal, dir)));
      if (vlen(vVec) <= EPS) {
        const ref = Math.abs(dir[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
        vVec = norm(cross(dir, ref));
      } else {
        vVec = norm(vVec);
      }
      const uVec = norm(cross(dir, vVec));
      const prof = unitProfile(cfg.rung_profile, cfg.rung_segments);
      const rU = cfg.rung_radius;
      const rV = cfg.rung_profile === "ROUND" ? cfg.rung_radius : cfg.rung_depth;
      const ring0 = prof.map(([u, v]) => add(a, add(mul(uVec, u * rU), mul(vVec, v * rV))));
      const ring1 = prof.map(([u, v]) => add(b, add(mul(uVec, u * rU), mul(vVec, v * rV))));
      const rLen = prof.length;
      for (let j = 0; j < rLen; j++) {
        const jn = (j + 1) % rLen;
        pushQuad(ring0[j], ring0[jn], ring1[jn], ring1[j]);
      }
      pushCap(ring0, true);
      pushCap(ring1, false);
    };

    const halfW = cfg.ladder_width * 0.5;
    for (const path of paths) {
      const pts = path.points;
      if (pts.length < (path.closed ? 3 : 2)) continue;
      const normal = detectPlaneNormal(pts, cfg.plane_mode);
      const { miters, turnAngles } = computeCornerFrames(pts, path.closed, normal, cfg.miter_limit);
      let leftRail, rightRail;
      if (cfg.offset_mode === "IN_PLANE") {
        leftRail = pts.map((p, i) => sub(p, mul(miters[i], halfW)));
        rightRail = pts.map((p, i) => add(p, mul(miters[i], halfW)));
      } else {
        const off = mul(normal, halfW);
        leftRail = pts.map((p) => sub(p, off));
        rightRail = pts.map((p) => add(p, off));
      }

      rails2D.push({ points: leftRail, closed: path.closed });
      rails2D.push({ points: rightRail, closed: path.closed });
      sweepRail(leftRail, miters, normal, path.closed);
      sweepRail(rightRail, miters, normal, path.closed);

      const rungs = computeRungs(path, leftRail, rightRail, turnAngles, normal, cfg);
      rungCount += rungs.length;
      for (const [rl, rr] of rungs) {
        rungs2D.push([rl, rr]);
        addRung(rl, rr, normal);
      }
    }

    let min = [Infinity, Infinity, Infinity];
    let max = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < pos.length; i += 3) {
      for (let k = 0; k < 3; k++) {
        if (pos[i + k] < min[k]) min[k] = pos[i + k];
        if (pos[i + k] > max[k]) max[k] = pos[i + k];
      }
    }
    if (!pos.length) {
      min = [0, 0, 0];
      max = [0, 0, 0];
    }

    return {
      positions: new Float32Array(pos),
      normals: new Float32Array(nrm),
      wireLines: new Float32Array(wire),
      triCount: pos.length / 9,
      rungCount,
      rails2D,
      rungs2D,
      bounds: { min, max },
    };
  }

  function buildClientStlBinary(positions, normals, scale) {
    const triCount = positions.length / 9;
    const buf = new ArrayBuffer(84 + triCount * 50);
    const view = new DataView(buf);
    view.setUint32(80, triCount, true);
    let offset = 84;
    for (let t = 0; t < triCount; t++) {
      const i = t * 9;
      view.setFloat32(offset, normals[i], true);
      view.setFloat32(offset + 4, normals[i + 1], true);
      view.setFloat32(offset + 8, normals[i + 2], true);
      for (let v = 0; v < 9; v++) {
        view.setFloat32(offset + 12 + v * 4, positions[i + v] * scale, true);
      }
      view.setUint16(offset + 48, 0, true);
      offset += 50;
    }
    return new Blob([buf], { type: "model/stl" });
  }

  // ---------------------------------------------------------------------------
  // WebGL2 3D Viewport
  // ---------------------------------------------------------------------------
  class Viewport3D {
    constructor(canvas) {
      this.canvas = canvas;
      this.gl = canvas.getContext("webgl2", { antialias: true, alpha: false });
      this.yaw = 0.68;
      this.pitch = 0.85;
      this.distance = 8.0;
      this.target = [0, 0, 0];
      this.wireframe = false;
      this.meshCount = 0;
      this.wireCount = 0;
      this.gridCount = 0;

      if (this.gl) {
        this._initGL();
        this._buildGrid();
      }
      this._initPointer();
    }

    _compile(type, src) {
      const gl = this.gl;
      const sh = gl.createShader(type);
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      return sh;
    }

    _link(vsSrc, fsSrc) {
      const gl = this.gl;
      const p = gl.createProgram();
      gl.attachShader(p, this._compile(gl.VERTEX_SHADER, vsSrc));
      gl.attachShader(p, this._compile(gl.FRAGMENT_SHADER, fsSrc));
      gl.linkProgram(p);
      return p;
    }

    _initGL() {
      const gl = this.gl;
      const meshVS = `#version 300 es
        layout(location=0) in vec3 aPos;
        layout(location=1) in vec3 aNrm;
        uniform mat4 uMVP;
        out vec3 vNrm;
        out vec3 vPos;
        void main() {
          vNrm = aNrm;
          vPos = aPos;
          gl_Position = uMVP * vec4(aPos, 1.0);
        }`;
      const meshFS = `#version 300 es
        precision highp float;
        in vec3 vNrm;
        in vec3 vPos;
        uniform vec3 uCamPos;
        out vec4 fragColor;
        void main() {
          vec3 N = normalize(vNrm);
          vec3 V = normalize(uCamPos - vPos);
          vec3 L1 = normalize(vec3(0.55, -0.45, 0.85));
          vec3 L2 = normalize(vec3(-0.7, 0.5, 0.35));
          float diff1 = max(dot(N, L1), 0.0);
          float diff2 = max(dot(N, L2), 0.0) * 0.4;
          vec3 H = normalize(L1 + V);
          float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.38;
          float hemi = 0.24 + 0.16 * N.z;
          vec3 baseCol = vec3(0.70, 0.78, 0.88);
          vec3 col = baseCol * (hemi + diff1 * 0.75 + diff2) + vec3(0.45, 0.82, 1.0) * spec;
          fragColor = vec4(col, 1.0);
        }`;
      const lineVS = `#version 300 es
        layout(location=0) in vec3 aPos;
        layout(location=1) in vec3 aCol;
        uniform mat4 uMVP;
        out vec3 vCol;
        void main() {
          vCol = aCol;
          gl_Position = uMVP * vec4(aPos, 1.0);
        }`;
      const lineFS = `#version 300 es
        precision highp float;
        in vec3 vCol;
        out vec4 fragColor;
        void main() { fragColor = vec4(vCol, 1.0); }`;

      this.meshProg = this._link(meshVS, meshFS);
      this.lineProg = this._link(lineVS, lineFS);

      this.meshVAO = gl.createVertexArray();
      this.posBuf = gl.createBuffer();
      this.nrmBuf = gl.createBuffer();

      this.wireVAO = gl.createVertexArray();
      this.wireBuf = gl.createBuffer();

      this.gridVAO = gl.createVertexArray();
      this.gridPosBuf = gl.createBuffer();
      this.gridColBuf = gl.createBuffer();
    }

    _buildGrid() {
      const gl = this.gl;
      const gp = [];
      const gc = [];
      const extent = 12;
      for (let i = -extent; i <= extent; i++) {
        const major = i % 5 === 0;
        const c = major ? [0.22, 0.28, 0.36] : [0.13, 0.17, 0.23];
        if (i === 0) {
          gp.push(-extent, 0, -0.002, extent, 0, -0.002);
          gc.push(0.65, 0.24, 0.26, 0.65, 0.24, 0.26);
          gp.push(0, -extent, -0.002, 0, extent, -0.002);
          gc.push(0.24, 0.62, 0.32, 0.24, 0.62, 0.32);
        } else {
          gp.push(-extent, i, -0.002, extent, i, -0.002);
          gc.push(...c, ...c);
          gp.push(i, -extent, -0.002, i, extent, -0.002);
          gc.push(...c, ...c);
        }
      }
      // Z axis indicator
      gp.push(0, 0, 0, 0, 0, 1.2);
      gc.push(0.25, 0.55, 0.95, 0.25, 0.55, 0.95);
      this.gridCount = gp.length / 3;

      gl.bindVertexArray(this.gridVAO);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridPosBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gp), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.gridColBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gc), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
    }

    updateMesh(geom) {
      if (!this.gl) return;
      const gl = this.gl;
      this.meshCount = geom.positions.length / 3;
      this.wireCount = geom.wireLines.length / 3;

      gl.bindVertexArray(this.meshVAO);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.posBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geom.positions, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

      gl.bindBuffer(gl.ARRAY_BUFFER, this.nrmBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geom.normals, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

      gl.bindVertexArray(this.wireVAO);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.wireBuf);
      gl.bufferData(gl.ARRAY_BUFFER, geom.wireLines, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.disableVertexAttribArray(1);
      gl.vertexAttrib3f(1, 0.14, 0.72, 0.95);

      gl.bindVertexArray(null);
      this.render();
    }

    frameBounds(bounds) {
      const cx = (bounds.min[0] + bounds.max[0]) * 0.5;
      const cy = (bounds.min[1] + bounds.max[1]) * 0.5;
      const cz = (bounds.min[2] + bounds.max[2]) * 0.5;
      const span = Math.max(
        1.5,
        bounds.max[0] - bounds.min[0],
        bounds.max[1] - bounds.min[1],
        bounds.max[2] - bounds.min[2]
      );
      this.target = [cx, cy, cz];
      this.distance = span * 1.45;
      this.yaw = 0.65;
      this.pitch = 0.85;
      this.render();
    }

    _initPointer() {
      let dragging = false;
      let panMode = false;
      let lx = 0;
      let ly = 0;
      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      this.canvas.addEventListener("pointerdown", (e) => {
        dragging = true;
        panMode = e.button === 2 || e.shiftKey;
        lx = e.clientX;
        ly = e.clientY;
        this.canvas.setPointerCapture(e.pointerId);
      });
      this.canvas.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lx;
        const dy = e.clientY - ly;
        lx = e.clientX;
        ly = e.clientY;
        if (panMode) {
          const right = [Math.cos(this.yaw), -Math.sin(this.yaw), 0];
          const fwd = [-Math.sin(this.yaw) * Math.sin(this.pitch), -Math.cos(this.yaw) * Math.sin(this.pitch), Math.cos(this.pitch)];
          const up = cross(right, fwd);
          const scale = this.distance * 0.0018;
          this.target = add(this.target, add(mul(right, -dx * scale), mul(up, dy * scale)));
        } else {
          this.yaw += dx * 0.008;
          this.pitch = Math.max(0.08, Math.min(Math.PI - 0.08, this.pitch - dy * 0.008));
        }
        this.render();
      });
      const up = () => { dragging = false; };
      this.canvas.addEventListener("pointerup", up);
      this.canvas.addEventListener("pointercancel", up);
      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        this.distance = Math.max(0.4, Math.min(120, this.distance * (e.deltaY > 0 ? 1.12 : 0.89)));
        this.render();
      }, { passive: false });
    }

    _mat4Mul(a, b) {
      const out = new Float32Array(16);
      for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
          out[c * 4 + r] =
            a[0 * 4 + r] * b[c * 4 + 0] +
            a[1 * 4 + r] * b[c * 4 + 1] +
            a[2 * 4 + r] * b[c * 4 + 2] +
            a[3 * 4 + r] * b[c * 4 + 3];
        }
      }
      return out;
    }

    _perspective(fov, aspect, near, far) {
      const f = 1 / Math.tan(fov * 0.5);
      const nf = 1 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, 2 * far * near * nf, 0,
      ]);
    }

    _lookAt(eye, target, up) {
      const z = norm(sub(eye, target));
      const x = norm(cross(up, z));
      const y = cross(z, x);
      return new Float32Array([
        x[0], y[0], z[0], 0,
        x[1], y[1], z[1], 0,
        x[2], y[2], z[2], 0,
        -dot(x, eye), -dot(y, eye), -dot(z, eye), 1,
      ]);
    }

    render() {
      if (!this.gl) return;
      const gl = this.gl;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }

      gl.viewport(0, 0, w, h);
      gl.clearColor(0.055, 0.075, 0.105, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      const eye = [
        this.target[0] + this.distance * Math.sin(this.pitch) * Math.sin(this.yaw),
        this.target[1] - this.distance * Math.sin(this.pitch) * Math.cos(this.yaw),
        this.target[2] + this.distance * Math.cos(this.pitch),
      ];
      const proj = this._perspective((45 * Math.PI) / 180, w / h, 0.05, 250);
      const view = this._lookAt(eye, this.target, [0, 0, 1]);
      const mvp = this._mat4Mul(proj, view);

      // Grid
      gl.useProgram(this.lineProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, "uMVP"), false, mvp);
      gl.bindVertexArray(this.gridVAO);
      gl.drawArrays(gl.LINES, 0, this.gridCount);

      // Ladder solid mesh
      if (this.meshCount > 0) {
        gl.useProgram(this.meshProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, "uMVP"), false, mvp);
        gl.uniform3fv(gl.getUniformLocation(this.meshProg, "uCamPos"), new Float32Array(eye));
        gl.bindVertexArray(this.meshVAO);
        gl.drawArrays(gl.TRIANGLES, 0, this.meshCount);
      }

      // Optional wireframe overlay
      if (this.wireframe && this.wireCount > 0) {
        gl.useProgram(this.lineProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.lineProg, "uMVP"), false, mvp);
        gl.bindVertexArray(this.wireVAO);
        gl.drawArrays(gl.LINES, 0, this.wireCount);
      }
      gl.bindVertexArray(null);
    }
  }

  // ---------------------------------------------------------------------------
  // Interactive 2D Blueprint Canvas
  // ---------------------------------------------------------------------------
  class Blueprint2D {
    constructor(canvas, app) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.app = app;
      this.zoom = 72; // pixels per meter
      this.panX = 0;
      this.panY = 0;
      this.mouseWorld = [0, 0];
      this.draft = null;
      this.panning = false;
      this._initPointer();
    }

    worldToScreen(wx, wy) {
      const cw = this.canvas.clientWidth;
      const ch = this.canvas.clientHeight;
      return [cw * 0.5 + (wx - this.panX) * this.zoom, ch * 0.5 - (wy - this.panY) * this.zoom];
    }

    screenToWorld(sx, sy) {
      const cw = this.canvas.clientWidth;
      const ch = this.canvas.clientHeight;
      return [this.panX + (sx - cw * 0.5) / this.zoom, this.panY - (sy - ch * 0.5) / this.zoom];
    }

    snap(wx, wy) {
      if (!this.app.gridSnap) return [wx, wy];
      const step = Math.max(0.05, this.app.gridStep);
      return [Math.round(wx / step) * step, Math.round(wy / step) * step];
    }

    fitShapes(shapes) {
      if (!shapes.length) {
        this.panX = 0;
        this.panY = 0;
        this.zoom = 72;
        this.render();
        return;
      }
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const s of shapes) {
        for (const p of s.points) {
          if (p[0] < minX) minX = p[0];
          if (p[0] > maxX) maxX = p[0];
          if (p[1] < minY) minY = p[1];
          if (p[1] > maxY) maxY = p[1];
        }
      }
      this.panX = (minX + maxX) * 0.5;
      this.panY = (minY + maxY) * 0.5;
      const spanX = Math.max(1, maxX - minX);
      const spanY = Math.max(1, maxY - minY);
      const cw = Math.max(200, this.canvas.clientWidth);
      const ch = Math.max(200, this.canvas.clientHeight);
      this.zoom = Math.max(12, Math.min(260, 0.72 * Math.min(cw / spanX, ch / spanY)));
      this.render();
    }

    _circleFrom3Pts(p1, p2, p3, segments) {
      const ax = p1[0], ay = p1[1];
      const bx = p2[0], by = p2[1];
      const cx = p3[0], cy = p3[1];
      const d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
      if (Math.abs(d) < 1e-6) return [p1, p3, p2];
      const ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d;
      const uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d;
      const r = Math.hypot(ax - ux, ay - uy);
      const a1 = Math.atan2(ay - uy, ax - ux);
      const a2 = Math.atan2(by - uy, bx - ux);
      const a3 = Math.atan2(cy - uy, cx - ux);
      const normA = (a) => ((a % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
      const ccw13 = normA(a3 - a1);
      const ccw12 = normA(a2 - a1);
      let delta = ccw12;
      if (ccw13 > ccw12) {
        // p3 is NOT on the CCW arc from p1 to p2, so go CW
        delta = ccw12 - 2 * Math.PI;
      }
      const pts = [];
      for (let i = 0; i <= segments; i++) {
        const ang = a1 + (delta * i) / segments;
        pts.push([ux + r * Math.cos(ang), uy + r * Math.sin(ang), 0]);
      }
      return pts;
    }

    _initPointer() {
      let lastScreen = [0, 0];

      this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
      this.canvas.addEventListener("pointerdown", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        lastScreen = [sx, sy];

        if (e.button === 2 || e.button === 1 || (this.app.activeTool === "select" && e.button === 0)) {
          if (this.app.activeTool === "select") {
            const w = this.screenToWorld(sx, sy);
            const hit = this.app.hitTestShape(w[0], w[1], 10 / this.zoom);
            this.app.selectShape(hit ? hit.id : null);
          }
          this.panning = true;
          this.canvas.setPointerCapture(e.pointerId);
          return;
        }

        const [wx, wy] = this.snap(...this.screenToWorld(sx, sy));
        const tool = this.app.activeTool;

        if (tool === "delete") {
          const raw = this.screenToWorld(sx, sy);
          const hit = this.app.hitTestShape(raw[0], raw[1], 14 / this.zoom);
          if (hit) this.app.deleteShape(hit.id);
          return;
        }
        if (tool === "line") {
          this.draft = { tool: "line", p0: [wx, wy, 0], p1: [wx, wy, 0] };
        } else if (tool === "rect" || tool === "circle" || tool === "polygon") {
          this.draft = { tool, p0: [wx, wy, 0], p1: [wx, wy, 0] };
        } else if (tool === "polyline") {
          if (!this.draft || this.draft.tool !== "polyline") {
            this.draft = { tool: "polyline", points: [[wx, wy, 0]], cursor: [wx, wy, 0] };
          } else {
            const last = this.draft.points[this.draft.points.length - 1];
            if (dist(last, [wx, wy, 0]) > 1e-4) this.draft.points.push([wx, wy, 0]);
          }
        } else if (tool === "arc") {
          if (!this.draft || this.draft.tool !== "arc") {
            this.draft = { tool: "arc", step: 1, p0: [wx, wy, 0], p1: [wx, wy, 0], p2: [wx, wy, 0] };
          } else if (this.draft.step === 1) {
            if (dist(this.draft.p0, [wx, wy, 0]) > 1e-4) {
              this.draft.p1 = [wx, wy, 0];
              this.draft.p2 = [wx, wy, 0];
              this.draft.step = 2;
            }
          } else if (this.draft.step === 2) {
            const pts = this._circleFrom3Pts(this.draft.p0, this.draft.p1, [wx, wy, 0], Math.max(12, this.app.cfg.curve_resolution));
            this.app.addSketchShape(pts, false, "Arc", "arc");
            this.draft = null;
          }
        }
        this.render();
      });

      this.canvas.addEventListener("pointermove", (e) => {
        const rect = this.canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;

        if (this.panning) {
          this.panX -= (sx - lastScreen[0]) / this.zoom;
          this.panY += (sy - lastScreen[1]) / this.zoom;
          lastScreen = [sx, sy];
          this.render();
          return;
        }

        const [wx, wy] = this.snap(...this.screenToWorld(sx, sy));
        this.mouseWorld = [wx, wy];
        document.getElementById("coordReadout").textContent = `X: ${wx.toFixed(2)}  Y: ${wy.toFixed(2)} m`;

        if (this.draft) {
          if (this.draft.tool === "polyline") this.draft.cursor = [wx, wy, 0];
          else if (this.draft.tool === "arc" && this.draft.step === 1) this.draft.p1 = [wx, wy, 0];
          else if (this.draft.tool === "arc" && this.draft.step === 2) this.draft.p2 = [wx, wy, 0];
          else this.draft.p1 = [wx, wy, 0];
          this.render();
        }
      });

      this.canvas.addEventListener("pointerup", () => {
        if (this.panning) {
          this.panning = false;
          return;
        }
        if (!this.draft) return;
        const d = this.draft;
        if (d.tool === "line") {
          if (dist(d.p0, d.p1) > 1e-4) this.app.addSketchShape([d.p0, d.p1], false, "Line", "line");
          this.draft = null;
        } else if (d.tool === "rect") {
          const x0 = Math.min(d.p0[0], d.p1[0]);
          const x1 = Math.max(d.p0[0], d.p1[0]);
          const y0 = Math.min(d.p0[1], d.p1[1]);
          const y1 = Math.max(d.p0[1], d.p1[1]);
          if (x1 - x0 > 1e-4 && y1 - y0 > 1e-4) {
            this.app.addSketchShape([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], true, "Rectangle", "polygon");
          }
          this.draft = null;
        } else if (d.tool === "polygon" || d.tool === "circle") {
          const r = dist(d.p0, d.p1);
          if (r > 1e-4) {
            const segs = d.tool === "circle" ? Math.max(24, this.app.cfg.curve_resolution * 2) : Math.max(3, this.app.polygonSides);
            const a0 = Math.atan2(d.p1[1] - d.p0[1], d.p1[0] - d.p0[0]);
            const pts = [];
            for (let k = 0; k < segs; k++) {
              const a = a0 + (2 * Math.PI * k) / segs;
              pts.push([d.p0[0] + r * Math.cos(a), d.p0[1] + r * Math.sin(a), 0]);
            }
            this.app.addSketchShape(pts, true, d.tool === "circle" ? "Circle" : `${segs}-Gon`, d.tool);
          }
          this.draft = null;
        }
        this.render();
      });

      this.canvas.addEventListener("dblclick", () => {
        if (this.draft && this.draft.tool === "polyline") {
          if (this.draft.points.length >= 2) {
            this.app.addSketchShape(this.draft.points, false, "Polyline", "polyline");
          }
          this.draft = null;
          this.render();
        }
      });

      this.canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const rect = this.canvas.getBoundingClientRect();
        const sx = e.clientX - rect.left;
        const sy = e.clientY - rect.top;
        const before = this.screenToWorld(sx, sy);
        this.zoom = Math.max(10, Math.min(400, this.zoom * (e.deltaY > 0 ? 0.89 : 1.12)));
        const after = this.screenToWorld(sx, sy);
        this.panX += before[0] - after[0];
        this.panY += before[1] - after[1];
        this.render();
      }, { passive: false });
    }

    finishDraft() {
      if (this.draft && this.draft.tool === "polyline" && this.draft.points.length >= 2) {
        this.app.addSketchShape(this.draft.points, false, "Polyline", "polyline");
      }
      this.draft = null;
      this.render();
    }

    cancelDraft() {
      this.draft = null;
      this.render();
    }

    render() {
      const ctx = this.ctx;
      const dpr = window.devicePixelRatio || 1;
      const cw = Math.max(1, this.canvas.clientWidth);
      const ch = Math.max(1, this.canvas.clientHeight);
      if (this.canvas.width !== Math.floor(cw * dpr) || this.canvas.height !== Math.floor(ch * dpr)) {
        this.canvas.width = Math.floor(cw * dpr);
        this.canvas.height = Math.floor(ch * dpr);
      }
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.fillStyle = "#0a0e14";
      ctx.fillRect(0, 0, cw, ch);

      // Adaptive Grid
      const minW = this.screenToWorld(0, ch);
      const maxW = this.screenToWorld(cw, 0);
      const step = this.zoom < 30 ? 1.0 : this.zoom < 85 ? 0.5 : 0.25;
      const xStart = Math.floor(minW[0] / step) * step;
      const yStart = Math.floor(minW[1] / step) * step;

      ctx.lineWidth = 1;
      for (let x = xStart; x <= maxW[0]; x += step) {
        const [sx] = this.worldToScreen(x, 0);
        const isAxis = Math.abs(x) < 1e-6;
        const isMajor = Math.abs(x - Math.round(x)) < 1e-6;
        ctx.strokeStyle = isAxis ? "rgba(52, 211, 153, 0.35)" : isMajor ? "rgba(148, 163, 184, 0.14)" : "rgba(148, 163, 184, 0.05)";
        ctx.beginPath();
        ctx.moveTo(sx, 0);
        ctx.lineTo(sx, ch);
        ctx.stroke();
      }
      for (let y = yStart; y <= maxW[1]; y += step) {
        const [, sy] = this.worldToScreen(0, y);
        const isAxis = Math.abs(y) < 1e-6;
        const isMajor = Math.abs(y - Math.round(y)) < 1e-6;
        ctx.strokeStyle = isAxis ? "rgba(248, 113, 113, 0.35)" : isMajor ? "rgba(148, 163, 184, 0.14)" : "rgba(148, 163, 184, 0.05)";
        ctx.beginPath();
        ctx.moveTo(0, sy);
        ctx.lineTo(cw, sy);
        ctx.stroke();
      }

      const drawPoly = (pts, closed) => {
        if (!pts.length) return;
        ctx.beginPath();
        const [sx0, sy0] = this.worldToScreen(pts[0][0], pts[0][1]);
        ctx.moveTo(sx0, sy0);
        for (let i = 1; i < pts.length; i++) {
          const [sx, sy] = this.worldToScreen(pts[i][0], pts[i][1]);
          ctx.lineTo(sx, sy);
        }
        if (closed) ctx.closePath();
        ctx.stroke();
      };

      const preview = this.app.lastPreview;
      // 1. Offset Rails
      if (preview) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.72)";
        ctx.lineWidth = 2;
        for (const r of preview.rails2D) drawPoly(r.points, r.closed);

        // 2. Rungs
        ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
        ctx.lineWidth = 2;
        for (const [a, b] of preview.rungs2D) {
          const [ax, ay] = this.worldToScreen(a[0], a[1]);
          const [bx, by] = this.worldToScreen(b[0], b[1]);
          ctx.beginPath();
          ctx.moveTo(ax, ay);
          ctx.lineTo(bx, by);
          ctx.stroke();
        }
      }

      // 3. Centerlines
      for (const s of this.app.shapes) {
        const isSel = s.id === this.app.selectedShapeId;
        ctx.save();
        ctx.strokeStyle = isSel ? "#ffffff" : "rgba(148, 163, 184, 0.45)";
        ctx.lineWidth = isSel ? 2.2 : 1.1;
        if (!isSel) ctx.setLineDash([4, 4]);
        drawPoly(s.points, s.closed);
        ctx.restore();
      }

      // 4. Active Draft
      if (this.draft) {
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        const d = this.draft;
        if (d.tool === "line") drawPoly([d.p0, d.p1], false);
        else if (d.tool === "polyline") drawPoly([...d.points, d.cursor], false);
        else if (d.tool === "arc") {
          if (d.step === 1) drawPoly([d.p0, d.p1], false);
          else drawPoly(this._circleFrom3Pts(d.p0, d.p1, d.p2, 16), false);
        } else if (d.tool === "rect") {
          const x0 = Math.min(d.p0[0], d.p1[0]);
          const x1 = Math.max(d.p0[0], d.p1[0]);
          const y0 = Math.min(d.p0[1], d.p1[1]);
          const y1 = Math.max(d.p0[1], d.p1[1]);
          drawPoly([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], true);
        } else if (d.tool === "polygon" || d.tool === "circle") {
          const r = dist(d.p0, d.p1);
          const segs = d.tool === "circle" ? 32 : Math.max(3, this.app.polygonSides);
          const a0 = Math.atan2(d.p1[1] - d.p0[1], d.p1[0] - d.p0[0]);
          const pts = [];
          for (let k = 0; k < segs; k++) {
            const a = a0 + (2 * Math.PI * k) / segs;
            pts.push([d.p0[0] + r * Math.cos(a), d.p0[1] + r * Math.sin(a), 0]);
          }
          drawPoly(pts, true);
        }
      }

      ctx.restore();
    }
  }

  // ---------------------------------------------------------------------------
  // Application Controller
  // ---------------------------------------------------------------------------
  const PRESETS = {
    floorplan: `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600" viewBox="0 0 800 600">
      <polygon id="outer_frame" points="100,100 700,100 700,500 100,500"/>
      <line id="bridge_span" x1="100" y1="300" x2="460" y2="300"/>
      <path id="bay_arc" d="M 460 300 A 120 120 0 0 1 700 300"/>
    </svg>`,
    spiral_arcs: `<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600">
      <circle id="outer_ring" cx="300" cy="300" r="220"/>
      <path id="inner_arc_1" d="M 150 300 A 150 150 0 0 1 450 300"/>
      <path id="inner_arc_2" d="M 150 340 C 210 460, 390 460, 450 340"/>
      <line id="center_bridge" x1="150" y1="300" x2="450" y2="300"/>
    </svg>`,
    truss_poly: `<svg xmlns="http://www.w3.org/2000/svg" width="700" height="500" viewBox="0 0 700 500">
      <polygon id="hex_truss" points="350,60 560,180 560,360 350,460 140,360 140,180"/>
      <polyline id="inner_zig" points="140,270 280,180 420,360 560,270"/>
    </svg>`,
    empty: "",
  };

  class LadderForgeApp {
    constructor() {
      this.cfg = {
        ladder_width: 0.45,
        offset_mode: "IN_PLANE",
        plane_mode: "AUTO",
        rail_profile: "ROUND",
        rail_radius: 0.025,
        rail_depth: 0.035,
        rail_segments: 12,
        rung_spacing: 0.30,
        rung_profile: "ROUND",
        rung_radius: 0.015,
        rung_depth: 0.015,
        rung_segments: 10,
        end_margin: 0.15,
        rung_extension: 0.0,
        corner_rungs: false,
        curve_resolution: 16,
        miter_limit: 2.5,
        separate_outputs: "PER_OBJECT",
        svg_scale_mode: "AUTO_FIT",
        svg_scale: 0.01,
        svg_fit_size: 8.0,
        svg_center: true,
        auto_export_stl: true,
        stl_export_mode: "COMBINED",
        stl_scale: 1000,
        stl_ascii: false,
      };

      this.shapes = [];
      this.rawSvgText = null;
      this.sourceMode = "raw_svg"; // 'raw_svg' | 'sketch'
      this.docName = "sample_shapes";
      this.selectedShapeId = null;
      this.activeTool = "select";
      this.gridSnap = true;
      this.gridStep = 0.25;
      this.polygonSides = 6;
      this.blenderOnline = false;
      this.lastPreview = null;

      this.view3d = new Viewport3D(document.getElementById("canvas3d"));
      this.view2d = new Blueprint2D(document.getElementById("canvas2d"), this);

      this._bindUI();
      this._checkHealth();
      this.loadPreset("sample_svg");

      window.addEventListener("resize", () => {
        this.view2d.render();
        this.view3d.render();
      });
    }

    _setStatus(msg, kind = "") {
      const el = document.getElementById("exportLog");
      el.textContent = msg;
      el.className = "export-status" + (kind ? ` ${kind}` : "");
    }

    async _checkHealth() {
      const pill = document.getElementById("engineStatus");
      const text = document.getElementById("engineStatusText");
      try {
        const res = await fetch("/api/health");
        const data = await res.json();
        this.blenderOnline = Boolean(data.blender_available);
        if (this.blenderOnline) {
          pill.className = "status-pill online";
          text.textContent = data.blender_version || "Blender Ready";
        } else {
          pill.className = "status-pill offline";
          text.textContent = "Client STL Fallback";
        }
      } catch {
        this.blenderOnline = false;
        pill.className = "status-pill offline";
        text.textContent = "Standalone Mode";
      }
    }

    _bindUI() {
      // View tabs
      document.querySelectorAll(".view-tab").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll(".view-tab").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          document.getElementById("viewportArea").setAttribute("data-mode", btn.dataset.view);
          setTimeout(() => {
            this.view2d.render();
            this.view3d.render();
          }, 20);
        });
      });

      // Sketch tools
      const hints = {
        select: "Drag to pan, scroll to zoom. Click a shape to highlight.",
        line: "Click and drag to draw a 2D line ladder.",
        polyline: "Click points to add vertices. Double-click or press Enter to finish.",
        arc: "3-Click Arc: 1) Start, 2) End, 3) Point on the arc curve.",
        rect: "Click and drag opposite corners to draw a rectangular polygon.",
        polygon: "Click center and drag outward for a regular N-gon polygon.",
        circle: "Click center and drag outward to draw a circular loop.",
        delete: "Click any shape in the 2D view to remove it.",
      };
      document.querySelectorAll(".tool-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          document.querySelectorAll(".tool-btn").forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          this.activeTool = btn.dataset.tool;
          this.view2d.cancelDraft();
          document.getElementById("toolHint").textContent = hints[this.activeTool] || "";
        });
      });

      window.addEventListener("keydown", (e) => {
        if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
        if (e.key === "Enter") this.view2d.finishDraft();
        else if (e.key === "Escape") this.view2d.cancelDraft();
      });

      document.getElementById("gridSnapToggle").addEventListener("change", (e) => {
        this.gridSnap = e.target.checked;
      });
      document.getElementById("gridSnapSize").addEventListener("change", (e) => {
        this.gridStep = Math.max(0.05, parseFloat(e.target.value) || 0.25);
      });
      document.getElementById("polygonSides").addEventListener("change", (e) => {
        this.polygonSides = Math.max(3, Math.min(24, parseInt(e.target.value, 10) || 6));
      });

      document.getElementById("clearCanvasBtn").addEventListener("click", () => {
        this.shapes = [];
        this.rawSvgText = null;
        this.sourceMode = "sketch";
        this.selectedShapeId = null;
        this.refreshAll(true);
      });

      document.getElementById("fit2dBtn").addEventListener("click", () => this.view2d.fitShapes(this.shapes));
      document.getElementById("reset3dBtn").addEventListener("click", () => {
        if (this.lastPreview) this.view3d.frameBounds(this.lastPreview.bounds);
      });
      document.getElementById("wireframeToggle").addEventListener("change", (e) => {
        this.view3d.wireframe = e.target.checked;
        this.view3d.render();
      });

      document.getElementById("presetSelect").addEventListener("change", (e) => {
        this.loadPreset(e.target.value);
      });

      // SVG Upload & Drop
      const fileInput = document.getElementById("svgFileInput");
      const dropZone = document.getElementById("svgDropZone");
      document.getElementById("uploadSvgBtn").addEventListener("click", () => fileInput.click());
      dropZone.addEventListener("click", () => fileInput.click());
      fileInput.addEventListener("change", (e) => {
        if (e.target.files && e.target.files[0]) this.loadSvgFile(e.target.files[0]);
        e.target.value = "";
      });
      dropZone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
      });
      dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
      dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        const file = e.dataTransfer.files && e.dataTransfer.files[0];
        if (file) this.loadSvgFile(file);
      });

      // Exports
      document.getElementById("exportStlBtn").addEventListener("click", () => this.exportFile("stl"));
      document.getElementById("exportBlendBtn").addEventListener("click", () => this.exportFile("blend"));
      document.getElementById("downloadSvgBtn").addEventListener("click", () => {
        const svg = this.getActiveSvgPayload().svg;
        const blob = new Blob([svg], { type: "image/svg+xml" });
        this._triggerDownload(URL.createObjectURL(blob), `${this.docName}.svg`);
      });

      // Inspector Controls
      const rangeFields = [
        ["ladder_width", (v) => `${v.toFixed(2)} m`],
        ["rail_radius", (v) => `${v.toFixed(3)} m`],
        ["rail_depth", (v) => `${v.toFixed(3)} m`],
        ["rail_segments", (v) => `${Math.round(v)}`],
        ["rung_spacing", (v) => `${v.toFixed(2)} m`],
        ["rung_radius", (v) => `${v.toFixed(3)} m`],
        ["rung_depth", (v) => `${v.toFixed(3)} m`],
        ["rung_segments", (v) => `${Math.round(v)}`],
        ["end_margin", (v) => `${v.toFixed(2)} m`],
        ["rung_extension", (v) => `${v.toFixed(3)} m`],
        ["curve_resolution", (v) => `${Math.round(v)}`],
        ["miter_limit", (v) => `${v.toFixed(1)}`],
        ["svg_fit_size", (v) => `${v.toFixed(1)} m`],
        ["svg_scale", (v) => `${v.toFixed(3)}`],
      ];

      for (const [id, fmt] of rangeFields) {
        const input = document.getElementById(id);
        const readout = document.getElementById(`val_${id}`);
        input.addEventListener("input", () => {
          const val = parseFloat(input.value);
          this.cfg[id] = val;
          readout.textContent = fmt(val);
          if (id.startsWith("svg_") || id === "curve_resolution") {
            if (this.sourceMode === "raw_svg" && this.rawSvgText) {
              this.shapes = parseSvgDocument(this.rawSvgText, this.cfg);
            }
          }
          this.refreshAll(false);
        });
      }

      const selectFields = ["offset_mode", "plane_mode", "rail_profile", "rung_profile", "svg_scale_mode", "stl_export_mode"];
      for (const id of selectFields) {
        document.getElementById(id).addEventListener("change", (e) => {
          this.cfg[id] = e.target.value;
          this._syncConditionalRows();
          if (id === "svg_scale_mode" && this.sourceMode === "raw_svg" && this.rawSvgText) {
            this.shapes = parseSvgDocument(this.rawSvgText, this.cfg);
          }
          this.refreshAll(false);
        });
      }

      document.getElementById("stl_scale").addEventListener("change", (e) => {
        this.cfg.stl_scale = parseFloat(e.target.value) || 1;
      });
      document.getElementById("corner_rungs").addEventListener("change", (e) => {
        this.cfg.corner_rungs = e.target.checked;
        this.refreshAll(false);
      });
      document.getElementById("svg_center").addEventListener("change", (e) => {
        this.cfg.svg_center = e.target.checked;
        if (this.sourceMode === "raw_svg" && this.rawSvgText) {
          this.shapes = parseSvgDocument(this.rawSvgText, this.cfg);
        }
        this.refreshAll(true);
      });
      document.getElementById("stl_ascii").addEventListener("change", (e) => {
        this.cfg.stl_ascii = e.target.checked;
      });

      this._syncConditionalRows();
    }

    _syncConditionalRows() {
      const railRect = this.cfg.rail_profile === "RECTANGLE";
      document.getElementById("row_rail_depth").classList.toggle("hidden", !railRect);
      document.getElementById("row_rail_segments").classList.toggle("hidden", railRect);

      const rungRect = this.cfg.rung_profile === "RECTANGLE";
      document.getElementById("row_rung_depth").classList.toggle("hidden", !rungRect);
      document.getElementById("row_rung_segments").classList.toggle("hidden", rungRect);

      const autoFit = this.cfg.svg_scale_mode === "AUTO_FIT";
      document.getElementById("row_svg_fit_size").classList.toggle("hidden", !autoFit);
      document.getElementById("row_svg_scale").classList.toggle("hidden", autoFit);
    }

    async loadPreset(key) {
      if (key === "sample_svg") {
        try {
          const res = await fetch("/api/sample-svg");
          const data = await res.json();
          if (data.ok && data.svg) {
            this.applySvgText(data.svg, "sample_shapes");
            return;
          }
        } catch {
          // Fall back to floorplan preset if offline
        }
        this.applySvgText(PRESETS.floorplan, "floorplan");
        return;
      }
      if (key === "empty") {
        this.shapes = [];
        this.rawSvgText = null;
        this.sourceMode = "sketch";
        this.docName = "custom_ladders";
        this.refreshAll(true);
        return;
      }
      this.applySvgText(PRESETS[key] || PRESETS.floorplan, key);
    }

    async loadSvgFile(file) {
      const text = await file.text();
      const stem = file.name.replace(/\.svg$/i, "") || "uploaded";
      this.applySvgText(text, stem);
      if (document.getElementById("autoExportOnSvg").checked) {
        await this.exportFile("stl");
      }
    }

    applySvgText(svgText, name) {
      try {
        this.rawSvgText = svgText;
        this.sourceMode = "raw_svg";
        this.docName = name;
        this.shapes = parseSvgDocument(svgText, this.cfg);
        this.selectedShapeId = null;
        this.refreshAll(true);
        this._setStatus(`Loaded ${this.shapes.length} 2D shape(s) from ${name}.svg.`, "success");
      } catch (err) {
        this._setStatus(`SVG parse error: ${err.message}`, "error");
      }
    }

    addSketchShape(points, closed, label, kind) {
      this.sourceMode = "sketch";
      this.rawSvgText = null;
      const id = crypto.randomUUID ? crypto.randomUUID() : String(Math.random());
      this.shapes.push({ id, points, closed, label: `${label}_${this.shapes.length + 1}`, kind });
      this.selectedShapeId = id;
      this.refreshAll(false);
    }

    deleteShape(id) {
      this.sourceMode = "sketch";
      this.rawSvgText = null;
      this.shapes = this.shapes.filter((s) => s.id !== id);
      if (this.selectedShapeId === id) this.selectedShapeId = null;
      this.refreshAll(false);
    }

    selectShape(id) {
      this.selectedShapeId = id;
      this._renderShapeList();
      this.view2d.render();
    }

    hitTestShape(wx, wy, tol) {
      const p = [wx, wy, 0];
      for (let idx = this.shapes.length - 1; idx >= 0; idx--) {
        const s = this.shapes[idx];
        const n = s.points.length;
        const segs = s.closed ? n : n - 1;
        for (let i = 0; i < segs; i++) {
          const a = s.points[i];
          const b = s.points[(i + 1) % n];
          const ab = sub(b, a);
          const l2 = dot(ab, ab);
          const t = l2 > EPS ? Math.max(0, Math.min(1, dot(sub(p, a), ab) / l2)) : 0;
          const proj = lerp(a, b, t);
          if (dist(p, proj) <= tol) return s;
        }
      }
      return null;
    }

    _renderShapeList() {
      const list = document.getElementById("shapeList");
      document.getElementById("shapeCountBadge").textContent = String(this.shapes.length);
      list.innerHTML = "";
      for (const s of this.shapes) {
        const li = document.createElement("li");
        li.className = "shape-item" + (s.id === this.selectedShapeId ? " selected" : "");
        const meta = document.createElement("div");
        meta.className = "shape-meta";
        const badge = document.createElement("span");
        badge.className = "shape-badge";
        badge.textContent = s.closed ? "POLY" : "PATH";
        const name = document.createElement("span");
        name.className = "shape-name";
        name.textContent = s.label;
        meta.append(badge, name);

        const del = document.createElement("button");
        del.className = "shape-del";
        del.title = "Delete shape";
        del.textContent = "×";
        del.addEventListener("click", (e) => {
          e.stopPropagation();
          this.deleteShape(s.id);
        });

        li.addEventListener("click", () => this.selectShape(s.id));
        li.append(meta, del);
        list.appendChild(li);
      }
    }

    refreshAll(fitCamera) {
      this._renderShapeList();
      const preview = buildPreviewGeometry(this.shapes, this.cfg);
      this.lastPreview = preview;
      this.view3d.updateMesh(preview);
      if (fitCamera) {
        this.view2d.fitShapes(this.shapes);
        if (this.shapes.length) this.view3d.frameBounds(preview.bounds);
      } else {
        this.view2d.render();
      }

      const b = preview.bounds;
      const dx = Math.max(0, b.max[0] - b.min[0]).toFixed(2);
      const dy = Math.max(0, b.max[1] - b.min[1]).toFixed(2);
      const dz = Math.max(0, b.max[2] - b.min[2]).toFixed(2);
      document.getElementById("statShapes").textContent = String(this.shapes.length);
      document.getElementById("statRungs").textContent = String(preview.rungCount);
      document.getElementById("statTris").textContent = preview.triCount.toLocaleString();
      document.getElementById("statBounds").textContent = `${dx}×${dy}×${dz}`;
    }

    getActiveSvgPayload() {
      if (this.sourceMode === "raw_svg" && this.rawSvgText) {
        return {
          svg: this.rawSvgText,
          config: {
            ...this.cfg,
            separate_outputs: this.cfg.stl_export_mode === "PER_OBJECT" ? "PER_SHAPE" : "PER_OBJECT",
          },
        };
      }
      // Serialize sketch shapes in exact world meters (negating Y so Blender's SVG Y-flip yields identical coords)
      const elements = this.shapes
        .map((s) => {
          const ptsStr = s.points.map((p) => `${p[0].toFixed(5)},${(-p[1]).toFixed(5)}`).join(" ");
          const safeId = (s.label || "shape").replace(/[^A-Za-z0-9_-]/g, "_");
          return s.closed
            ? `  <polygon id="${safeId}" points="${ptsStr}" fill="none" stroke="#000" stroke-width="0.02"/>`
            : `  <polyline id="${safeId}" points="${ptsStr}" fill="none" stroke="#000" stroke-width="0.02"/>`;
        })
        .join("\n");
      const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="-10 -10 20 20">\n${elements}\n</svg>\n`;
      return {
        svg,
        config: {
          ...this.cfg,
          svg_scale_mode: "FIXED",
          svg_scale: 1.0,
          svg_center: false,
          separate_outputs: this.cfg.stl_export_mode === "PER_OBJECT" ? "PER_SHAPE" : "PER_OBJECT",
        },
      };
    }

    _triggerDownload(url, filename) {
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
    }

    async exportFile(format) {
      if (!this.shapes.length) {
        this._setStatus("Nothing to export — draw a 2D shape or upload an SVG first.", "error");
        return;
      }

      const stlBtn = document.getElementById("exportStlBtn");
      const blendBtn = document.getElementById("exportBlendBtn");
      stlBtn.disabled = true;
      blendBtn.disabled = true;
      this._setStatus(`Building ${format.toUpperCase()} in Blender...`);

      try {
        if (this.blenderOnline) {
          const payload = this.getActiveSvgPayload();
          const res = await fetch("/api/export", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ ...payload, format, name: this.docName }),
          });
          const data = await res.json();
          if (!res.ok || !data.ok) {
            throw new Error(data.error || "Blender export failed");
          }
          const dl = data.downloads[format] || data.downloads.stl || data.downloads.blend;
          if (dl) {
            this._triggerDownload(dl.url, dl.filename);
            const kb = (dl.bytes / 1024).toFixed(1);
            const tris = data.stats && data.stats.triangles ? data.stats.triangles.toLocaleString() : "?";
            const ms = data.stats && data.stats.duration_ms ? `${data.stats.duration_ms} ms` : "";
            this._setStatus(`Exported ${dl.filename} (${kb} KB · ${tris} tris · ${ms})`, "success");
          }
          return;
        }

        if (format === "blend") {
          throw new Error(".blend export requires server.py with Blender running.");
        }
        // Client-side binary STL fallback
        const preview = this.lastPreview || buildPreviewGeometry(this.shapes, this.cfg);
        const blob = buildClientStlBinary(preview.positions, preview.normals, this.cfg.stl_scale);
        const url = URL.createObjectURL(blob);
        this._triggerDownload(url, `${this.docName}.stl`);
        this._setStatus(`Exported ${this.docName}.stl via client fallback (${(blob.size / 1024).toFixed(1)} KB)`, "success");
      } catch (err) {
        this._setStatus(`Export failed: ${err.message}`, "error");
      } finally {
        stlBtn.disabled = false;
        blendBtn.disabled = false;
      }
    }
  }

  window.addEventListener("DOMContentLoaded", () => {
    window.__ladderForge = new LadderForgeApp();
  });
})();
