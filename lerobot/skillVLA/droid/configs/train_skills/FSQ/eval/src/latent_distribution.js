// The actual bounded FSQ coordinates, before rounding. No subsampling or PCA.
class FSQDistributionViewer {
  constructor(root, onSelect) {
    this.root = root;
    this.onSelect = onSelect;
    this.axes = [0, 1, 2];
    this.camera = {yaw: -.65, pitch: .5, zoom: 1};
    this.points = [];
    this.projected = [];
    this.root.innerHTML = `
      <div class="cube-layout"><div>
        <canvas class="fsq-cube" tabindex="0" role="img" aria-label="전체 FSQ 연속값의 3차원 분포"></canvas>
        <div class="plot-tools cube-tools">
          <button type="button" data-cube-view="reset">3D 초기화</button>
          <button type="button" data-cube-view="xy">정면 XY</button>
          <button type="button" data-cube-view="xz">정면 XZ</button>
          <button type="button" data-cube-view="yz">정면 YZ</button>
          <button type="button" data-cube-zoom="out" aria-label="전체 FSQ 분포 축소">−</button>
          <button type="button" data-cube-zoom="in" aria-label="전체 FSQ 분포 확대">+</button>
          <span class="caption">드래그·방향키 회전 / 휠 확대</span>
        </div>
        <p class="caption cube-hover" aria-live="polite">점에 마우스를 올리면 좌표와 코드가 표시됩니다.</p>
      </div><aside>
        <h3 data-cube-name></h3><p class="caption" data-cube-count></p>
        <div class="cube-axis-selectors" data-cube-axes></div>
        <div class="cube-options">
          <label><input type="checkbox" data-cube-planes checked> 반올림 경계면 표시</label>
          <label><input type="checkbox" data-cube-centers checked> 코드 격자 중심 표시</label>
          <label><input type="checkbox" data-cube-highlight> 선택한 코드 강조 · 나머지는 회색</label>
        </div>
        <div class="cube-statistics" data-cube-statistics></div>
        <p class="caption" data-cube-range></p>
        <p class="caption">색 점 = 스킬 1개 · 색 = 배정된 코드<br>검은 빈 원 = 양자화 격자 중심<br>주황 점선 = 반올림 경계면</p>
      </aside></div>
      <div class="cube-legend" aria-label="전체 분포의 코드별 색과 개수"></div>`;
    this.canvas = root.querySelector('canvas');
    this.ctx = this.canvas.getContext('2d');
    if (!this.ctx) throw new Error('FSQ 3D 분포를 위한 Canvas를 사용할 수 없습니다.');
    this.planes = root.querySelector('[data-cube-planes]');
    this.centers = root.querySelector('[data-cube-centers]');
    this.highlight = root.querySelector('[data-cube-highlight]');
    for (const control of [this.planes, this.centers, this.highlight]) control.onchange = () => this.schedule();
    root.querySelectorAll('[data-cube-view]').forEach(button => button.onclick = () => {
      const view = button.dataset.cubeView;
      Object.assign(this.camera, view === 'reset' ? {yaw: -.65, pitch: .5, zoom: 1}
        : view === 'xy' ? {yaw: 0, pitch: -Math.PI / 2}
        : view === 'xz' ? {yaw: 0, pitch: 0} : {yaw: -Math.PI / 2, pitch: 0});
      this.schedule();
    });
    root.querySelectorAll('[data-cube-zoom]').forEach(button => button.onclick = () =>
      this.zoom(button.dataset.cubeZoom === 'in' ? 1.2 : 1 / 1.2));
    let drag = null;
    this.canvas.onpointerdown = e => {
      if (e.button !== 0) return;
      drag = {x: e.clientX, y: e.clientY};
      this.canvas.setPointerCapture(e.pointerId);
    };
    this.canvas.onpointermove = e => {
      if (drag) {
        this.camera.yaw += (e.clientX - drag.x) * .01;
        this.camera.pitch = Math.max(-Math.PI / 2, Math.min(Math.PI / 2,
          this.camera.pitch + (e.clientY - drag.y) * .01));
        drag = {x: e.clientX, y: e.clientY};
        this.schedule();
      } else {
        const box = this.canvas.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
        let nearest = null, distance = 64;
        for (const point of this.projected) {
          const d = (x - point.x) ** 2 + (y - point.y) ** 2;
          if (d < distance) { distance = d; nearest = point; }
        }
        this.root.querySelector('.cube-hover').textContent = nearest
          ? `Code #${nearest.sample.token} · ${this.axes.map(a => `축 ${a + 1}: ${nearest.sample.v[a].toFixed(4)}`).join(' / ')}`
          : '점에 마우스를 올리면 좌표와 코드가 표시됩니다.';
      }
    };
    this.canvas.onpointerup = this.canvas.onpointercancel = () => { drag = null; };
    this.canvas.addEventListener('wheel', e => {
      e.preventDefault(); this.zoom(Math.exp(-e.deltaY * .0015));
    }, {passive: false});
    this.canvas.onkeydown = e => {
      if (e.key === 'ArrowLeft') this.camera.yaw -= .1;
      else if (e.key === 'ArrowRight') this.camera.yaw += .1;
      else if (e.key === 'ArrowUp') this.camera.pitch = Math.max(-Math.PI / 2, this.camera.pitch - .1);
      else if (e.key === 'ArrowDown') this.camera.pitch = Math.min(Math.PI / 2, this.camera.pitch + .1);
      else if (e.key === '+' || e.key === '=') this.zoom(1.2);
      else if (e.key === '-') this.zoom(1 / 1.2);
      else return;
      e.preventDefault(); this.schedule();
    };
    this.observer = new ResizeObserver(() => this.schedule());
    this.observer.observe(this.canvas);
  }

  color(token) { return `hsl(${(token * 137.508) % 360},58%,43%)`; }
  zoom(factor) {
    this.camera.zoom = Math.max(.65, Math.min(2.5, this.camera.zoom * factor));
    this.schedule();
  }
  schedule() {
    if (this.frame) return;
    this.frame = requestAnimationFrame(() => { this.frame = 0; this.draw(); });
  }

  setModel(model, selected, title) {
    if (this.model !== model) {
      this.model = model;
      this.levels = model.usage.axes.map(a => a.counts.length);
      this.points = model.codes.flatMap(c => (c.continuous_selection?.coordinates || []).map(v => ({v, token: c.token})));
      if (this.levels.length < 3 || this.points.length !== model.skills || this.points.some(p =>
        p.v.length !== this.levels.length || p.v.some(v => !Number.isFinite(v)))) {
        throw new Error('전체 분포의 연속값 수 또는 차원이 FSQ 원본과 일치하지 않습니다.');
      }
      this.bounds = this.levels.map(n => {
        const minimum = -Math.floor(n / 2);
        return {min: minimum, max: minimum + n - 1,
          centers: Array.from({length: n}, (_, i) => minimum + i),
          cuts: Array.from({length: n - 1}, (_, i) => minimum + i + .5)};
      });
      if (this.axes.some(a => a >= this.levels.length)) this.axes = [0, 1, 2];
      this.root.querySelector('[data-cube-name]').textContent = title;
      this.root.querySelector('[data-cube-count]').textContent =
        `${model.skills.toLocaleString()}개 스킬 전부 표시 · 표본 추출 없음 · epoch ${model.checkpoint}`;
      const selectors = this.root.querySelector('[data-cube-axes]');
      selectors.hidden = this.levels.length === 3;
      selectors.innerHTML = this.axes.map((axis, i) => `<label>화면 ${'XYZ'[i]} <select data-cube-axis="${i}">${this.levels.map((n, a) =>
        `<option value="${a}" ${axis === a ? 'selected' : ''}>FSQ 축 ${a + 1} (${n}단계)</option>`).join('')}</select></label>`).join('');
      selectors.querySelectorAll('select').forEach(select => select.onchange = () => {
        const i = Number(select.dataset.cubeAxis), next = Number(select.value), previous = this.axes[i], other = this.axes.indexOf(next);
        if (other >= 0) this.axes[other] = previous;
        this.axes[i] = next;
        selectors.querySelectorAll('select').forEach(s => { s.value = String(this.axes[Number(s.dataset.cubeAxis)]); });
        this.updateFacts(); this.schedule();
      });
      const legend = this.root.querySelector('.cube-legend');
      legend.innerHTML = model.codes.map(c => `<button type="button" data-cube-code="${c.token}" ${!c.count ? 'disabled' : ''}
        style="--code-color:${this.color(c.token)}"><i></i>#${c.token} <span>${c.count.toLocaleString()}</span></button>`).join('');
      legend.querySelectorAll('button').forEach(button => button.onclick = () => {
        this.highlight.checked = true;
        this.onSelect(Number(button.dataset.cubeCode));
      });
      this.updateFacts();
    }
    this.selected = selected;
    this.root.querySelectorAll('[data-cube-code]').forEach(button => {
      button.setAttribute('aria-pressed', String(Number(button.dataset.cubeCode) === selected));
    });
    this.schedule();
  }

  updateFacts() {
    const n = this.points.length;
    let center = 0, boundary = 0, saturation = 0;
    for (const {v} of this.points) {
      if (this.axes.every(a => Math.abs(v[a] - Math.round(v[a])) <= .1)) center++;
      if (this.axes.some(a => this.bounds[a].cuts.some(cut => Math.abs(v[a] - cut) <= .05))) boundary++;
      if (this.axes.some(a => Math.min(v[a] - this.bounds[a].min, this.bounds[a].max - v[a]) <= .05)) saturation++;
    }
    const facts = [['격자 중심 가까이', center, '표시된 모든 축에서 가장 가까운 정수 격자까지 거리 ≤ 0.10'],
      ['반올림 경계 가까이', boundary, '표시된 한 축이라도 반올림 경계면까지 거리 ≤ 0.05'],
      ['연속값 범위 끝 가까이', saturation, '표시된 한 축이라도 bounded 범위 끝까지 거리 ≤ 0.05']];
    this.root.querySelector('[data-cube-statistics]').innerHTML = facts.map(([label, value, detail]) =>
      `<div title="${detail}"><div class="metric-pair"><span>${label}</span><strong>${(100 * value / n).toFixed(1)}%</strong></div><p class="caption">${detail}</p></div>`).join('') +
      '<p class="caption">각 비율은 중복될 수 있습니다. 분포를 읽기 위한 거리 기준이며 학습 loss 기준은 아닙니다.</p>';
    this.root.querySelector('[data-cube-range]').textContent = this.axes.map(a =>
      `축 ${a + 1}: [${this.bounds[a].min}, ${this.bounds[a].max}] / 경계 ${this.bounds[a].cuts.join(', ')}`).join(' · ') +
      (this.levels.length > 3 ? ' · 고차원 값은 선택한 3축으로 투영하며 모든 스킬을 표시합니다.' : ' · 자동 축척 조절 없음.');
    this.canvas.dataset.pointCount = String(n);
    this.canvas.dataset.projectionAxes = JSON.stringify(this.axes);
    this.canvas.dataset.fixedBounds = JSON.stringify(this.axes.map(a => [this.bounds[a].min, this.bounds[a].max]));
    this.canvas.dataset.statistics = JSON.stringify({center, boundary, saturation, total: n});
    this.canvas.setAttribute('aria-label', `${n}개 스킬 전체의 반올림 직전 FSQ 분포. 방향키로 회전합니다.`);
  }

  draw() {
    if (!this.model) return;
    const box = this.canvas.getBoundingClientRect(), width = box.width, height = box.height;
    if (!width || !height) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    this.canvas.width = Math.round(width * ratio); this.canvas.height = Math.round(height * ratio);
    const ctx = this.ctx; ctx.setTransform(ratio, 0, 0, ratio, 0, 0); ctx.clearRect(0, 0, width, height);
    const {yaw, pitch, zoom} = this.camera, cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(width * .205, height * .235) * zoom;
    const project = p => ({x: width / 2 + scale * (cy * p[0] - sy * p[1]),
      y: height / 2 + scale * (sp * (sy * p[0] + cy * p[1]) - cp * p[2]),
      depth: cp * (sy * p[0] + cy * p[1]) + sp * p[2]});
    const normalized = values => this.axes.map(a => 2 * (values[a] - this.bounds[a].min) /
      (this.bounds[a].max - this.bounds[a].min) - 1);
    const line = (a, b, stroke, dashed = false) => {
      const u = project(a), v = project(b); ctx.beginPath(); ctx.moveTo(u.x, u.y); ctx.lineTo(v.x, v.y);
      ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.setLineDash(dashed ? [4, 4] : []); ctx.stroke(); ctx.setLineDash([]);
    };
    for (let axis = 0; axis < 3; axis++) {
      const other = [0, 1, 2].filter(a => a !== axis);
      for (const u of [-1, 1]) for (const v of [-1, 1]) {
        const a = [-1, -1, -1], b = [1, 1, 1];
        a[other[0]] = b[other[0]] = u; a[other[1]] = b[other[1]] = v;
        line(a, b, '#aebdb3');
      }
      if (this.planes.checked) for (const cut of this.bounds[this.axes[axis]].cuts) {
        const bound = this.bounds[this.axes[axis]], value = 2 * (cut - bound.min) / (bound.max - bound.min) - 1;
        for (const side of [-1, 1]) for (let k = 0; k < 2; k++) {
          const a = [-1, -1, -1], b = [1, 1, 1];
          a[axis] = b[axis] = value; a[other[k]] = b[other[k]] = side;
          line(a, b, 'rgba(199,125,54,.48)', true);
        }
      }
    }
    this.projected = this.points.map(sample => ({...project(normalized(sample.v)), sample})).sort((a, b) => b.depth - a.depth);
    const foreground = [];
    for (const point of this.projected) {
      if (this.highlight.checked && point.sample.token === this.selected) { foreground.push(point); continue; }
      ctx.fillStyle = this.highlight.checked ? '#aab7ae' : this.color(point.sample.token);
      ctx.globalAlpha = this.highlight.checked ? .16 : .52;
      ctx.beginPath(); ctx.arc(point.x, point.y, 1.65, 0, 2 * Math.PI); ctx.fill();
    }
    for (const point of foreground) {
      ctx.fillStyle = this.color(point.sample.token); ctx.globalAlpha = .78;
      ctx.beginPath(); ctx.arc(point.x, point.y, 2.1, 0, 2 * Math.PI); ctx.fill();
    }
    ctx.globalAlpha = 1;
    let centerCount = 0;
    if (this.centers.checked) {
      for (const x of this.bounds[this.axes[0]].centers) for (const y of this.bounds[this.axes[1]].centers)
        for (const z of this.bounds[this.axes[2]].centers) {
          const value = this.levels.map(() => 0); [x, y, z].forEach((v, i) => { value[this.axes[i]] = v; });
          const p = project(normalized(value)); ctx.beginPath(); ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
          ctx.strokeStyle = '#213b30'; ctx.lineWidth = 1.4; ctx.stroke(); centerCount++;
        }
    }
    ctx.font = '12px system-ui';
    for (let axis = 0; axis < 3; axis++) {
      const values = [-1, -1, -1]; values[axis] = 1.24; const p = project(values), a = this.axes[axis];
      ctx.fillStyle = '#344f41'; ctx.fillText(`FSQ 축 ${a + 1}`, p.x - 20, p.y);
      for (const t of [-1, 0, 1]) {
        const q = [-1.08, -1.08, -1.08]; q[axis] = t; const tick = project(q), bound = this.bounds[a];
        ctx.fillStyle = '#6b7e73'; ctx.fillText(String(bound.min + (t + 1) / 2 * (bound.max - bound.min)), tick.x - 7, tick.y + 14);
      }
    }
    this.canvas.dataset.drawnPoints = String(this.projected.length);
    this.canvas.dataset.gridCenters = String(centerCount);
    this.canvas.dataset.camera = JSON.stringify(this.camera);
    this.canvas.dataset.selected = String(this.selected);
  }
}
