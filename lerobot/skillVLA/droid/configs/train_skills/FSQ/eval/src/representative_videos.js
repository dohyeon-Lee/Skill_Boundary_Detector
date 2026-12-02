// One click controls the representative set. Each clip keeps its own interval.
// Warm metadata/first frames only when this section approaches the viewport.
class RepresentativeVideos {
  constructor(root, representatives, status) {
    this.root = root;
    this.representatives = representatives;
    this.status = status;
    this.players = [];
    this.playing = false;
    this.pendingStart = false;
    this.loaded = false;
    this.disposed = false;
    this.frame = 0;
    root.querySelectorAll('[data-clip]').forEach(button => {
      button.onclick = () => this.toggle();
    });
    if (representatives.length && typeof IntersectionObserver !== 'undefined') {
      this.observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
          this.observer.disconnect();
          if (!this.disposed) this.warm();
        }
      }, {rootMargin: '240px'});
      this.observer.observe(root);
    }
    this.updateUi();
  }

  warm() {
    if (this.loaded || this.disposed) return;
    this.loaded = true;
    this.representatives.forEach((sample, index) => {
      const holder = this.root.querySelector(`[data-holder="${index}"]`);
      const border = holder.firstElementChild?.style.borderTop;
      const video = document.createElement('video');
      video.controls = true;
      video.muted = true;
      video.playsInline = true;
      video.preload = 'metadata';
      const frame = document.createElement('div');
      frame.className = 'representative-frame';
      if (border) frame.style.borderTop = border;
      const overlay = document.createElement('button');
      overlay.type = 'button';
      overlay.className = 'representative-toggle';
      overlay.onclick = () => this.toggle();
      frame.append(video, overlay);
      holder.replaceChildren(frame);
      const [start, end] = sample.href.split('#t=')[1].split(',').map(Number);
      const player = {video, frame, overlay, start, end, metadata: false,
        ready: false, failed: false, looping: false};
      this.players.push(player);
      video.addEventListener('loadedmetadata', () => {
        if (this.disposed) return;
        player.metadata = true;
        if (Number.isFinite(video.duration)) player.end = Math.min(player.end, video.duration);
        if (!(player.end > player.start)) return this.fail(player);
        video.currentTime = player.start;
        this.ready(player);
      });
      for (const event of ['loadeddata', 'canplay']) {
        video.addEventListener(event, () => this.ready(player));
      }
      video.addEventListener('seeked', () => {
        if (this.disposed) return;
        const wasLooping = player.looping;
        player.looping = false;
        this.ready(player);
        if (wasLooping && this.playing) this.play(player);
      });
      video.addEventListener('timeupdate', () => this.loop(player));
      video.addEventListener('ended', () => this.loop(player));
      // Native play/pause controls also operate on the complete set.
      video.addEventListener('play', () => {
        if (!this.disposed && !this.playing) this.playAll();
      });
      video.addEventListener('pause', () => {
        if (!this.disposed && this.playing && !video.ended && !player.looping) this.pauseAll();
      });
      video.addEventListener('error', () => this.fail(player));
      // No media fragment: seek to the clip after metadata, then loop ourselves.
      // The range-capable server fetches just the MP4 bytes needed for this seek.
      video.src = sample.href.split('#')[0];
      video.load();
    });
    this.updateUi();
  }

  ready(player) {
    if (this.disposed || player.failed) return;
    if (player.metadata && !player.video.seeking && player.video.readyState >= 2) player.ready = true;
    this.updateUi();
    this.startWhenReady();
  }

  fail(player) {
    if (this.disposed) return;
    player.failed = true;
    this.updateUi();
    this.startWhenReady();
  }

  play(player) {
    if (this.disposed || !this.playing || !player.ready || player.failed) return;
    const result = player.video.play();
    result?.catch(error => {
      if (!this.disposed && this.playing && error.name !== 'AbortError') {
        this.pauseAll();
        this.status.textContent = '재생을 시작하지 못했어요. 어느 영상이든 다시 눌러 주세요.';
      }
    });
  }

  startWhenReady() {
    if (this.disposed || !this.playing || !this.pendingStart ||
        this.players.length !== this.representatives.length) return;
    const usable = this.players.filter(player => !player.failed);
    if (!usable.length) { this.pauseAll(); return; }
    if (!usable.every(player => player.ready)) return;
    this.pendingStart = false;
    usable.forEach(player => this.play(player));
    this.tick();
    this.updateUi();
  }

  loop(player) {
    if (this.disposed || !this.playing || !player.ready || player.failed || player.looping) return;
    if (player.video.ended || player.video.currentTime >= player.end - .02 ||
        player.video.currentTime < player.start - .03) {
      player.looping = true;
      player.video.currentTime = player.start;
    }
  }

  tick() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    if (this.disposed || !this.playing) return;
    this.players.forEach(player => this.loop(player));
    this.frame = requestAnimationFrame(() => this.tick());
  }

  playAll() {
    if (this.disposed || !this.representatives.length) return;
    this.playing = true;
    this.pendingStart = true;
    this.warm();
    this.startWhenReady();
    this.updateUi();
  }

  pauseAll() {
    this.playing = false;
    this.pendingStart = false;
    cancelAnimationFrame(this.frame);
    this.frame = 0;
    this.players.forEach(player => player.video.pause());
    this.updateUi();
  }

  toggle() { if (this.playing) this.pauseAll(); else this.playAll(); }

  updateUi() {
    if (this.disposed) return;
    const total = this.representatives.length, ready = this.players.filter(p => p.ready).length;
    const failed = this.players.filter(p => p.failed).length;
    this.players.forEach(player => {
      player.frame.dataset.playing = String(this.playing && !this.pendingStart);
      player.frame.dataset.ready = String(player.ready);
      player.overlay.textContent = player.failed ? '영상 오류' :
        (!player.ready ? '준비 중…' : (this.playing ? 'Ⅱ' : '▶'));
      player.overlay.setAttribute('aria-label', this.playing ? '대표 영상 모두 일시정지' : '대표 영상 모두 재생');
    });
    if (!total) { this.status.textContent = ''; return; }
    const error = failed ? ` · ${failed}개 영상 오류` : '';
    this.status.textContent = this.pendingStart ? `함께 재생할 영상을 준비 중 (${ready}/${total})${error}` :
      this.playing ? `대표 영상 ${total - failed}개 함께 재생 중 · 각 스킬 구간 반복${error}` :
      (ready + failed === total ? `준비 완료 · 어느 영상이든 누르면 함께 재생${error}` :
        (this.loaded ? `영상을 미리 준비 중 (${ready}/${total})${error}` : '어느 영상이든 누르면 함께 재생'));
  }

  dispose() {
    this.disposed = true;
    this.observer?.disconnect();
    this.pauseAll();
    this.players.forEach(player => {
      player.video.removeAttribute('src');
      player.video.load();
    });
  }
}
