// Two stacked videos: the next clip loads in the hidden one and is swapped in, with its sound, at the moment the server chose.
export function startPlayer(box, onState) {
  const [a, b] = [0, 1].map(() => Object.assign(document.createElement('video'), { muted: true, playsInline: true, preload: 'auto' }));
  box.append(a, b);
  let front = a, back = b, timer, sound = false;
  const stats = window.feedStats = { clips: 0, late: 0, worstLateMs: 0, errors: 0 };
  const events = new EventSource('/events');
  events.addEventListener('clip', e => {
    const c = JSON.parse(e.data), startAt = c.startAt + Date.now() - c.now, video = back;
    clearTimeout(timer);
    video.src = '/clips/' + c.file;
    const ready = new Promise(r => { video.oncanplay = r; video.onerror = () => { stats.errors++; r(); }; });
    timer = setTimeout(async () => {
      await ready;
      const behind = Date.now() - startAt;
      if (behind > 250) video.currentTime = Math.min(behind / 1000, c.seconds - 0.1);
      video.muted = !sound;
      try { await video.play(); } catch { video.muted = true; try { await video.play(); } catch { return; } }
      // Swap only once the new video has a picture on screen, so there is never a blank frame. A covered window
      // draws no pictures, so swap after a moment anyway. Each clip swaps once, and never onto itself.
      let done = false;
      const show = () => {
        if (done || video === front) return;
        done = true;
        video.style.zIndex = 2; front.style.zIndex = 1; front.muted = true; video.muted = !sound;
        [front, back] = [video, front];
        stats.clips++;
        if (stats.clips > 1) { if (behind > 100) stats.late++; stats.worstLateMs = Math.max(stats.worstLateMs, Math.round(behind)); }
      };
      video.requestVideoFrameCallback?.(show);
      setTimeout(show, video.requestVideoFrameCallback ? 300 : 0);
    }, Math.max(0, startAt - Date.now()));
  });
  if (onState) events.addEventListener('state', e => onState(JSON.parse(e.data)));
  return { setSound(on) { sound = on; front.muted = !on; } };
}
