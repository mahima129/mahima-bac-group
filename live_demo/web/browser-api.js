(() => {
  const worker = new Worker('/assets/inference-worker.js', {type: 'module'});
  const pending = new Map(); let serial = 0, failure;
  worker.onmessage = ({data}) => {
    const request = pending.get(data.id); if (!request) return;
    pending.delete(data.id); clearTimeout(request.timer);
    data.error ? request.reject(Error(data.error)) : request.resolve(data.result);
  };
  worker.onerror = event => {
    failure = Error(event.message || 'Browser inference could not start. Try a current browser.');
    for (const request of pending.values()) { clearTimeout(request.timer); request.reject(failure); }
    pending.clear();
  };
  window.JointcastAPI = path => new Promise((resolve, reject) => {
    if (failure) { reject(failure); return; }
    const id = ++serial;
    const timer = setTimeout(() => { pending.delete(id); reject(Error('Browser inference timed out. Try again or choose a shorter clip.')); }, 120000);
    pending.set(id, {resolve, reject, timer}); worker.postMessage({id, path});
  });
})();
