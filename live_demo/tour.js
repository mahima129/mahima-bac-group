/* Nonmodal, keyboard-accessible coachmarks. The highlighted UI stays interactive. */
(() => {
  'use strict';
  if (window.JointcastTour) return;
  let context, config, steps, flow, index = 0, active = false, previousFocus;
  let missingExplained = false, missingClicked = false;
  let panel, highlight, shades, shadeSVG, shadePath, title, body, source, progress, back, next;
  const $ = selector => document.querySelector(selector);

  function button(text, className, action) {
    const node = document.createElement('button');
    node.type = 'button'; node.textContent = text; node.className = className;
    node.addEventListener('click', action);
    return node;
  }

  function navigation() {
    const old = $('.topbar-inner .prototype-link');
    const trigger = button('Demo walkthrough', 'prototype-link walkthrough-trigger', () => open(0));
    trigger.id = 'walkthroughOpen'; trigger.setAttribute('aria-haspopup', 'dialog');
    if (old) old.replaceWith(trigger);
    else $('.topbar-inner').append(trigger);
    const entry = document.createElement('a');
    entry.className = 'page-link';
    entry.id = 'prototypeEntry';
    entry.href = context.page === 'prototype' ? '/' : '/prototype';
    entry.textContent = context.page === 'prototype' ? '← Main demo' : 'Sensor occlusion prototype →';
    $('.page-heading').append(entry);
  }

  function build() {
    const shade = document.createElement('div');
    shade.className = 'tour-shade'; shade.hidden = true;
    shade.setAttribute('aria-hidden', 'true');
    shadeSVG = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    shadePath = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    shadeSVG.append(shadePath); shade.append(shadeSVG);
    document.body.append(shade); shades = [shade];
    highlight = document.createElement('div');
    highlight.className = 'tour-highlight'; highlight.hidden = true;
    highlight.setAttribute('aria-hidden', 'true'); document.body.append(highlight);
    panel = document.createElement('section');
    panel.className = 'walkthrough'; panel.hidden = true;
    panel.setAttribute('role', 'dialog'); panel.setAttribute('aria-modal', 'false');
    panel.setAttribute('aria-labelledby', 'walkthroughTitle');
    panel.setAttribute('aria-describedby', 'walkthroughBody');
    const header = document.createElement('div'); header.className = 'walkthrough-header';
    progress = document.createElement('span'); progress.className = 'walkthrough-progress';
    const closeButton = button('×', 'walkthrough-close', close);
    closeButton.setAttribute('aria-label', 'Close walkthrough');
    header.append(progress, closeButton);
    title = document.createElement('h2'); title.id = 'walkthroughTitle';
    source = document.createElement('a'); source.className = 'walkthrough-source';
    source.target = '_blank'; source.rel = 'noopener noreferrer';
    const candidate = config.overview_url || config.slides_url || config.background_url || '/project-background';
    const url = new URL(candidate, window.location.origin);
    source.href = ['http:', 'https:'].includes(url.protocol) ? url.href : '/project-background';
    source.textContent = config.overview_url ? 'Project overview' : config.slides_url ? 'View the project slides ↗' : (config.background_label || 'Read the project background');
    body = document.createElement('p'); body.id = 'walkthroughBody';
    const footer = document.createElement('div'); footer.className = 'walkthrough-actions';
    back = button('Back', 'walkthrough-secondary', () => {
      if (steps[index].branch) awaitMissing();
      else if (flow === 'await-missing') setFlow('main', config.main.length - 1);
      else if (index === 0 || steps[index].finish) close();
      else show(index - 1);
    });
    next = button('Next', 'walkthrough-primary', () => {
      const step = steps[index];
      if (step.href) { close(); window.location.assign(step.href); }
      else if (index + 1 < steps.length) show(index + 1);
      else close();
    });
    footer.append(back, next);
    panel.append(header, title, source, body, footer);
    document.body.append(panel);
    window.addEventListener('resize', position);
    window.addEventListener('scroll', position, {passive: true});
    document.addEventListener('keydown', event => {
      if (!active) return;
      if (event.key === 'Escape') { event.preventDefault(); close(); }
      // Leave slider and select arrow keys alone outside the walkthrough panel.
      else if (panel.contains(document.activeElement) && event.key === 'ArrowRight') next.click();
      else if (panel.contains(document.activeElement) && event.key === 'ArrowLeft' && index > 0) back.click();
    });
  }

  function rectangle(node, left, top, width, height) {
    Object.assign(node.style, {left: `${left}px`, top: `${top}px`, width: `${Math.max(0, width)}px`, height: `${Math.max(0, height)}px`});
  }

  function position() {
    if (!active) return;
    const width = window.innerWidth, height = window.innerHeight, margin = 16, gap = 14;
    panel.style.maxHeight = `${height - margin * 2}px`;
    const target = steps[index].target && $(steps[index].target);
    const bounds = target && target.getBoundingClientRect();
    const visible = bounds && bounds.width > 0 && bounds.height > 0 && bounds.bottom > 0 && bounds.top < height && bounds.right > 0 && bounds.left < width;
    const card = panel.getBoundingClientRect();
    rectangle(shades[0], 0, 0, width, height);
    shadeSVG.setAttribute('viewBox', `0 0 ${width} ${height}`);
    const backdrop = `M0 0H${width}V${height}H0Z`;
    if (!visible) {
      highlight.hidden = true;
      shades[0].hidden = false;
      shadePath.setAttribute('d', backdrop);
      panel.style.left = `${Math.max(margin, (width - card.width) / 2)}px`;
      panel.style.top = `${Math.max(margin, (height - card.height) / 2)}px`;
      return;
    }
    const left = Math.max(4, bounds.left - 6), top = Math.max(4, bounds.top - 6);
    const right = Math.min(width - 4, bounds.right + 6), bottom = Math.min(height - 4, bounds.bottom + 6);
    shades[0].hidden = false;
    // The cutout and border share exactly the same bounds and corner radius.
    const r = Math.min(6, (right - left) / 2, (bottom - top) / 2);
    shadePath.setAttribute('d', `${backdrop} M${left + r} ${top}H${right - r}` +
      `A${r} ${r} 0 0 1 ${right} ${top + r}V${bottom - r}` +
      `A${r} ${r} 0 0 1 ${right - r} ${bottom}H${left + r}` +
      `A${r} ${r} 0 0 1 ${left} ${bottom - r}V${top + r}` +
      `A${r} ${r} 0 0 1 ${left + r} ${top}Z`);
    highlight.hidden = false; rectangle(highlight, left, top, right - left, bottom - top);
    highlight.style.borderRadius = `${r}px`;
    let x, y;
    if (width - right >= card.width + gap + margin) { x = right + gap; y = top; }
    else if (left >= card.width + gap + margin) { x = left - card.width - gap; y = top; }
    else if (height - bottom >= card.height + gap + margin) { x = left; y = bottom + gap; }
    else if (top >= card.height + gap + margin) { x = left; y = top - card.height - gap; }
    else { x = width - card.width - margin; y = height - card.height - margin; }
    panel.style.left = `${Math.max(margin, Math.min(x, width - card.width - margin))}px`;
    panel.style.top = `${Math.max(margin, Math.min(y, height - card.height - margin))}px`;
  }

  function show(nextIndex) {
    context.actions?.pause?.();
    index = nextIndex;
    const step = steps[index];
    progress.textContent = flow === 'await-missing' ? 'Choose an experiment'
      : flow === 'missing' ? `Missing joints · ${index + 1} of ${steps.length}`
      : index === 0 ? 'JOINTCAST · quick introduction' : `Step ${index} of ${steps.length - 1}`;
    title.textContent = step.title; body.textContent = step.body;
    source.hidden = index !== 0 || flow === 'await-missing';
    back.textContent = step.branch ? step.secondary || 'Missing joints'
      : flow === 'await-missing' ? 'Back' : index === 0 ? 'Explore on my own' : step.finish ? 'Keep exploring' : 'Back';
    next.textContent = step.next || 'Next';
    next.hidden = flow === 'await-missing';
    panel.hidden = false;
    const target = step.target && $(step.target);
    target?.scrollIntoView({behavior: 'instant', block: window.innerWidth <= 650 ? 'start' : 'center', inline: 'nearest'});
    if (target && window.innerWidth <= 650) window.scrollBy({top: -16, behavior: 'instant'});
    // Two layout frames allow the dynamically loaded theme to settle; no animation.
    requestAnimationFrame(() => {
      position();
      (next.hidden ? back : next).focus({preventScroll: true});
    });
  }

  function setFlow(name, start = 0) {
    flow = name; steps = config[name]; active = true; show(start);
  }

  function startMissing() {
    missingExplained = true;
    previousFocus = document.activeElement;
    setFlow('missing');
  }

  function awaitMissing() {
    if (missingClicked && $('#missingJoint')?.getAttribute('aria-pressed') === 'true') {
      startMissing(); return;
    }
    flow = 'await-missing';
    const alreadyOn = $('#missingJoint')?.getAttribute('aria-pressed') === 'true';
    steps = [{id: 'click-toggle', title: 'Your turn', target: '#missingJoint',
      body: alreadyOn ? 'Switch Missing joint off, then on, to start.' : 'Click the highlighted Missing joint toggle to begin.'}];
    show(0);
  }

  function open(start = 0) {
    if (!context) return;
    previousFocus = document.activeElement;
    setFlow(context.page === 'prototype' ? 'prototype' : 'main', start);
  }

  function close() {
    active = false; context.actions?.pause?.();
    panel.hidden = true; highlight.hidden = true;
    shades.forEach(node => { node.hidden = true; });
    if (previousFocus && document.contains(previousFocus)) previousFocus.focus({preventScroll: true});
  }

  function init(ready) {
    if (context || !ready?.presentation?.walkthrough) return;
    context = ready; config = ready.presentation.walkthrough;
    navigation(); build();
    if (ready.page === 'main') {
      $('#missingJoint')?.addEventListener('click', () => {
        if ($('#missingJoint').getAttribute('aria-pressed') !== 'true') return;
        missingClicked = true;
        if (flow === 'await-missing' || (active && steps[index].branch) || (!active && !missingExplained)) {
          startMissing();
        }
      });
    }
    requestAnimationFrame(() => open(0));
  }

  window.JointcastTour = {open, close};
  if (window.JointcastReady) init(window.JointcastReady);
  else document.addEventListener('jointcast:ready', event => init(event.detail), {once: true});
})();
