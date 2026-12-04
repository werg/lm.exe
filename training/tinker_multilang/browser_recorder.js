// Installed before any application code. Keep the queue outside page storage.
(() => {
  const effects = [];
  window.__reactiveEffects = effects;
  window.__settleFrame = window.requestAnimationFrame.bind(window);
  function record(operation, args) {
    effects.push({operation, arguments: [structuredClone(args)], result: null});
  }
  window.__takeReactiveEffects = () => effects.splice(0);
  let seed = 811;
  Math.random = () => (seed = Math.imul(1664525, seed) + 1013904223 >>> 0) / 4294967296;
  crypto.randomUUID = () => '00000000-0000-4000-8000-' + Math.floor(Math.random() * 2**32).toString(16).padStart(12, '0');
  function after(proto, method, emit) {
    const original = proto[method];
    proto[method] = function(...args) {
      const result = original.apply(this, args);
      emit.call(this, ...args);
      return result;
    };
  }
  for (const [method, suffix] of Object.entries({setItem:'Set',removeItem:'Remove',clear:'Clear'})) {
    after(Storage.prototype, method, function(key, value) {
      const area = this === localStorage ? 'local' : 'session';
      const args = {};
      if (suffix !== 'Clear') args.key = String(key);
      if (suffix === 'Set') args.value = String(value);
      record('storage.' + area + suffix, args);
    });
  }
  const historyStates = new Map();
  for (const name of ['pushState','replaceState']) {
    after(History.prototype, name, (state, title) => {
      const current={state:history.state,title,url:location.pathname+location.search+location.hash};
      historyStates.set(navigation.currentEntry.key, structuredClone(current));
      record('nav.'+name,current);
    });
  }
  window.__recordedHistory = () => {
    const entries=navigation.entries().filter(entry=>historyStates.has(entry.key));
    if(!entries.length)return {};
    return {history:entries.map(e=>historyStates.get(e.key)),
      historyIndex:entries.findIndex(e=>e.key===navigation.currentEntry.key)};
  };
  window.__semanticDocument = () => {
    function visit(node) {
      if (node.nodeType === Node.TEXT_NODE) return node.textContent;
      if (!(node instanceof Element) || ['SCRIPT','STYLE','LINK','META'].includes(node.tagName)) return null;
      const item = {tag: node.localName};
      if (['pre','pre-wrap','pre-line','break-spaces'].includes(getComputedStyle(node).whiteSpace)) item.preserveWhitespace = true;
      if (node.attributes.length) item.attrs = Object.fromEntries([...node.attributes].map(a => [a.name, a.value]));
      if (['INPUT','TEXTAREA','SELECT'].includes(node.tagName)) item.value = node.value;
      if (['checkbox','radio'].includes(node.type)) item.checked = node.checked;
      if (node === document.activeElement) {
        item.focused = true;
        if (typeof node.selectionStart==='number') item.selection=[node.selectionStart,node.selectionEnd,node.selectionDirection];
      }
      if (node.tagName==='SELECT') item.selected=Array.from(node.selectedOptions,o=>o.value);
      if (node.tagName==='DIALOG') item.open=node.open;
      if (getComputedStyle(node).visibility==='hidden'||getComputedStyle(node).display==='none') item.visible=false;
      if (node.shadowRoot) item.shadow = Array.from(node.shadowRoot.childNodes, visit).filter(Boolean);
      const children = Array.from(node.childNodes, visit).filter(c => typeof c === 'string' ? c.trim() : c);
      if (children.length) item.children = children;
      return item;
    }
    return {title:document.title,url:location.pathname+location.search+location.hash,
      viewport:{width:innerWidth,height:innerHeight},body:visit(document.body)};
  };
})();
