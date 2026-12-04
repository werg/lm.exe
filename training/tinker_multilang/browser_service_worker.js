// Installed in the live Chromium service worker realm by the recorder.
(() => {
  if (self.__takeWorkerEffects) return;
  const effects = self.__reactiveEffects = [], history = {};
  const url = raw => {
    const u = new URL(raw, self.location.href);
    return u.origin === self.location.origin ? u.pathname + u.search : u.href;
  };
  function emit(op, p, result=null) {
    effects.push({operation:op, arguments:[p], result});
    if (op.startsWith('sw.')) (history[op] ??= []).push(p);
  }
  const response=async res=>{
    if(!res)return null;
    const mime=(res.headers.get('content-type')||'').toLowerCase();
    if(/^(text\/|application\/(json|javascript|xml))/.test(mime))return {status:res.status,body:await res.clone().text()};
    const raw=await res.clone().arrayBuffer();
    const hash=await crypto.subtle.digest('SHA-256',raw);
    return {status:res.status,body:{mime,bytes:raw.byteLength,sha256:[...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('')}};
  };
  const originalRespond = FetchEvent.prototype.respondWith;
  FetchEvent.prototype.respondWith = function(value) {
    const event=this, req={url:url(event.request.url),method:event.request.method};
    effects.push({inbound:{kind:'sw_fetch',...req}});
    return originalRespond.call(event, Promise.resolve(value).then(async r=>{
      emit('sw.respondWith',{...req,response:{...await response(r),headers:Object.fromEntries([...r.headers].filter(([key])=>!['date','connection','server','content-length','last-modified'].includes(key)))}});
      return r;
    }));
  };
  for (const [object, name, op] of [[self,'skipWaiting','sw.skipWaiting'],[self.clients,'claim','sw.clientsClaim']]) {
    const original=object[name];
    object[name]=function(...args) {
      return original.apply(this,args).then(ret=>{emit(op,{});return ret;});
    };
  }
  const nativeOpen=caches.open.bind(caches), names=new WeakMap(), nativeMatch=Cache.prototype.match;
  caches.open=async name=>{const cache=await nativeOpen(name);names.set(cache,name);return cache;};
  for (const method of ['put','match','delete','add','addAll']) {
    const original=Cache.prototype[method];
    Cache.prototype[method]=function(...args) {
      const cache=this, keys=method==='addAll'?args[0]:[args[0]];
      const saved=method==='put'?args[1].clone():null;
      return original.apply(this,args).then(async result=>{
        for(const key of keys){
          const p={cache:names.get(cache),url:url(key.url||key)};
          if(method==='delete')emit('storage.cacheDelete',p,result);
          else if(method==='match')emit('storage.cacheMatch',p,await response(result));
          else {p.response=await response(saved||await nativeMatch.call(cache,key));emit('storage.cachePut',p);}
        }
        return result;
      });
    };
  }
  const allMatch=caches.match.bind(caches);
  caches.match=async (req,options)=>{
    const ret=await allMatch(req,options);
    const p={url:url(req.url||req)};
    if(options?.cacheName)p.cache=options.cacheName;
    emit('storage.cacheMatch',p,await response(ret));
    return ret;
  };
  self.__takeWorkerEffects=()=>effects.splice(0);
  self.__swHistory=()=>structuredClone(history);
})();
