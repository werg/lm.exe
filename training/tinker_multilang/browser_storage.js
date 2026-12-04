(() => {
  const effects = globalThis.__reactiveEffects;
  let inspecting = false;
  const emit = (operation,args,result=null,status="fulfilled") => {
    if (!inspecting) effects.push({operation,arguments:[args],result,status});
  };
  const idbOpen = indexedDB.open.bind(indexedDB);
  const transaction = IDBDatabase.prototype.transaction;
  const cursor = IDBObjectStore.prototype.openCursor;
  function schema(store) {
    return {keyPath:store.keyPath,autoIncrement:store.autoIncrement,indexes:Array.from(store.indexNames,name=>{
      const idx=store.index(name);
      return {name,keyPath:idx.keyPath,unique:idx.unique,multiEntry:idx.multiEntry};
    })};
  }
  function schemas(db,tx) {
    const result={};
    for (const name of db.objectStoreNames) result[name]=schema(tx.objectStore(name));
    return result;
  }
  indexedDB.open=function(...args) {
    const req=idbOpen(...args);
    req.addEventListener('upgradeneeded',()=>{
      const tx=req.transaction, db=req.result;
      tx.addEventListener('complete',()=>{
        const names=Array.from(db.objectStoreNames);
        const structure=names.length?schemas(db,transaction.call(db,names,'readonly')):{};
        emit('storage.idbUpgrade',{db:db.name,version:db.version,schema:structure},{version:db.version});
      });
    });
    req.addEventListener('success',()=>{
      emit('storage.idbOpen',{db:req.result.name,version:req.result.version},{version:req.result.version});
    });
    return req;
  };
  const deleteDatabase = indexedDB.deleteDatabase.bind(indexedDB);
  indexedDB.deleteDatabase=function(name) {
    const req=deleteDatabase(name);
    req.addEventListener('success',()=>emit('storage.idbDelete',{db:String(name)}));
    return req;
  };
  const byTx=new WeakMap();
  IDBDatabase.prototype.transaction=function(...args) {
    const tx=transaction.apply(this,args);
    if(inspecting)return tx;
    const desc={db:this.name,stores:Array.from(tx.objectStoreNames),mode:tx.mode,operations:[]};
    const results=[];
    byTx.set(tx,{desc,results});
    tx.addEventListener('complete',()=>emit('storage.idbTx',desc,{results}));
    tx.addEventListener('abort',()=>{desc.abort=true;emit('storage.idbTx',desc,{code:tx.error?.name||'AbortError'},'rejected');});
    return tx;
  };
  for (const method of ['put','add','get','clear','delete']) {
    const original=IDBObjectStore.prototype[method];
    IDBObjectStore.prototype[method]=function(...args) {
      const req=original.apply(this,args), rec=byTx.get(this.transaction);
      if(!rec)return req;
      const op={store:this.name,op:method};
      if(method==='put'||method==='add') {
        op.value=structuredClone(args[0]);
        op.key=args[1] ?? (this.keyPath && args[0][this.keyPath]) ?? null;
        req.addEventListener('success',()=>{op.key=req.result;});
      } else if (method!=='clear') op.key=args[0];
      if(method==='get')req.addEventListener('success',()=>rec.results.push(req.result ?? null));
      rec.desc.operations.push(op);
      return req;
    };
  }
  for (const [proto,method] of [[IDBObjectStore.prototype,'openCursor'],[IDBIndex.prototype,'openCursor'],
      [IDBIndex.prototype,'get'],[IDBIndex.prototype,'getKey'],[IDBIndex.prototype,'count']]) {
    const original=proto[method];
    proto[method]=function(...args) {
      const req=original.apply(this,args),store=this.objectStore||this,rec=byTx.get(store.transaction);
      if(!rec)return req;
      const op={store:store.name,op:method==='openCursor'?'cursor':method};
      if(this.objectStore)op.index=this.name;
      if(args[0] instanceof IDBKeyRange) {
        const r=args[0];
        op.range={lower:r.lower,upper:r.upper,lowerOpen:r.lowerOpen,upperOpen:r.upperOpen};
      } else if(args[0]!==undefined && args[0]!==null)op.key=args[0];
      if(method==='openCursor')op.direction=args[1]||'next';
      rec.desc.operations.push(op);
      if(method==='openCursor'){
        const items=[];
        rec.results.push(items);
        req.addEventListener('success',()=>{if(req.result)items.push(structuredClone(req.result.value));});
      }else{
        const slot=rec.results.length;
        rec.results.push(null);
        req.addEventListener('success',()=>{rec.results[slot]=req.result??null;});
      }
      return req;
    };
  }
  if (typeof Document === 'undefined') return;
  const cookie = Object.getOwnPropertyDescriptor(Document.prototype,'cookie');
  if(cookie && cookie.set) Object.defineProperty(Document.prototype,'cookie',{...cookie,set(text){
    // Chromium uses wall time for Expires while application Date is virtual.
    // Express the identical duration as Max-Age so native eviction follows the episode clock.
    const expiry=/(?:^|;)\s*expires=([^;]+)/i.exec(text);
    if(expiry && !/(?:^|;)\s*max-age=/i.test(text) && Number.isFinite(Date.parse(expiry[1])))
      text+=';Max-Age='+Math.floor((Date.parse(expiry[1])-Date.now())/1000);
    cookie.set.call(this,text);
    const [pair,...attrs]=String(text).split(';');
    const idx=pair.indexOf('=');
    if(idx<0)return;
    const p={name:pair.slice(0,idx).trim(),value:pair.slice(idx+1).trim(),
             path:location.pathname.replace(/\/[^/]*$/,'') || '/'};
    for(const attr of attrs){
      const [k,v]=attr.trim().split('=');
      if(k.toLowerCase()==='path')p.path=v;
      if(k.toLowerCase()==='secure')p.secure=true;
      if(k.toLowerCase()==='samesite')p.sameSite=v.toLowerCase();
      if(k.toLowerCase()==='max-age')p.maxAge=Number(v);
      if(k.toLowerCase()==='domain')p.domain=v;
    }
    emit('storage.cookieSet',p);
  }});
  const nativeOpen=caches.open.bind(caches);
  const cacheNames=new WeakMap();
  caches.open=async function(name){
    const c=await nativeOpen(name);
    cacheNames.set(c,name);emit("storage.cacheOpen",{cache:String(name)});return c;
  };
  const href = req => {
    const u=new URL(req.url || req,location.href);
    return u.origin===location.origin?u.pathname+u.search:u.href;
  };
  const response=async res=>{
    if(!res)return null;
    const mime=(res.headers.get('content-type')||'').toLowerCase();
    if(/^(text\/|application\/(json|javascript|xml))/.test(mime))return {status:res.status,body:await res.clone().text()};
    const raw=await res.clone().arrayBuffer();
    const hash=await crypto.subtle.digest('SHA-256',raw);
    return {status:res.status,body:{mime,bytes:raw.byteLength,sha256:[...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('')}};
  };
  const removeCache = caches.delete.bind(caches);
  caches.delete = async name => {
    const removed = await removeCache(name);
    emit("storage.cacheRemove",{cache:String(name)},removed);
    return removed;
  };
  const nativeMatch=Cache.prototype.match;
  const nativeAddAll=Cache.prototype.addAll;
  Cache.prototype.addAll=async function(requests) {
    const list=Array.from(requests);
    const result=await nativeAddAll.call(this,list);
    const cache=cacheNames.get(this);
    for(const request of list) {
      const entry=await nativeMatch.call(this,request);
      if(entry) emit('storage.cachePut',{cache,url:href(request),response:await response(entry)});
    }
    return result;
  };
  for(const name of ['put','match','delete']){
    const orig=Cache.prototype[name];
    Cache.prototype[name]=function(...args){
      const p={cache:cacheNames.get(this),url:href(args[0])};
      const saved=name==='put'?args[1].clone():null;
      const promise=orig.apply(this,args);
      return promise.then(async ret=>{
        if(name==='put'){p.response=await response(saved);emit('storage.cachePut',p);}
        if(name==='match')emit('storage.cacheMatch',p,await response(ret));
        if(name==='delete')emit('storage.cacheDelete',p,ret);
        return ret;
      });
    };
  }
  // Observe only origin-private handles. User-selected file handles have no OPFS path.
  const getRoot = navigator.storage.getDirectory?.bind(navigator.storage);
  let opfsRoot, opfsTouched = false;
  let isCommittedOpfsFile = () => true;
  function emitOpfs(op, args) {
    opfsTouched = true;
    emit(op, args);
  }
  async function fileBytes(handle) {
    const file = await handle.getFile();
    if (file.size > 4 * 1024 * 1024) throw new RangeError("OPFS capture size exceeded");
    const bytes = new Uint8Array(await file.arrayBuffer());
    let text = '';
    for (let i=0; i<bytes.length; i+=8192) text += String.fromCharCode(...bytes.subarray(i,i+8192));
    return btoa(text);
  }
  async function walkFiles(handle, path, visit) {
    if (handle.kind === 'file') return visit(handle, path);
    for await (const [name, child] of handle.entries())
      await walkFiles(child, [...path, name], visit);
  }
  if (getRoot && self.FileSystemFileHandle) {
    navigator.storage.getDirectory = async function() {
      opfsRoot = await getRoot();
      return opfsRoot;
    };
    const fileProto = FileSystemFileHandle.prototype;
    const dirProto = FileSystemDirectoryHandle.prototype;
    const writable = fileProto.createWritable;
    const activeSwapFiles = new Set();
    function committedFile(path) {
      return !activeSwapFiles.has(path.join('/'));
    }
    fileProto.createWritable = async function(...args) {
      const path = opfsRoot && await opfsRoot.resolve(this);
      if (!path) return writable.apply(this, args);
      let directory = opfsRoot;
      for (const part of path.slice(0, -1)) directory = await directory.getDirectoryHandle(part);
      const base = path.at(-1), before = new Set();
      for await (const name of directory.keys()) before.add(name);
      const stream = await writable.apply(this, args);
      // Chromium exposes temporary swap entries until the writer settles.
      // Keep any preexisting entries, including files an app named *.crswap.
      const swaps = [];
      for await (const name of directory.keys()) {
        const suffix = name.startsWith(base) ? name.slice(base.length) : '';
        if (!before.has(name) && /^(?:\.\d+)?\.crswap$/.test(suffix)) {
          const key = [...path.slice(0, -1), name].join('/');
          activeSwapFiles.add(key);
          swaps.push(key);
        }
      }
      const handle = this, close = stream.close.bind(stream), abort = stream.abort.bind(stream);
      stream.close = async () => {
        await close();
        for (const key of swaps) activeSwapFiles.delete(key);
        emitOpfs('storage.opfsWrite', {path:path.join('/'),base64:await fileBytes(handle)});
      };
      stream.abort = async (...args) => {
        await abort(...args);
        for (const key of swaps) activeSwapFiles.delete(key);
      };
      return stream;
    };
    isCommittedOpfsFile = committedFile;
    const getFileHandle = dirProto.getFileHandle;
    dirProto.getFileHandle = async function(name, options) {
      const path = options?.create && opfsRoot && await opfsRoot.resolve(this);
      let existed = true;
      if (path) {
        try { await getFileHandle.call(this,name); }
        catch (error) { if (error.name === 'NotFoundError') existed = false; else throw error; }
      }
      const handle = await getFileHandle.call(this,name,options);
      if (!existed) emitOpfs('storage.opfsWrite',{path:[...path,name].join('/'),base64:''});
      return handle;
    };
    const removeEntry = dirProto.removeEntry;
    dirProto.removeEntry = async function(name, options) {
      const path = opfsRoot && await opfsRoot.resolve(this), removed=[];
      if (path) {
        for await (const [key,handle] of this.entries()) {
          if (key === name) await walkFiles(handle,[...path,key],(_,p)=>{ if (isCommittedOpfsFile(p)) removed.push(p.join('/')); });
        }
      }
      await removeEntry.call(this,name,options);
      for (const p of removed) emitOpfs('storage.opfsDelete',{path:p});
    };
  }
  window.__persistentState=async()=>{
    inspecting=true;
    try {
      const state={};
      const dbs=await indexedDB.databases();
      if(dbs.length)state.indexedDB={};
      for(const info of dbs){
        const req=idbOpen(info.name);
        const db=await new Promise((ok,no)=>{req.onsuccess=()=>ok(req.result);req.onerror=no;});
        const item={version:db.version,stores:{}};
        try{
          for(const name of db.objectStoreNames){
            const store=transaction.call(db,name).objectStore(name),records={};
            await new Promise((ok,no)=>{
              const r=cursor.call(store);r.onerror=no;r.onsuccess=()=>{
                const c=r.result;if(!c)return ok();
                records[JSON.stringify(c.key)]=c.value;c.continue();
              };
            });
            item.stores[name]={schema:schema(store),records};
          }
        }finally{db.close();}
        state.indexedDB[info.name]=item;
      }
      const names=await caches.keys();
      if(names.length)state.caches={};
      for(const name of names){
        const cache=await nativeOpen(name);
        const content={};
        for(const req of await cache.keys())content[href(req)]=await response(await nativeMatch.call(cache,req));
        state.caches[name]=content;
      }
      if (opfsRoot) {
        const files = {};
        await walkFiles(opfsRoot,[],async (handle,path) => {
          if (isCommittedOpfsFile(path)) files[path.join('/')] = await fileBytes(handle);
        });
        if (Object.keys(files).length || opfsTouched) state.opfs = files;
      }
      return state;
    }finally{inspecting=false;}
  };
})();
