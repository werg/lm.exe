// Observe successful calls in the page realm; promise callbacks settle in native order.
(() => {
  const effects = window.__reactiveEffects;
  const output = {};
  const data = v => {
    if (v instanceof ArrayBuffer || ArrayBuffer.isView(v)) {
      const bytes = v instanceof ArrayBuffer ? new Uint8Array(v) : new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
      return {base64:btoa(Array.from(bytes, x=>String.fromCharCode(x)).join(''))};
    }
    if (v instanceof Error) return {name:v.name,message:v.message};
    return v === undefined ? null : structuredClone(v);
  };
  const emit = (op, p, ret=null) => effects.push({operation:op,arguments:[data(p)],result:data(ret)});
  const inbound = (kind,p) => effects.push({inbound:{kind,...data(p)}});
  function append(op,p) {
    (output[op] ??= []).push(data(p));
    emit(op,p);
  }
  function patch(proto, key, wrapper) {
    if (proto && typeof proto[key] === 'function') {
      const original=proto[key];
      proto[key]=function(...args) {return wrapper.call(this,original,args);};
    }
  }
  const absolute = url => {
    const u=new URL(url,location.href);
    return u.host===location.host && ['http:','https:','ws:','wss:'].includes(u.protocol) ? u.pathname+u.search+u.hash : u.href;
  };
  const aliases = window.__fixtureEndpointAliases || {};
  function endpoint(url, websocket = false) {
    const target = aliases[String(url)];
    if (!target) return url;
    const routed = new URL(target, location.href);
    if (websocket) routed.protocol = routed.protocol === 'https:' ? 'wss:' : 'ws:';
    return routed.href;
  }
  function wrapConstructor(name, construct) {
    if (!window[name]) return;
    window[name] = new Proxy(window[name], {construct:(target,args,newTarget) => {
      if (name === 'EventSource' || name === 'WebSocket') {
        args[0] = endpoint(args[0], name === 'WebSocket');
      }
      const instance=Reflect.construct(target,args,newTarget);
      construct(instance,args);
      return instance;
    }});
  }
  let handle=0;
  for (const [name,domain,key] of [['Worker','worker','workerId'],['SharedWorker','worker','workerId'],
                                     ['WebSocket','ws','socketId'],['EventSource','sse','sourceId']]) {
    wrapConstructor(name,(instance,args)=>{
      const id=domain+ ++handle;
      const p={[key]:id,url:absolute(args[0]),type:name};
      const state=((output[domain] ??= {})[id]={open:p,messages:[],closed:false});
      emit(domain + (domain==='worker'?'.spawn':'.connect'),p);
      const port=name==='SharedWorker'?instance.port:instance;
      port.addEventListener('message',e=>inbound(domain==='worker'?'worker_inbound':domain+'_inbound',
                                                {[key]:id,data:data(e.data)}));
      patch(port,domain==='worker'?'postMessage':'send',function(original,args) {
        const payload={[key]:id,data:data(args[0])}; // Transfer may detach the source buffer.
        const ret=original.apply(this,args);
        state.messages.push(payload);
        emit(domain+(domain==='worker'?'.postMessage':'.send'),payload);
        return ret;
      });
      patch(instance,domain==='worker'?'terminate':'close',function(original,args) {
        const ret=original.apply(this,args);
        state.close={[key]:id,...(args.length?{code:args[0],reason:args[1]||''}:{})};
        state.closed=true;
        emit(domain+(domain==='worker'?'.terminate':'.close'),state.close);
        return ret;
      });
    });
  }
  wrapConstructor('BroadcastChannel',(ch,args)=>{
    const name=String(args[0]);
    ch.addEventListener('message',e=>inbound('broadcast_msg',{name,data:data(e.data)}));
    patch(ch,'postMessage',function(orig,args) {
      const result=orig.apply(this,args);append('channel.broadcast',{name,data:data(args[0])});return result;
    });
  });
  patch(window.MessagePort?.prototype,'postMessage',function(orig,args) {
    const payload={data:data(args[0])};
    const result=orig.apply(this,args);append('channel.portPost',payload);return result;
  });
  patch(navigator,'sendBeacon',function(orig,args) {
    const ret=orig.apply(this,args);
    if (ret) {
      const url = absolute(args[0]), body = args[1];
      if (body instanceof Blob) body.text().then(text => append('net.sendBeacon',{url,body:text}));
      else append('net.sendBeacon',{url,body:data(body)});
    }
    return ret;
  });
  patch(navigator.serviceWorker,'register',function(orig,args){
    const ret=orig.apply(this,args);
    ret.then(reg=>append('sw.register',{url:absolute(args[0]),scope:absolute(reg.scope)}),()=>{});
    return ret;
  });
  patch(document,'execCommand',function(orig,args) {
    const command = String(args[0]).toLowerCase();
    const active = document.activeElement;
    const selection = active && typeof active.selectionStart === 'number'
      ? active.value.slice(active.selectionStart,active.selectionEnd)
      : String(document.getSelection());
    const result = orig.apply(this,args);
    if (result && (command==='copy' || command==='cut')) {
      output.clipboard = selection;
      emit('browser.clipboardWrite',{text:selection});
    }
    return result;
  });
  patch(navigator.clipboard,'writeText',function(orig,args) {
    const ret=orig.apply(this,args);
    ret.then(()=>{output.clipboard=String(args[0]);emit('browser.clipboardWrite',{text:output.clipboard});},()=>{});
    return ret;
  });
  patch(navigator.clipboard,'readText',function(orig,args) {
    const ret=orig.apply(this,args);
    ret.then(text=>emit('browser.clipboardRead',{},text),()=>{});
    return ret;
  });
  for (const level of ['debug','log','info','warn','error']) {
    patch(console,level,function(orig,args) {
      const ret=orig.apply(this,args);
      const values=args.map(arg=>{
        try { const copy=data(arg); JSON.stringify(copy); return copy; }
        catch { return Object.prototype.toString.call(arg); }
      });
      append('browser.console',{level,args:values});return ret;
    });
  }
  window.addEventListener('error',e=>append('browser.console',{level:'error',args:[e.message||'Resource error']}));
  window.addEventListener('unhandledrejection',e=>append('browser.console',{level:'unhandledrejection',args:[data(e.reason)]}));
  window.addEventListener('storage',e=>inbound('storage_event',{area:e.storageArea===localStorage?'local':'session',key:e.key,oldValue:e.oldValue,newValue:e.newValue}));
  const normalizeHeaders = headers => Object.fromEntries(new Headers(headers));
  patch(window,'fetch',function(orig,args) {
    if (typeof args[0] === 'string') args[0] = endpoint(args[0]);
    const input=args[0],init=args[1]||{},url=absolute(input.url||input);
    const method=(init.method||input.method||'GET').toUpperCase();
    const p={url,method,headers:normalizeHeaders(init.headers||input.headers),body:init.body ?? null};
    for (const [key, fallback] of Object.entries({credentials:'same-origin',redirect:'follow',cache:'default',mode:'cors'})) {
      const value=init[key] ?? input[key];
      if (value !== undefined && value !== fallback) p[key]=value;
    }
    const marker={operation:'http.request',arguments:[p],result:null};
    effects.push(marker);
    (output.requests ??= []).push(p);
    const ret=orig.apply(this,args);
    return ret.then(res=>{
      inbound('network_response',{url,status:res.status});
      return res;
    },err=>{
      marker.status='rejected';marker.result={code:err.name};throw err;
    });
  });
  const xhrInfo=new WeakMap();
  patch(XMLHttpRequest.prototype,'open',function(orig,args){
    args[1] = endpoint(args[1]);
    xhrInfo.set(this,{method:String(args[0]).toUpperCase(),url:absolute(args[1]),headers:{},body:null});
    return orig.apply(this,args);
  });
  patch(XMLHttpRequest.prototype,'setRequestHeader',function(orig,args){
    const ret=orig.apply(this,args);
    xhrInfo.get(this).headers[args[0].toLowerCase()]=args[1];return ret;
  });
  patch(XMLHttpRequest.prototype,'send',function(orig,args){
    const p=xhrInfo.get(this);p.body=args[0]??null;
    if (this.withCredentials) p.credentials='include';
    effects.push({operation:'http.request',arguments:[p],result:null});
    (output.requests??=[]).push(p);
    this.addEventListener('loadend',()=>inbound('network_response',{url:p.url,status:this.status}));
    return orig.apply(this,args);
  });
  const timerIds=new Map();
  let nextTimer=0;
  for (const [schedule,cancel,repeat] of [['setTimeout','clearTimeout',false],['setInterval','clearInterval',true],
                                         ['requestAnimationFrame','cancelAnimationFrame',false]]) {
    patch(window,schedule,function(orig,args){
      const cb=args[0];
      if(typeof cb!=='function')return orig.apply(this,args);
      const timerId='t'+ ++nextTimer;
      const p={timerId,kind:schedule,ms:schedule==='requestAnimationFrame'?0:Number(args[1]||0),repeat};
      const wrapped=function(...cbArgs){
        inbound('timer_tick',{timerId});
        if(!repeat)delete output.timers[timerId];
        return cb.apply(this,cbArgs);
      };
      const native=orig.apply(this,[wrapped,...args.slice(1)]);
      timerIds.set(native,timerId);
      (output.timers ??= {})[timerId]=p;
      emit('browser.timerSchedule',p);
      return native;
    });
    patch(window,cancel,function(orig,args) {
      const ret=orig.apply(this,args),timerId=timerIds.get(args[0]);
      if(timerId){delete output.timers[timerId];emit('browser.timerCancel',{timerId});}
      return ret;
    });
  }
  window.__reactiveChannelState=()=>structuredClone(output);
})();
