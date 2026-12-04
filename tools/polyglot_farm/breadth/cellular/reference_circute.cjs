const fs = require('node:fs');
const vm = require('node:vm');
const context = {window:{},yoob:{}};
vm.createContext(context, {codeGeneration:{strings:false,wasm:false}});
for (const name of ['demo/yoob/playfield.js','script/circute.js']) {
  vm.runInContext(fs.readFileSync('/src/'+name,'utf8'),context);
}
const results = JSON.parse(fs.readFileSync(0,'utf8')).map(program => {
  const fresh = () => new context.yoob.Playfield().init({defaultValue:'Space'});
  let current = fresh();
  current.load(0,0,program,context.loadMapper);
  const frames = [];
  for (let i=0; i<2; i++) {
    const next = fresh();
    context.evolve_playfield(current,next);
    frames.push({origin: [next.minX,next.minY], frame:next.dump(context.dumpMapper)});
    current = next;
  }
  return frames;
});
process.stdout.write(JSON.stringify(results));
