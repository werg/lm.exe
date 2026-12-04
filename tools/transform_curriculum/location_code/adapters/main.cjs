const fs = require('node:fs');
const olc = require('./openlocationcode.js');

function execute([op, a, b, c]) {
  switch (op) {
    case 'encode': return olc.encode(Number(a), Number(b), Number(c));
    case 'shorten': return olc.shorten(a, Number(b), Number(c));
    case 'recover': return olc.recoverNearest(a, Number(b), Number(c));
    case 'validity': return [olc.isValid(a), olc.isShort(a), olc.isFull(a)].map(Number).join('\t');
    case 'decode': {
      const area = olc.decode(a);
      return [area.codeLength, Math.round(area.latitudeLo * 25000000), Math.round(area.longitudeLo * 8192000),
              Math.round(area.latitudeHi * 25000000), Math.round(area.longitudeHi * 8192000)].join('\t');
    }
    default: throw new Error('unknown operation');
  }
}
const lines = fs.readFileSync(0, 'utf8').split('\n');
if (lines.at(-1) === '') lines.pop();
for (const line of lines) console.log(execute(line.split('\t')));
