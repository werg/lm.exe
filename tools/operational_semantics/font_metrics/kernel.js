// Evaluate the OpenType HVAR horizontal advance program in font units.
// All axis coordinates are normalized F2Dot14 integers after avar mapping.
const program = require('./data.json');
module.exports = function advance(staticCoordinates, glyphIDs) {
  const scalars = program.regions.map(region => {
    let v = 1;
    for (let a = 0; a < region.length; a++) {
      const [lo, peak, hi] = region[a], x = staticCoordinates[a];
      if (peak === 0 || lo > peak || peak > hi || (lo < 0 && hi > 0) || x === peak) continue;
      if (x <= lo || x >= hi) return 0;
      v *= x < peak ? (x-lo)/(peak-lo) : (hi-x)/(hi-peak);
    }
    return v;
  });
  return glyphIDs.map(id => {
    const record = program.records[program.glyphRecords[id]];
    let delta = 0;
    for (const [region,amount] of record[1]) delta += scalars[region]*amount;
    return record[0]+Math.floor(delta+0.5);
  });
};
