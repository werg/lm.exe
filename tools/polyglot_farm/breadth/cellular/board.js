module.exports = function evolve(program, input) {
  const ticks = input.generations;
  const lines = program.replace(/\r/g, '').split('\n');
  const pad = ticks + 1;
  const height = lines.length + pad * 2;
  const width = lines.reduce(function (n,row) {return Math.max(n,row.length);},0) + pad * 2;
  let board = Array(height * width).fill(' ');
  for (let y = 0; y < lines.length; y++) {
    for (let x = 0; x < lines[y].length; x++) board[(y+pad)*width + x+pad] = lines[y][x];
  }
  for (let step = 0; step < ticks; step++) {
    const next = Array(height * width).fill(' ');
    for (let y = 1; y < height-1; y++) {
      for (let x = 1; x < width-1; x++) {
        const pos = y*width+x;
        function read(dx, dy) {return board[pos + dx + dy*width];}
        function count(states) {
          let n = 0;
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if ((dx || dy) && states.includes(read(dx, dy))) n++;
            }
          }
          return n;
        }
        let value = board[pos];
        TRANSITIONS
        next[pos] = value;
      }
    }
    board = next;
  }
  let left = width, right = -1, top = height, bottom = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (board[y*width+x] === ' ') continue;
      left = Math.min(left,x); right = Math.max(right,x);
      top = Math.min(top,y); bottom = Math.max(bottom,y);
    }
  }
  let frame = '';
  for (let y = top; y <= bottom; y++) frame += board.slice(y*width+left,y*width+right+1).join('') + '\n';
  return {origin:right < 0 ? null : [left-pad,top-pad],frame:frame};
};
