module.exports = function (program, input) {
  let accumulator = 0;
  let output = '';
  for (const command of program.split('')) {
    if (command === 'h') break;
    if (command === 'i') accumulator++;
    if (command === 'd') accumulator--;
    if (command === 's') accumulator *= accumulator;
    if (accumulator === -1 || accumulator === 256) accumulator = 0;
    if (command === 'o') output += String(accumulator) + '\n';
  }
  return {status: 'completed', output: output};
};
