const fs = require('node:fs');
const {search} = require('./jmespath.js');
const inputs = JSON.parse(fs.readFileSync(0, 'utf8'));
process.stdout.write(JSON.stringify(inputs.map(([query, data]) => {
    try {
        return {value: search(data, query)};
    } catch (error) {
        return {error: error.name};
    }
})));
