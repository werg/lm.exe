const fs = require('node:fs');
const http = require('node:http');
const {Socket} = require('node:net');
const backend = require('./index.js');
const {input} = JSON.parse(fs.readFileSync(0, 'utf8'));
const jobs = JSON.parse(fs.readFileSync(input, 'utf8'));

function execute([method, ...args]) {
  try {
    if (method === 'range') {
      const result = backend(...args);
      return Array.isArray(result) ? {type: result.type, ranges: Array.from(result)} : result;
    }
    const value = args[0];
    if (value && Object.hasOwn(value, 'responseHeader')) {
      const request = new http.IncomingMessage(new Socket());
      const response = new http.ServerResponse(request);
      if (value.responseHeader !== null) response.setHeader('content-type', value.responseHeader);
      args[0] = response;
    } else if (method === 'parse' && value && Object.hasOwn(value, 'headers')) {
      const request = new http.IncomingMessage(new Socket());
      request.headers = value.headers;
      args[0] = request;
    }
    return backend[method](...args);
  } catch (error) {
    return {error: error.message};
  }
}
console.log(JSON.stringify(jobs.map(execute)));
