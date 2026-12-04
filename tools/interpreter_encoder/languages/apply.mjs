#!/usr/bin/env node
import {readFileSync} from 'node:fs';
import {apply, digest, encode} from '../apply.mjs';

const request = JSON.parse(readFileSync(0, 'utf8'));
const artifact = encode(request.format, request.source);
const programs = request.programs.map(args => ({mode: 'semantic-json', args}));
console.log(JSON.stringify({artifact_digest: digest(artifact), results: apply(artifact, programs)}));
