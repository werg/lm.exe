const fs = require('node:fs');

function tagged(value, TomlDate) {
    if (typeof value === 'string') return {type: 'string', value};
    if (typeof value === 'boolean') return {type: 'bool', value: value.toString()};
    if (typeof value === 'bigint') return {type: 'integer', value: value.toString()};
    if (typeof value === 'number') {
        return {type: 'float', value: Number.isNaN(value) ? 'nan' :
            value === Infinity ? 'inf' : value === -Infinity ? '-inf' : value.toString()};
    }
    if (value instanceof TomlDate) {
        let type = value.isDateTime() ? 'datetime' : value.isDate() ? 'date' : 'time';
        if (value.isLocal()) type += '-local';
        return {type, value: value.toISOString()};
    }
    if (Array.isArray(value)) return value.map(item => tagged(item, TomlDate));
    return Object.fromEntries(Object.entries(value).map(([key, item]) => [key, tagged(item, TomlDate)]));
}

function operation(name) {
    if (name === 'patch') {
        const {applyPatch} = require('./patch');
        return ({doc, patch}) => applyPatch(doc, patch, true, true, true).newDocument;
    }
    if (name === 'csv') {
        const {parse} = require('./csv/sync.cjs');
        return text => parse(text, {columns: true});
    }
    if (name === 'yaml') {
        const {parseAllDocuments} = require('./yaml/index.js');
        return text => parseAllDocuments(text).map(doc => {
            if (doc.errors.length) throw doc.errors[0];
            return doc.toJS({maxAliasCount: 40});
        });
    }
    if (name === 'toml') {
        const {parse, TomlDate} = require('./toml/index.js');
        return text => tagged(parse(text, {integersAsBigInt: true, useLegacyDate: true}), TomlDate);
    }
    throw new Error('unknown fixture family');
}

const apply = operation(process.argv[2]);
const batch = JSON.parse(fs.readFileSync(0, 'utf8'));
const reply = batch.map(request => {
    try {
        const value = apply(request);
        return value === undefined ? {ok: false, error: 'undefined'} : {ok: true, value};
    } catch (error) {
        return {ok: false, error: error.name};
    }
});
process.stdout.write(JSON.stringify(reply) + '\n');
