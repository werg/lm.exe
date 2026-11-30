#!/usr/bin/env node
/**
 * Deterministic JS/TS AST -> Structured Pseudocode translator for Wave 18 (spec_to_exec).
 *
 * Uses `acorn` for JavaScript and `typescript` (`ts.createSourceFile`) for TypeScript /
 * JSX / fallback JS so every real-OSS JS/TS module parses cleanly.
 *
 * Usage:
 *   Single JSON on stdin:  {"source": "...", "language": "js"|"ts", "entry": "fn", "maxChars": 3500}
 *   NDJSON batch (--batch): one JSON object per line on stdin -> one JSON object per line on stdout.
 */

import {createInterface} from 'node:readline';
import {createRequire} from 'node:module';

const require = createRequire(import.meta.url);
let acorn = null;
let ts = null;
try {
  acorn = await import('acorn');
} catch {
  try { acorn = require('acorn'); } catch { acorn = null; }
}
try {
  ts = require('typescript');
} catch {
  try { ts = await import('typescript'); ts = ts.default ?? ts; } catch { ts = null; }
}

const SIDE_EFFECT_PREFIXES = [
  'fs.', 'http.', 'kv.', 'env.', 'platform.', 'console.', 'browser.', 'dom.',
  'db.', 'sql.', 'proc.', 'process.', 'net.', 'fetch', 'localStorage.', 'sessionStorage.',
  'document.', 'window.', 'navigator.', 'crypto.', 'Math.random', 'Date.now',
];

function isSideEffectCall(callee) {
  if (!callee) return false;
  const s = String(callee);
  return SIDE_EFFECT_PREFIXES.some(p => s === p || s.startsWith(p) || s.includes('.' + p));
}

function compactText(text, maxLen = 120) {
  const s = String(text ?? '').replace(/\s+/g, ' ').trim();
  if (s.length <= maxLen) return s;
  return s.slice(0, maxLen - 3) + '...';
}

function cleanDocComment(raw) {
  if (!raw) return '';
  return String(raw)
    .replace(/^\/\*\*?/, '')
    .replace(/\*\/$/, '')
    .split('\n')
    .map(l => l.replace(/^\s*\*?\s?/, '').trim())
    .filter(Boolean)
    .join(' ');
}

// ---------- Acorn (JS) AST Walker ----------

function acornExpr(node, src, depth = 0) {
  if (!node) return '';
  if (depth > 6) return compactText(src.slice(node.start, node.end), 80);
  switch (node.type) {
    case 'Identifier': return node.name;
    case 'Literal': return JSON.stringify(node.value);
    case 'ThisExpression': return 'this';
    case 'Super': return 'super';
    case 'MemberExpression': {
      const obj = acornExpr(node.object, src, depth + 1);
      const prop = node.computed ? `[${acornExpr(node.property, src, depth + 1)}]` : `.${acornExpr(node.property, src, depth + 1)}`;
      return `${obj}${prop}`;
    }
    case 'CallExpression': {
      const callee = acornExpr(node.callee, src, depth + 1);
      const args = (node.arguments || []).map(a => acornExpr(a, src, depth + 1)).join(', ');
      return `${callee}(${compactText(args, 90)})`;
    }
    case 'NewExpression': {
      const callee = acornExpr(node.callee, src, depth + 1);
      const args = (node.arguments || []).map(a => acornExpr(a, src, depth + 1)).join(', ');
      return `new ${callee}(${compactText(args, 70)})`;
    }
    case 'AwaitExpression':
      return `AWAIT ${acornExpr(node.argument, src, depth + 1)}`;
    case 'YieldExpression':
      return `YIELD ${node.argument ? acornExpr(node.argument, src, depth + 1) : ''}`.trim();
    case 'UnaryExpression':
      return `${node.operator}${node.operator.length > 1 ? ' ' : ''}${acornExpr(node.argument, src, depth + 1)}`;
    case 'UpdateExpression':
      return node.prefix ? `${node.operator}${acornExpr(node.argument, src, depth + 1)}` : `${acornExpr(node.argument, src, depth + 1)}${node.operator}`;
    case 'BinaryExpression':
    case 'LogicalExpression':
      return `${acornExpr(node.left, src, depth + 1)} ${node.operator} ${acornExpr(node.right, src, depth + 1)}`;
    case 'AssignmentExpression':
      return `${acornExpr(node.left, src, depth + 1)} ${node.operator} ${acornExpr(node.right, src, depth + 1)}`;
    case 'ConditionalExpression':
      return `(${acornExpr(node.test, src, depth + 1)} ? ${acornExpr(node.consequent, src, depth + 1)} : ${acornExpr(node.alternate, src, depth + 1)})`;
    case 'ArrayExpression':
      return `[${compactText((node.elements || []).map(e => (e ? acornExpr(e, src, depth + 1) : '')).join(', '), 80)}]`;
    case 'ObjectExpression': {
      const props = (node.properties || []).slice(0, 6).map(p => {
        if (p.type === 'SpreadElement') return `...${acornExpr(p.argument, src, depth + 1)}`;
        const k = p.computed ? `[${acornExpr(p.key, src, depth + 1)}]` : acornExpr(p.key, src, depth + 1);
        return p.shorthand ? k : `${k}: ${acornExpr(p.value, src, depth + 1)}`;
      });
      const suffix = (node.properties || []).length > 6 ? ', ...' : '';
      return `{${compactText(props.join(', ') + suffix, 90)}}`;
    }
    case 'ArrowFunctionExpression':
    case 'FunctionExpression': {
      const params = (node.params || []).map(p => acornPattern(p, src)).join(', ');
      return `fn(${params})`;
    }
    case 'TemplateLiteral':
      return compactText(src.slice(node.start, node.end), 90);
    case 'SpreadElement':
      return `...${acornExpr(node.argument, src, depth + 1)}`;
    case 'ChainExpression':
      return acornExpr(node.expression, src, depth + 1);
    default:
      return compactText(src.slice(node.start, node.end), 90);
  }
}

function acornPattern(node, src) {
  if (!node) return '_';
  switch (node.type) {
    case 'Identifier': return node.name;
    case 'AssignmentPattern': return `${acornPattern(node.left, src)}=${acornExpr(node.right, src, 2)}`;
    case 'RestElement': return `...${acornPattern(node.argument, src)}`;
    case 'ObjectPattern':
      return `{${(node.properties || []).slice(0, 6).map(p => p.type === 'RestElement' ? `...${acornPattern(p.argument, src)}` : acornPattern(p.key, src)).join(', ')}}`;
    case 'ArrayPattern':
      return `[${(node.elements || []).slice(0, 6).map(e => e ? acornPattern(e, src) : '_').join(', ')}]`;
    default:
      return compactText(src.slice(node.start, node.end), 40);
  }
}

function acornWalkStmt(node, src, lines, indent, state) {
  if (!node || lines.length >= state.maxLines) return;
  const pad = '  '.repeat(indent);
  const push = (text) => {
    if (lines.length < state.maxLines) lines.push(pad + text);
  };

  switch (node.type) {
    case 'BlockStatement':
      for (const stmt of node.body || []) acornWalkStmt(stmt, src, lines, indent, state);
      break;
    case 'EmptyStatement':
    case 'ImportDeclaration':
      break;
    case 'ExportNamedDeclaration':
      if (node.declaration) acornWalkStmt(node.declaration, src, lines, indent, state);
      break;
    case 'ExportDefaultDeclaration':
      if (node.declaration) {
        if (node.declaration.type === 'FunctionDeclaration' || node.declaration.type === 'ClassDeclaration') {
          acornWalkStmt(node.declaration, src, lines, indent, state);
        } else {
          push(`EXPORT DEFAULT ${acornExpr(node.declaration, src)}`);
        }
      }
      break;
    case 'FunctionDeclaration': {
      const name = node.id ? node.id.name : '<anonymous>';
      const params = (node.params || []).map(p => acornPattern(p, src)).join(', ');
      const prefix = node.async ? 'ASYNC PROCEDURE' : 'PROCEDURE';
      push(`${prefix} ${name}(${params}):`);
      acornWalkStmt(node.body, src, lines, indent + 1, state);
      break;
    }
    case 'ClassDeclaration': {
      const name = node.id ? node.id.name : '<anonymous>';
      const sup = node.superClass ? ` EXTENDS ${acornExpr(node.superClass, src)}` : '';
      push(`CLASS ${name}${sup}:`);
      for (const member of node.body?.body || []) {
        if (member.type === 'MethodDefinition') {
          const mName = acornExpr(member.key, src);
          const params = (member.value?.params || []).map(p => acornPattern(p, src)).join(', ');
          const mPref = member.value?.async ? 'ASYNC METHOD' : 'METHOD';
          if (lines.length < state.maxLines) lines.push('  '.repeat(indent + 1) + `${mPref} ${mName}(${params}):`);
          acornWalkStmt(member.value?.body, src, lines, indent + 2, state);
        }
      }
      break;
    }
    case 'VariableDeclaration': {
      for (const decl of node.declarations || []) {
        const lhs = acornPattern(decl.id, src);
        if (!decl.init) {
          push(`SET ${lhs} = undefined`);
        } else if (decl.init.type === 'ArrowFunctionExpression' || decl.init.type === 'FunctionExpression') {
          const params = (decl.init.params || []).map(p => acornPattern(p, src)).join(', ');
          const pref = decl.init.async ? 'ASYNC PROCEDURE' : 'PROCEDURE';
          push(`${pref} ${lhs}(${params}):`);
          if (decl.init.body?.type === 'BlockStatement') {
            acornWalkStmt(decl.init.body, src, lines, indent + 1, state);
          } else {
            if (lines.length < state.maxLines) lines.push('  '.repeat(indent + 1) + `RETURN ${acornExpr(decl.init.body, src)}`);
          }
        } else {
          const initExpr = acornExpr(decl.init, src);
          const unwrapped = decl.init.type === 'AwaitExpression' ? decl.init.argument : decl.init;
          if (unwrapped?.type === 'CallExpression') {
            const callee = acornExpr(unwrapped.callee, src);
            if (isSideEffectCall(callee) || state.declaredTools.has(callee)) {
              push(`SET ${lhs} = CALL ${initExpr}`);
              break;
            }
          }
          push(`SET ${lhs} = ${initExpr}`);
        }
      }
      break;
    }
    case 'ExpressionStatement': {
      const e = node.expression;
      if (e.type === 'Literal' && e.value === 'use strict') break;
      const unwrapped = e.type === 'AwaitExpression' ? e.argument : e;
      if (unwrapped?.type === 'CallExpression') {
        const callee = acornExpr(unwrapped.callee, src);
        if (isSideEffectCall(callee) || state.declaredTools.has(callee)) {
          push(`CALL ${acornExpr(e, src)}`);
          break;
        }
      }
      if (e.type === 'AssignmentExpression') {
        push(`UPDATE ${acornExpr(e, src)}`);
      } else {
        push(`DO ${acornExpr(e, src)}`);
      }
      break;
    }
    case 'IfStatement': {
      push(`IF ${acornExpr(node.test, src)}:`);
      acornWalkStmt(node.consequent, src, lines, indent + 1, state);
      let alt = node.alternate;
      while (alt) {
        if (alt.type === 'IfStatement') {
          push(`ELIF ${acornExpr(alt.test, src)}:`);
          acornWalkStmt(alt.consequent, src, lines, indent + 1, state);
          alt = alt.alternate;
        } else {
          push('ELSE:');
          acornWalkStmt(alt, src, lines, indent + 1, state);
          alt = null;
        }
      }
      break;
    }
    case 'ForStatement': {
      const init = node.init ? compactText(src.slice(node.init.start, node.init.end), 50) : '';
      const test = node.test ? acornExpr(node.test, src) : 'true';
      const upd = node.update ? acornExpr(node.update, src) : '';
      push(`FOR (${init}; ${test}; ${upd}):`);
      acornWalkStmt(node.body, src, lines, indent + 1, state);
      break;
    }
    case 'ForOfStatement':
    case 'ForInStatement': {
      const kw = node.type === 'ForOfStatement' ? 'IN' : 'KEYS OF';
      const left = node.left.type === 'VariableDeclaration'
        ? acornPattern(node.left.declarations[0]?.id, src)
        : acornPattern(node.left, src);
      push(`FOR ${left} ${kw} ${acornExpr(node.right, src)}:`);
      acornWalkStmt(node.body, src, lines, indent + 1, state);
      break;
    }
    case 'WhileStatement':
      push(`WHILE ${acornExpr(node.test, src)}:`);
      acornWalkStmt(node.body, src, lines, indent + 1, state);
      break;
    case 'DoWhileStatement':
      push('REPEAT:');
      acornWalkStmt(node.body, src, lines, indent + 1, state);
      push(`UNTIL NOT (${acornExpr(node.test, src)})`);
      break;
    case 'SwitchStatement':
      push(`SWITCH ${acornExpr(node.discriminant, src)}:`);
      for (const c of node.cases || []) {
        if (lines.length >= state.maxLines) break;
        lines.push('  '.repeat(indent + 1) + (c.test ? `CASE ${acornExpr(c.test, src)}:` : 'DEFAULT:'));
        for (const s of c.consequent || []) acornWalkStmt(s, src, lines, indent + 2, state);
      }
      break;
    case 'TryStatement':
      push('TRY:');
      acornWalkStmt(node.block, src, lines, indent + 1, state);
      if (node.handler) {
        const param = node.handler.param ? ` ${acornPattern(node.handler.param, src)}` : '';
        push(`CATCH${param}:`);
        acornWalkStmt(node.handler.body, src, lines, indent + 1, state);
      }
      if (node.finalizer) {
        push('FINALLY:');
        acornWalkStmt(node.finalizer, src, lines, indent + 1, state);
      }
      break;
    case 'ReturnStatement':
      push(node.argument ? `RETURN ${acornExpr(node.argument, src)}` : 'RETURN');
      break;
    case 'ThrowStatement':
      push(`THROW ${acornExpr(node.argument, src)}`);
      break;
    case 'BreakStatement':
      push('BREAK');
      break;
    case 'ContinueStatement':
      push('CONTINUE');
      break;
    default:
      push(compactText(src.slice(node.start, node.end), 100));
  }
}

function tryAcornPseudocode(source, entry, declaredTools, maxLines) {
  if (!acorn) return null;
  let ast = null;
  for (const sourceType of ['module', 'script']) {
    try {
      ast = acorn.parse(source, {ecmaVersion: 'latest', sourceType, allowReturnOutsideFunction: true});
      break;
    } catch { /* try next */ }
  }
  if (!ast) return null;
  const state = {maxLines, declaredTools: new Set(declaredTools || [])};
  const body = ast.body || [];
  // Prioritize entry function first if found at top level
  const ordered = [];
  if (entry) {
    const entryNode = body.find(n =>
      (n.type === 'FunctionDeclaration' && n.id?.name === entry) ||
      (n.type === 'ExportNamedDeclaration' && n.declaration?.id?.name === entry) ||
      (n.type === 'VariableDeclaration' && n.declarations?.some(d => d.id?.name === entry))
    );
    if (entryNode) ordered.push(entryNode);
  }
  for (const stmt of body) {
    if (!ordered.includes(stmt)) ordered.push(stmt);
  }
  const lines = [];
  for (const stmt of ordered) {
    acornWalkStmt(stmt, source, lines, 0, state);
    if (lines.length >= maxLines) break;
  }
  return lines.join('\n');
}

// ---------- TypeScript Compiler AST Walker ----------

function tsNodeText(node, sf, maxLen = 110) {
  if (!node) return '';
  return compactText(node.getText(sf), maxLen);
}

function tsWalkStmt(node, sf, lines, indent, state) {
  if (!node || lines.length >= state.maxLines) return;
  const pad = '  '.repeat(indent);
  const push = (text) => {
    if (lines.length < state.maxLines) lines.push(pad + text);
  };
  const K = ts.SyntaxKind;

  switch (node.kind) {
    case K.Block:
      for (const s of node.statements) tsWalkStmt(s, sf, lines, indent, state);
      break;
    case K.ImportDeclaration:
    case K.InterfaceDeclaration:
    case K.TypeAliasDeclaration:
    case K.EmptyStatement:
      break;
    case K.FunctionDeclaration: {
      const name = node.name ? node.name.getText(sf) : '<anonymous>';
      const params = (node.parameters || []).map(p => tsNodeText(p.name, sf, 30)).join(', ');
      const isAsync = node.modifiers?.some(m => m.kind === K.AsyncKeyword);
      push(`${isAsync ? 'ASYNC PROCEDURE' : 'PROCEDURE'} ${name}(${params}):`);
      if (node.body) tsWalkStmt(node.body, sf, lines, indent + 1, state);
      break;
    }
    case K.ClassDeclaration: {
      const name = node.name ? node.name.getText(sf) : '<anonymous>';
      push(`CLASS ${name}:`);
      for (const m of node.members || []) {
        if (m.kind === K.MethodDeclaration || m.kind === K.Constructor) {
          const mName = m.kind === K.Constructor ? 'constructor' : tsNodeText(m.name, sf, 40);
          const params = (m.parameters || []).map(p => tsNodeText(p.name, sf, 30)).join(', ');
          const isAsync = m.modifiers?.some(mod => mod.kind === K.AsyncKeyword);
          if (lines.length < state.maxLines) lines.push('  '.repeat(indent + 1) + `${isAsync ? 'ASYNC METHOD' : 'METHOD'} ${mName}(${params}):`);
          if (m.body) tsWalkStmt(m.body, sf, lines, indent + 2, state);
        }
      }
      break;
    }
    case K.VariableStatement: {
      for (const decl of node.declarationList.declarations) {
        const lhs = tsNodeText(decl.name, sf, 50);
        if (!decl.initializer) {
          push(`SET ${lhs} = undefined`);
        } else if (decl.initializer.kind === K.ArrowFunction || decl.initializer.kind === K.FunctionExpression) {
          const params = (decl.initializer.parameters || []).map(p => tsNodeText(p.name, sf, 30)).join(', ');
          const isAsync = decl.initializer.modifiers?.some(m => m.kind === K.AsyncKeyword);
          push(`${isAsync ? 'ASYNC PROCEDURE' : 'PROCEDURE'} ${lhs}(${params}):`);
          if (decl.initializer.body.kind === K.Block) {
            tsWalkStmt(decl.initializer.body, sf, lines, indent + 1, state);
          } else {
            if (lines.length < state.maxLines) lines.push('  '.repeat(indent + 1) + `RETURN ${tsNodeText(decl.initializer.body, sf)}`);
          }
        } else {
          const rhs = tsNodeText(decl.initializer, sf);
          const unwrapped = decl.initializer.kind === K.AwaitExpression ? decl.initializer.expression : decl.initializer;
          const isCall = unwrapped.kind === K.CallExpression &&
            (isSideEffectCall(tsNodeText(unwrapped.expression, sf, 60)) || state.declaredTools.has(tsNodeText(unwrapped.expression, sf, 60)));
          push(isCall ? `SET ${lhs} = CALL ${rhs}` : `SET ${lhs} = ${rhs}`);
        }
      }
      break;
    }
    case K.ExpressionStatement: {
      const expr = node.expression;
      const raw = tsNodeText(expr, sf);
      if (raw === "'use strict'" || raw === '"use strict"') break;
      const unwrapped = expr.kind === K.AwaitExpression ? expr.expression : expr;
      if (unwrapped.kind === K.CallExpression) {
        const callee = tsNodeText(unwrapped.expression, sf, 60);
        if (isSideEffectCall(callee) || state.declaredTools.has(callee)) {
          push(`CALL ${raw}`);
          break;
        }
      }
      if (expr.kind === K.BinaryExpression && expr.operatorToken.kind >= K.FirstAssignment && expr.operatorToken.kind <= K.LastAssignment) {
        push(`UPDATE ${raw}`);
      } else {
        push(`DO ${raw}`);
      }
      break;
    }
    case K.IfStatement: {
      push(`IF ${tsNodeText(node.expression, sf)}:`);
      tsWalkStmt(node.thenStatement, sf, lines, indent + 1, state);
      let alt = node.elseStatement;
      while (alt) {
        if (alt.kind === K.IfStatement) {
          push(`ELIF ${tsNodeText(alt.expression, sf)}:`);
          tsWalkStmt(alt.thenStatement, sf, lines, indent + 1, state);
          alt = alt.elseStatement;
        } else {
          push('ELSE:');
          tsWalkStmt(alt, sf, lines, indent + 1, state);
          alt = null;
        }
      }
      break;
    }
    case K.ForStatement: {
      const init = node.initializer ? tsNodeText(node.initializer, sf, 50) : '';
      const cond = node.condition ? tsNodeText(node.condition, sf, 50) : 'true';
      const incr = node.incrementor ? tsNodeText(node.incrementor, sf, 40) : '';
      push(`FOR (${init}; ${cond}; ${incr}):`);
      tsWalkStmt(node.statement, sf, lines, indent + 1, state);
      break;
    }
    case K.ForOfStatement:
    case K.ForInStatement: {
      const kw = node.kind === K.ForOfStatement ? 'IN' : 'KEYS OF';
      const left = tsNodeText(node.initializer, sf, 40).replace(/^(?:const|let|var)\s+/, '');
      push(`FOR ${left} ${kw} ${tsNodeText(node.expression, sf, 60)}:`);
      tsWalkStmt(node.statement, sf, lines, indent + 1, state);
      break;
    }
    case K.WhileStatement:
      push(`WHILE ${tsNodeText(node.expression, sf)}:`);
      tsWalkStmt(node.statement, sf, lines, indent + 1, state);
      break;
    case K.DoStatement:
      push('REPEAT:');
      tsWalkStmt(node.statement, sf, lines, indent + 1, state);
      push(`UNTIL NOT (${tsNodeText(node.expression, sf)})`);
      break;
    case K.SwitchStatement:
      push(`SWITCH ${tsNodeText(node.expression, sf)}:`);
      for (const clause of node.caseBlock.clauses) {
        if (lines.length >= state.maxLines) break;
        lines.push('  '.repeat(indent + 1) + (clause.kind === K.CaseClause ? `CASE ${tsNodeText(clause.expression, sf)}:` : 'DEFAULT:'));
        for (const s of clause.statements) tsWalkStmt(s, sf, lines, indent + 2, state);
      }
      break;
    case K.TryStatement:
      push('TRY:');
      tsWalkStmt(node.tryBlock, sf, lines, indent + 1, state);
      if (node.catchClause) {
        const v = node.catchClause.variableDeclaration ? ` ${tsNodeText(node.catchClause.variableDeclaration.name, sf, 30)}` : '';
        push(`CATCH${v}:`);
        tsWalkStmt(node.catchClause.block, sf, lines, indent + 1, state);
      }
      if (node.finallyBlock) {
        push('FINALLY:');
        tsWalkStmt(node.finallyBlock, sf, lines, indent + 1, state);
      }
      break;
    case K.ReturnStatement:
      push(node.expression ? `RETURN ${tsNodeText(node.expression, sf)}` : 'RETURN');
      break;
    case K.ThrowStatement:
      push(`THROW ${tsNodeText(node.expression, sf)}`);
      break;
    case K.BreakStatement:
      push('BREAK');
      break;
    case K.ContinueStatement:
      push('CONTINUE');
      break;
    default:
      push(tsNodeText(node, sf, 100));
  }
}

function tryTsPseudocode(source, language, entry, declaredTools, maxLines) {
  if (!ts) return null;
  const scriptKind = language === 'tsx' ? ts.ScriptKind.TSX
    : (language === 'ts' || language === 'typescript') ? ts.ScriptKind.TS
    : language === 'jsx' ? ts.ScriptKind.JSX
    : ts.ScriptKind.JS;
  const sf = ts.createSourceFile('module.' + (scriptKind === ts.ScriptKind.TS ? 'ts' : 'js'), source, ts.ScriptTarget.Latest, true, scriptKind);
  const state = {maxLines, declaredTools: new Set(declaredTools || [])};
  const stmts = Array.from(sf.statements || []);
  const ordered = [];
  if (entry) {
    const entryStmt = stmts.find(s =>
      (s.kind === ts.SyntaxKind.FunctionDeclaration && s.name?.getText(sf) === entry) ||
      (s.kind === ts.SyntaxKind.VariableStatement && s.declarationList.declarations.some(d => d.name.getText(sf) === entry))
    );
    if (entryStmt) ordered.push(entryStmt);
  }
  for (const s of stmts) {
    if (!ordered.includes(s)) ordered.push(s);
  }
  const lines = [];
  for (const s of ordered) {
    tsWalkStmt(s, sf, lines, 0, state);
    if (lines.length >= maxLines) break;
  }
  return lines.join('\n');
}

function translateOne(req) {
  const source = String(req.source ?? '');
  const language = String(req.language ?? 'js').toLowerCase();
  const entry = req.entry ? String(req.entry) : null;
  const declaredTools = Array.isArray(req.declaredTools) ? req.declaredTools : [];
  const maxChars = Number(req.maxChars) > 0 ? Number(req.maxChars) : 3500;
  const maxLines = Math.max(24, Math.min(200, Math.floor(maxChars / 28)));

  let pseudocode = null;
  let parser = 'none';
  if (language === 'js' || language === 'javascript') {
    pseudocode = tryAcornPseudocode(source, entry, declaredTools, maxLines);
    if (pseudocode) parser = 'acorn';
  }
  if (!pseudocode) {
    pseudocode = tryTsPseudocode(source, language, entry, declaredTools, maxLines);
    if (pseudocode) parser = 'typescript';
  }
  if (!pseudocode) {
    pseudocode = '';
  }
  if (pseudocode.length > maxChars) {
    const keep = maxChars - 24;
    pseudocode = pseudocode.slice(0, keep).trimEnd() + '\n... (plan truncated)';
  }
  return {ok: Boolean(pseudocode), parser, pseudocode};
}

async function main() {
  const batch = process.argv.includes('--batch');
  if (batch) {
    const rl = createInterface({input: process.stdin, crlfDelay: Infinity});
    for await (const line of rl) {
      if (!line.trim()) continue;
      try {
        const req = JSON.parse(line);
        process.stdout.write(JSON.stringify(translateOne(req)) + '\n');
      } catch (err) {
        process.stdout.write(JSON.stringify({ok: false, error: String(err), pseudocode: ''}) + '\n');
      }
    }
    return;
  }
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  const raw = Buffer.concat(chunks).toString('utf8');
  const req = raw.trim() ? JSON.parse(raw) : {};
  process.stdout.write(JSON.stringify(translateOne(req)) + '\n');
}

main().catch(err => {
  process.stderr.write(String(err) + '\n');
  process.exit(1);
});
