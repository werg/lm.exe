import {readFileSync} from "node:fs";
import {parse} from "acorn";

const request = JSON.parse(readFileSync(0, "utf8"));
for (const name of Object.keys(request.slots)) {
  const source = request.fragments[name];
  if (typeof source !== "string" || Buffer.byteLength(source) > 16000) {
    throw new Error(`Invalid fragment size for ${name}`);
  }
  const statements = parse(`(${source})`, {ecmaVersion: 2022}).body;
  const fn = statements[0]?.expression;
  if (statements.length !== 1 || statements[0].type !== "ExpressionStatement" ||
      fn?.type !== "FunctionExpression" || fn.async || fn.generator ||
      fn.params.some(parameter => parameter.type !== "Identifier")) {
    throw new Error(`Expected one synchronous function expression for ${name}`);
  }
}
