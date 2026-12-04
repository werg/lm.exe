local teal = require("teal")
local compiler = teal.compiler()
local handle = assert(compiler:open(arg[1]))
local tokens, lexer_errors = handle:lex()
local tree, syntax_errors = tokens:parse()
local parse_count = #(syntax_errors or {})
local lexer_count = #(lexer_errors or {})
if parse_count + lexer_count > 0 then
    local count = parse_count > 0 and parse_count or lexer_count
    io.stderr:write(tostring(count), " syntax error(s)\n")
    os.exit(1)
end
local module, type_errors = tree:check()
if #(type_errors or {}) > 0 then
    io.stderr:write(tostring(#type_errors), " type error(s)\n")
    os.exit(1)
end
local chunk = assert(load(assert(module:gen()), "@" .. arg[1]))
chunk()
