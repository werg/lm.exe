# frozen_string_literal: true

# Same-runtime adapter for the Rake regression Rakefiles' subprocess actions.
file, operation, *operands = ARGV
case operation
when "concat"
  prefix = operands[0].empty? ? "" : File.binread(operands[0])
  File.binwrite(file, prefix + operands[1].b)
when "copy"
  File.binwrite(file, File.binread(operands[0]))
when "exit"
  warn operands[1] unless operands[1].empty?
  exit Integer(operands[0])
end
