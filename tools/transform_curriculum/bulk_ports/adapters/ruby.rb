require 'json'
STDIN.set_encoding('UTF-8')

if ARGV[0] == 'patch'
  require_relative 'hana'
  apply = ->(request) { Hana::Patch.new(request.fetch('patch')).apply(request.fetch('doc')) }
elsif ARGV[0] == 'csv'
  require_relative 'csv'
  apply = ->(text) { CSV.parse(text, headers: true).map(&:to_h) }
else
  raise 'unknown fixture family'
end

puts JSON.generate(JSON.parse(STDIN.read).map do |request|
  begin
    {'ok' => true, 'value' => apply.call(request)}
  rescue StandardError => error
    {'ok' => false, 'error' => error.class.to_s}
  end
end)
