$LOAD_PATH.unshift(File.join(__dir__, 'lib'))
require 'mustache'
require 'json'
require 'fileutils'

JSON.parse(STDIN.read).each do |job|
  renderer = Mustache.new
  partials = job['partials'].transform_values { |p| File.read(p) }
  renderer.define_singleton_method(:partial) { |name| partials.fetch(name.to_s, '') }
  result = renderer.render(File.read(job.fetch('template')), JSON.parse(File.read(job.fetch('context'))))
  FileUtils.mkdir_p(File.dirname(job.fetch('output')))
  File.write(job.fetch('output'), result)
end
