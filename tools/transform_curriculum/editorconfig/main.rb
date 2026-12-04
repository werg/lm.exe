require "json"
$LOAD_PATH.unshift(File.join(__dir__, "lib"))
require "editor_config"

paths = JSON.parse(STDIN.read)
puts JSON.generate(paths.map { |path| EditorConfig.preprocess(EditorConfig.load_file(File.expand_path(path))) })
