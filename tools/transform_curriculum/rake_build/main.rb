# frozen_string_literal: true

$LOAD_PATH.unshift(File.expand_path("lib", __dir__))
require "rake"
require "json"
require "open3"

CLASSES = { "task" => Rake::Task, "file" => Rake::FileTask, "create" => Rake::FileCreationTask }.freeze

class Workload
  def initialize
    @events = []
    @actions = Hash.new(0)
  end

  def action(task, args, spec)
    event = { "task" => task.name, "args" => args.to_hash, "extras" => args.extras }
    @events << event
    case spec.fetch("op", "record")
    when "mkdir"
      FileUtils.mkdir_p(task.name)
    when "fail_once"
      @actions[task.name] += 1
      raise spec.fetch("message") if @actions[task.name] == 1
    when "process"
      helper = spec["script"] ? spec.fetch("script") + ".rb" : File.join(__dir__, "worker.rb")
      child_env = spec.fetch("env", {})
      stdout, stderr, status = Open3.capture3(child_env, RbConfig.ruby, helper, task.name, *spec.fetch("argv", []))
      event["process"] = { "stdout" => stdout, "stderr" => stderr, "exit" => status.exitstatus }
      raise "Command failed with status #{status.exitstatus}" unless status.success?
    end
  end

  def define(item)
    args = item.fetch("args", [])
    deps = item.fetch("deps", [])
    options = { args => deps, order_only: item.fetch("order", []) }
    type = CLASSES.fetch(item.fetch("type", "task"))
    body = item["action"]
    callback = ->(task, task_args, **_keywords) { action(task, task_args, body) } if body
    type.define_task(item.fetch("name"), options, &callback)
  end

  def run(request)
    Rake.application = Rake::Application.new
    request.fetch("tasks").each { |item| define(item) }
    request.fetch("steps").map do |step|
      opts = Rake.application.options
      opts.dryrun = step.fetch("dryrun", false)
      opts.build_all = step.fetch("build_all", false)
      step.fetch("mtimes", {}).each { |path, epoch| File.utime(epoch, epoch, path) }
      @events = []
      result = case step.fetch("op", "invoke")
               when "invoke"
                 task = Rake::Task[step.fetch("task")]
                 begin
                   task.invoke(*step.fetch("args", []))
                   nil
                 rescue RuntimeError => e
                   e.message
                 end
               when "reenable"
                 Rake::Task[step.fetch("task")].reenable
                 nil
               when "needed"
                 Rake::Task[step.fetch("task")].needed?
               end
      { "events" => @events, "result" => result }
    end
  end
end

puts JSON.generate(Workload.new.run(JSON.parse(STDIN.read)))
