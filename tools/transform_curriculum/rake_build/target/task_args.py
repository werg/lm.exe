"""Rake task arguments with prerequisite scopes and positional extras."""


class TaskArguments:
    def __init__(self, names, values, parent=None):
        self.parent = parent
        self.named = {name: value for name, value in zip(names, values) if value is not None and value != ""}
        self.extras = values[len(names):]

    def get(self, name):
        if name in self.named:
            return self.named[name]
        if self.parent is not None:
            return self.parent.get(name)
        return None

    def scope(self, names):
        return TaskArguments(names, [self.get(name) for name in names] + self.extras, self)
