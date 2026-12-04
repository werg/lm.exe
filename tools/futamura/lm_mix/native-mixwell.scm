(loads "mw-int.sim")
(let* ((program (file->list "app.mw"))
       (inputs (read))
       (interpret (_sim-get-top-level-value 'run-mixwell)))
  (call-with-output-file "results.scm"
    (lambda (port)
      (write (map (lambda (args) (interpret program args)) inputs) port)
      (newline port))))
