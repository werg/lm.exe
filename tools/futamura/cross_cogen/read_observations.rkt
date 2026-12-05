#lang racket/base
(require json)
(define (external value)
  (cond [(symbol? value) (symbol->string value)]
        [(list? value) (map external value)]
        [(or (boolean? value) (exact-integer? value)) value]
        [else (error 'observations "value outside symbol/list/integer/Boolean ABI")]))
(call-with-input-file (vector-ref (current-command-line-arguments) 0)
  (lambda (port)
    (write-json
     (let loop ()
       (define value (read port))
       (if (eof-object? value) '() (cons (external value) (loop)))))))
