#lang racket/base
(require json racket/list)
(define (forms path)
  (call-with-input-file path
    (lambda (port)
      (let read-rest ()
        (define form (read port))
        (if (eof-object? form) '() (cons form (read-rest)))))))
(define (external value)
  (cond [(symbol? value) (symbol->string value)]
        [(list? value) (map external value)]
        [(or (boolean? value) (exact-integer? value)) value]
        [else (error 'cases "value outside symbol/list/integer/Boolean ABI")]))
(define args (current-command-line-arguments))
(define groups (filter (lambda (form) (and (pair? form) (eq? (car form) 'test-program)))
                       (forms (vector-ref args 0))))
(define tests
  (if (equal? (vector-ref args 1) "programs/append.scm")
      (for/list ([test (in-list
                       (cadr (caddr (findf (lambda (form) (equal? (cadr form) "programs/kmp.scm")) groups))))])
        (define args (cdadr test))
        (list (apply append args) (cons 'append args)))
      (for/first ([form groups] #:when (equal? (cadr form) (vector-ref args 1)))
        (cadr (caddr form)))))
(unless (and tests (pair? tests)) (error 'cases "missing upstream tests"))
(define calls (map cadr tests))
(define entry (caar calls))
(unless (andmap (lambda (call) (eq? entry (car call))) calls) (error 'cases "mixed entry points"))
(call-with-output-file "entry.scm" #:exists 'truncate (lambda (out) (write entry out)))
(call-with-output-file "inputs.scm" #:exists 'truncate (lambda (out) (write (map cdr calls) out)))
(write-json (for/list ([test tests]) (hasheq 'args (external (cdadr test)) 'expected (external (car test)))))
