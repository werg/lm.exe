(#%require (only racket/base current-command-line-arguments error procedure-arity))

;; Generated targets may declare the cogen primitive interface. The standard
;; Scheme runtime already implements all the primitives these kernels use.
(define (loadt path)
  (if (not (equal? path "extra.adt"))
      (error 'artifact "unexpected primitive interface")))

(define (observe kind entry)
  (let* ((inputs (read))
         (procedure
          (case kind
            ((native)
             (load "native.scm")
             (let ((kernel (eval entry (interaction-environment))))
               (lambda (args) (apply kernel args))))
            ((interpreted)
             (load "terp.scm")
             (let ((program
                    (call-with-input-file "program.scm"
                      (lambda (port)
                        (let loop ((form (read port)))
                          (if (eof-object? form)
                              '()
                              (cons form (loop (read port)))))))))
               (lambda (args) (run program entry args))))
            ((target)
             (load "subject.sim")
             (let ((target (eval 'compiled-entry (interaction-environment))))
               (if (not (equal? 1 (procedure-arity target)))
                   (error 'artifact "compiled-entry must accept a single dynamic argument list"))
               target)))))
    (write (map procedure inputs))
    (newline)))

(let ((argv (current-command-line-arguments)))
  (observe (string->symbol (vector-ref argv 0))
           (string->symbol (vector-ref argv 1))))
