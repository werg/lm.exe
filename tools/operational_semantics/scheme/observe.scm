;; Direct and projected MP runs share the upstream ADT definitions. The host
;; writes the observations immediately so mutable cells cannot alter old rows.
(define trace-port #f)
(define store 'uninitialized)

(define (trace-event event)
  (if trace-port
      (begin (write event trace-port) (newline trace-port))
      #f))

(define variant (vector-ref arguments 3))
(define interpreted? (equal? variant "interpret"))
(define queries (call-with-input-file "queries.scm" read))

(if interpreted?
    (loads "MP-int.sim")
    (loads (string-append variant "-target.sim")))

(define program (if interpreted? (file->item "power.MP") #f))
(define native-run (if interpreted? (_sim-get-top-level-value 'run) #f))
(define runtime (if interpreted? (lambda (values) (native-run program values)) compiled-entry))
(check "residual dynamic arity" 1 (procedure-arity runtime))

(call-with-output-file "events.scm"
  (lambda (port)
    (set! trace-port port)
    (for-each
     (lambda (query)
       (set! store 'uninitialized)
       (trace-event (list 'begin-case (car query)))
       (let ((result (runtime (cadr query))))
         (trace-event (list 'finish result store))))
     queries)
    (set! trace-port #f)))
