;; Upstream program entry points and dynamic test inputs. Each stage runs in a
;; fresh Scheme process and writes its artifact to the current working directory.
(define subject (string->symbol (vector-ref arguments 3)))
(define store-sentinel '((untouched) (during-specialization)))
(define store store-sentinel)

(define interpreter
  (case subject
    ((mixwell) "mw-int.sim")
    ((combinators) "com-int.sim")
    ((mp) "MP-int.sim")))
(define goal
  (case subject
    ((mixwell) 'run-mixwell)
    ((combinators) '_P)
    ((mp) 'run)))
(define binding-times
  (case subject
    ((mixwell mp) '(s d))
    ((combinators) '(s s d))))

(define (read-source)
  (case subject
    ((mixwell) (list (file->list "app.mw") '***))
    ((combinators) (load "com-defs.sim") (list (com-parse "evens.com") 'goal '***))
    ((mp) (list (file->item "power.MP") '***))))

(define (check-effects)
  (if (eq? subject 'mp)
      (begin
        (check "MP store identity at generation time" #t (eq? store-sentinel store))
        (check "MP store value at generation time" '((untouched) (during-specialization)) store))))

(define (prepare-interpreter)
  (preprocess! goal binding-times interpreter)
  (cadr (preprocessed-program)))

(define (dynamic-inputs)
  (case subject
    ((mixwell) '((() ()) (() (1 2)) ((a b) ()) ((1 2 3) (4 5 6 7))))
    ((combinators) '(0 1 4 20))
    ((mp) '((() ()) ((a) (b)) ((a b) (c d)) ((a b c d) (e f g h))))))

(define (observe procedure input)
  (set! store 'uninitialized)
  (let ((value (procedure input)))
    (if (eq? subject 'mp)
        (list value store)
        value)))

(case stage
  ((interpret)
   (loads interpreter)
   (let ((static (reverse (cdr (reverse (read-source)))))
         (interpret-procedure (_sim-get-top-level-value goal)))
     (writel (map (lambda (dynamic)
                    (observe (lambda (input) (apply interpret-procedure
                                                    (append static (list input))))
                             dynamic))
                  (dynamic-inputs))
             "interpreted.scm")))
  ((direct-target)
   (similix goal (read-source) interpreter 'compiled-entry "f1-target.sim")
   (check-effects))
  ((direct-compiler)
   (let ((annotated-interpreter (prepare-interpreter)))
     (similix '_sim-specialize
              (list goal '*** annotated-interpreter '***)
              (string-append **Similix-path** "spec.sim")
              'generated-compiler "f2-compiler.sim"))
   (check-effects))
  ((derived-compiler)
   (let ((annotated-interpreter (prepare-interpreter)))
     (load "../cogen-derived.sim")
     (writel (generated-cogen (list goal '*** annotated-interpreter '***)
                              'generated-compiler)
             "f3-compiler.sim"))
   (check-effects))
  ((compile-f2 compile-f3)
   (let ((compiler (if (eq? stage 'compile-f2) "f2-compiler.sim" "f3-compiler.sim"))
         (target (if (eq? stage 'compile-f2) "f2-target.sim" "f3-target.sim")))
     (comp 'generated-compiler compiler (read-source) 'compiled-entry target))
   (check-effects))
  ((run-f1 run-f2 run-f3 observe-f1)
   (let ((target (case stage
                   ((run-f1 observe-f1) "f1-target.sim")
                   ((run-f2) "f2-target.sim")
                   ((run-f3) "f3-target.sim"))))
     (loads target)
     (check "residual accepts only the dynamic argument" 1 (procedure-arity compiled-entry))
     (check-effects)
     (let ((observed (map (lambda (input) (observe compiled-entry input))
                          (dynamic-inputs))))
       (if (not (eq? stage 'observe-f1))
           (check "run results" (file->list "interpreted.scm") observed))
       (writel observed (string-append (symbol->string stage) "-results.scm")))))
  (else (error 'verification "unknown stage ~a" stage)))
