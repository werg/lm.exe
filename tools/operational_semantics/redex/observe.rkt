#lang racket
(require json racket/sandbox racket/set (prefix-in native: rnrs/eval-6)
         redex/reduction-semantics
         (file "/suite/r6rs.rkt")
         (file "/suite/r6rs-tests.rkt")
         (only-in (file "/suite/test.rkt") evaluate))

(define suite-ns (module->namespace '(file "/suite/r6rs-tests.rkt")))
(define groups (eval 'the-sets suite-ns))
(define normalize (eval 'rewrite-actual suite-ns))
(define (repr term) (format "~s" term))
(define (flat? value) (or (exact-integer? value) (boolean? value)))
(define (flat-terminal? state)
  (match state [`(store () (values ,(? flat?) ...)) #t] [_ #f]))
(define (observe test)
  (define original (r6test-test test))
  (define authored (r6test-expected test))
  (unless (and (match original [`(store () ,_) #t] [_ #f])
               (pair? authored) (andmap flat-terminal? authored))
    (error 'scope "initial store or terminal outside scalar values profile"))
  (define observed (map normalize (evaluate reductions original #f)))
  (unless (set=? (list->set observed) (list->set authored))
    (error 'mismatch "Redex terminal states differ from upstream"))
  (define values-set
    (sort (remove-duplicates (map (lambda (s) (cdr (third s))) observed)) string<? #:key repr))
  (define guest (third original))
  (define impl
    (call-with-values
     (lambda () (native:eval guest (native:environment '(rnrs) '(rnrs mutable-pairs (6))))) list))
  (unless (and (andmap flat? impl) (member impl values-set))
    (error 'mismatch "Racket R6RS returned a value outside the reference outcomes"))
  (define (steps state)
    (sort (apply-reduction-relation/tag-with-names reductions state) string<? #:key repr))
  (define first-steps (steps original))
  (define names (sort (remove-duplicates (map car first-steps)) string<?))
  (define trace
    (let loop ([state original] [remaining 12] [seen (set)])
      (cond [(or (zero? remaining) (set-member? seen state)) '()]
            [else
             (define choices (steps state))
             (if (null? choices) '()
                 (match-let ([(list rule next) (first choices)])
                   (cons (hasheq 'rule rule 'after (repr next) 'choices (length choices))
                         (loop next (sub1 remaining) (set-add seen state)))))])))
  (hasheq 'guest (repr guest) 'native impl 'allowed_values values-set
          'first_rules names 'trace trace))

(match-define (list start size) (map string->number (vector->list (current-command-line-arguments))))
(define total 0)
(for* ([group groups] [test (second group)])
  (when (<= start total (+ start size -1))
    (define item
      (with-handlers ([exn:fail? (lambda (ex) (hasheq 'excluded (exn-message ex)))])
        (call-with-limits 3 224 (lambda () (observe test)))))
    (write-json (hash-set* item 'index total 'suite (first group)))
    (newline) (flush-output))
  (set! total (add1 total)))
(when (zero? size) (write-json (hasheq 'total total)) (newline))
