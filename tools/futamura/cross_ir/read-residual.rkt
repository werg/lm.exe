#lang racket/base
(require json)
;; Read datums only. Reader extensions, graph notation and dotted pairs are outside the subset.
(define (encode datum depth)
  (when (> depth 200) (error 'residual "datum depth exceeds the bound"))
  (cond [(symbol? datum) (hasheq 'symbol (symbol->string datum))]
        [(exact-integer? datum)
         (unless (< (abs datum) (expt 2 53)) (error 'residual "unsafe integer"))
         datum]
        [(boolean? datum) datum]
        [(string? datum) (hasheq 'string datum)]
        [(list? datum) (map (lambda (item) (encode item (add1 depth))) datum)]
        [else (error 'residual "unsupported reader datum")]))
(parameterize ([read-accept-reader #f]
               [read-accept-lang #f]
               [read-accept-graph #f]
               [read-accept-compiled #f])
  (let collect ([forms '()])
    (define datum (read))
    (cond [(eof-object? datum) (write-json (reverse forms))]
          [(>= (length forms) 200) (error 'residual "too many top-level forms")]
          [else (collect (cons (encode datum 0) forms))])))
