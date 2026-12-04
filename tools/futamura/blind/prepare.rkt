#lang racket/base

;; Extract only the kernel definitions. Run their original syntax for the independent oracle.
(define args (current-command-line-arguments))
(define names (map string->symbol (vector->list args)))
(define definitions
  (call-with-input-file "upstream.scm"
    (lambda (port)
      (let loop ([form (read port)])
        (cond [(eof-object? form) '()]
              [(and (pair? form) (eq? (car form) 'define)
                    (pair? (cadr form)) (memq (caadr form) names))
               (cons form (loop (read port)))]
              [else (loop (read port))])))))
(unless (equal? (map caadr definitions) names)
  (error 'prepare "unexpected definition set"))
(define (lower expression)
  (cond
    [(not (pair? expression)) expression]
    [(eq? (car expression) 'quote) expression]
    [else
     (case (car expression)
       [(cond)
        (let loop ([clauses (cdr expression)])
          (if (equal? (caar clauses) 'else)
              (lower (cadar clauses))
              (list 'if (lower (caar clauses))
                    (lower (cadar clauses)) (loop (cdr clauses)))))]
       ;; Both operands in these upstream kernels always have Boolean type.
       [(and) (list 'if (lower (cadr expression)) (lower (caddr expression)) #f)]
       [(or) (list 'if (lower (cadr expression)) #t (lower (caddr expression)))]
       [else (map lower expression)])]))
(define (save path forms)
  (call-with-output-file path
    (lambda (port)
      (for ([form (in-list forms)])
        (write form port)
        (newline port)))))
(save "native.scm" definitions)
(save "program.scm"
      (for/list ([form (in-list definitions)])
        (list 'define (cadr form) (lower (caddr form)))))
