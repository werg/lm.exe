;; Racket R5RS host bindings for the unmodified upstream Similix system.
(#%require (only racket/base current-command-line-arguments delete-file
                      error file-exists? flush-output format procedure-arity))

(define arguments (current-command-line-arguments))
(define stage (string->symbol (vector-ref arguments 1)))
(define **Similix-path** (vector-ref arguments 0))
(define **Similix-source-suffix** ".scm")
(define **Similix-compiled-suffix** ".scm")
(define **Similix-compiled-sim-suffix** ".sim")

(define (_sim-flush-output-port) (flush-output))
(define (_sim-remove-file file)
  (if (file-exists? file) (delete-file file)))
(define _sim-pretty-print write)
(define (_sim-ntimes thunk count)
  (do ((i 1 (+ i 1))) ((>= i count) (thunk)) (thunk)))
(define (_sim-error who message . values)
  (error who "~a" (apply format message values)))
(define (append! head tail) (_sim-append! head tail))

(define (_sim-specialize . args)
  (error 'verification "artifact called the generic specializer"))

;; The upstream loader asks for spec.sim unconditionally. Only direct
;; specialization stages may load it. No stage may load the bundled cogen.
(define host-load load)
(define (load filename)
  (cond ((equal? filename (string-append **Similix-path** "cogen.sim"))
         (error 'verification "artifact requested the bundled compiler generator"))
        ((and (equal? filename (string-append **Similix-path** "spec.sim"))
              (not (memq stage '(generate-cogen direct-target direct-compiler))))
         'unused-specializer)
        (else (host-load filename))))

(load (string-append **Similix-path** "loadsysf.scm"))

(define (check description expected actual)
  (if (not (equal? expected actual))
      (error 'verification "~a: expected ~s, got ~s" description expected actual)))

(if (eq? stage 'generate-cogen)
    (begin
      (preprocess! '_sim-specialize '(s d s d)
                   (string-append **Similix-path** "spec.sim"))
      (let ((specializer (preprocessed-program)))
        (similix (list '_sim-specialize '*** (cadr specializer) '***)
                 specializer 'generated-cogen "cogen-derived.sim")))
    (load (vector-ref arguments 2)))
