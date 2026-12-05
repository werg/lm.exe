#include <stdio.h>
#include "cint.h"

#ifdef RESIDUAL
extern Value evalProg_res(Actual *);
#else
extern Value evalProg(char *, Actual *);
#endif

int main(int argc, char **argv) {
    Actual first, second;
    int parsed;
    first.next = &second;
    second.next = NULL;
    while ((parsed = scanf("%d %d", &first.value, &second.value)) == 2) {
#ifdef RESIDUAL
        printf("%d\n", evalProg_res(&first));
#else
        if (argc != 2) return 1;
        printf("%d\n", evalProg(argv[1], &first));
#endif
    }
    return parsed == EOF ? 0 : 1;
}
