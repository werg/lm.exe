/* Translation of ThomasDickey/mawk-snapshots examples/eatc.awk.
 * See the accompanying upstream COPYING. */
#include <stdio.h>

int main(void) {
    int c = getchar();
    int on_line = 0;
    while (c != EOF) {
        on_line = c != '\n';
        if (c != '/') {
            putchar(c);
            c = getchar();
            continue;
        }
        c = getchar();
        if (c != '*') {
            putchar('/');
            continue;
        }
        putchar(' ');
        int previous = 0;
        while ((c = getchar()) != EOF && !(previous == '*' && c == '/'))
            previous = c;
        if (c == EOF) {
            fputs("unterminated comment\n", stderr);
            return 1;
        }
        c = getchar();
    }
    if (on_line) putchar('\n');
    return ferror(stdin) || ferror(stdout);
}
