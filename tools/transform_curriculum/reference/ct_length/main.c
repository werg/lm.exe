/* Translation of ThomasDickey/mawk-snapshots examples/ct_length.awk.
 * See the accompanying upstream COPYING. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    char *line = NULL;
    size_t capacity = 0;
    ssize_t size;
    while ((size = getline(&line, &capacity, stdin)) >= 0) {
        if (size && line[size - 1] == '\n') --size;
        const char *cursor = line, *end = line + size;
        while (end - cursor >= 6) {
            if (memcmp(cursor, "length", 6)) {
                putchar((unsigned char)*cursor++);
                continue;
            }
            fputs("length", stdout);
            cursor += 6;
            const char *next = cursor;
            while (next < end && (*next == ' ' || *next == '\t')) ++next;
            if (next < end && *next == '(') {
                fwrite(cursor, 1, next + 1 - cursor, stdout);
                cursor = next + 1;
            } else {
                fputs("($0)", stdout);
            }
        }
        fwrite(cursor, 1, end - cursor, stdout);
        putchar('\n');
    }
    free(line);
    return ferror(stdin) || ferror(stdout);
}
