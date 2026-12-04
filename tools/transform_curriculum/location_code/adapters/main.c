#define _GNU_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "lib/olc.h"

int main(void) {
    char *line = NULL;
    size_t capacity = 0;
    while (getline(&line, &capacity, stdin) >= 0) {
        line[strcspn(line, "\n")] = '\0';
        char *fields = line;
        char *op = strsep(&fields, "\t"), *a = strsep(&fields, "\t");
        if (!a) return 2;
        size_t n = strlen(a);
        if (!strcmp(op, "validity")) {
            printf("%d\t%d\t%d\n", !!OLC_IsValid(a, n), !!OLC_IsShort(a, n), !!OLC_IsFull(a, n));
        } else if (!strcmp(op, "decode")) {
            OLC_CodeArea area;
            OLC_Decode(a, n, &area);
            printf("%zu\t%lld\t%lld\t%lld\t%lld\n", area.len, llround(area.lo.lat * 25000000),
                   llround(area.lo.lon * 8192000), llround(area.hi.lat * 25000000), llround(area.hi.lon * 8192000));
        } else {
            char *b = strsep(&fields, "\t"), *c = strsep(&fields, "\t");
            if (!b || !c) return 2;
            char output[64] = {0};
            if (!strcmp(op, "encode")) {
                OLC_LatLon location = {atof(a), atof(b)};
                OLC_Encode(&location, atoi(c), output, sizeof(output));
            } else {
                OLC_LatLon location = {atof(b), atof(c)};
                if (!strcmp(op, "shorten")) OLC_Shorten(a, n, &location, output, sizeof(output));
                else if (!strcmp(op, "recover")) OLC_RecoverNearest(a, n, &location, output, sizeof(output));
                else return 2;
            }
            puts(output);
        }
    }
    free(line);
    return ferror(stdin) ? 1 : 0;
}
