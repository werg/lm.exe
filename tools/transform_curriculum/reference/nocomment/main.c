/* Translation of ThomasDickey/mawk-snapshots examples/nocomment.awk.
 * See the accompanying upstream COPYING. */
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    size_t size = 0, capacity = 8192;
    unsigned char *data = malloc(capacity);
    if (!data) return 1;
    int c;
    while ((c = getchar()) != EOF) {
        if (size == capacity) {
            if (capacity > (size_t)-1 / 2) { free(data); return 1; }
            capacity *= 2;
            unsigned char *larger = realloc(data, capacity);
            if (!larger) { free(data); return 1; }
            data = larger;
        }
        data[size++] = (unsigned char)c;
    }
    for (size_t i = 0; i < size;) {
        if (i + 1 < size && data[i] == '/' && data[i+1] == '*') {
            size_t j = i + 2;
            while (j + 1 < size && !(data[j] == '*' && data[j+1] == '/')) ++j;
            if (j + 1 >= size) {
                fwrite(data + i, 1, size - i, stdout);
                break;
            }
            i = j + 2;
            if (i < size) putchar(' ');
        } else {
            putchar(data[i++]);
        }
    }
    free(data);
    return ferror(stdin) || ferror(stdout);
}
