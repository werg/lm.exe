/* Benchmark the recovered native interpreter with a pre-parsed FCL program. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "util.h"
#include "fcl.h"

extern void parse_program(program **, varlist **, int *, char *);

static void clear_store(void)
{
    while (env_keys != NULL) {
        key *next_key = env_keys->next;
        value *next_value = env_values->next;
        free(env_keys->id);
        free(env_keys);
        free(env_values);
        env_keys = next_key;
        env_values = next_value;
    }
}

static uint64_t cpu_ns(void)
{
    struct timespec time;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0)
        exit(1);
    return (uint64_t)time.tv_sec * 1000000000 + time.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc < 4)
        return 2;
    int repetitions = atoi(argv[2]);
    int queries = atoi(argv[3]);
    if (repetitions <= 0 || queries <= 0)
        return 2;

    varlist *arguments;
    int arity;
    parse_program(&pgm, &arguments, &arity, argv[1]);
    if ((argc - 4) % queries != 0 || (argc - 4) / queries != arity)
        return 2;
    basic_block *entry = find_basic_block(pgm->entry_label);
    if (entry == NULL)
        return 2;

    int *values = calloc(argc - 4 + 1, sizeof(*values));
    if (values == NULL)
        return 1;
    for (int i = 4; i < argc; i++)
        values[i - 4] = atoi(argv[i]);

    long long checksum = 0;
    uint64_t start = cpu_ns();
    for (int i = 0; i < repetitions; i++) {
        for (int j = 0; j < queries; j++) {
            checksum += eval_entry_block(entry, arguments, arity, values + j * arity);
            clear_store();
        }
    }
    uint64_t elapsed = cpu_ns() - start;
    printf("%llu %lld\n", (unsigned long long)elapsed, checksum);
    free(values);
    return 0;
}
