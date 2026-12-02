/*
 * tinker_det_shim.c — Zero-modification LD_PRELOAD determinism shim for lm.exe.
 *
 * Intercepts:
 *   - clock_gettime(clockid_t, struct timespec *)
 *   - gettimeofday(struct timeval *, void *)
 *   - time(time_t *)
 *   - getrandom(void *, size_t, unsigned int)
 *
 * Environment variables:
 *   TINKER_FAKE_EPOCH_MS  Base UTC epoch time in milliseconds (default: 1700000000000).
 *   TINKER_CLOCK_TICK_MS  Optional deterministic increment per clock call in ms (default: 0).
 *   TINKER_RNG_SEED       Deterministic seed string for ChaCha20 CSPRNG stream (default: "tinker-default-seed").
 *   TINKER_DET_LOG        Optional file path where chronological JSONL call logs are appended.
 */

#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/random.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t g_shim_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_initialized = 0;
static int64_t g_epoch_ms = 1700000000000LL;
static int64_t g_tick_ms = 0;
static uint64_t g_seq = 0;
static char g_log_path[4096] = {0};

/* ChaCha20 deterministic stream state */
static uint32_t g_chacha_key[8] = {0};
static uint32_t g_chacha_nonce[3] = {0x74696e6bU, 0x65726465U, 0x74736869U};
static uint32_t g_chacha_counter = 0;
static uint8_t g_chacha_buf[64] = {0};
static size_t g_chacha_pos = 64;

static __thread int t_in_shim = 0;

static uint32_t rotl32(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void chacha_qr(uint32_t *a, uint32_t *b, uint32_t *c, uint32_t *d) {
    *a += *b; *d ^= *a; *d = rotl32(*d, 16);
    *c += *d; *b ^= *c; *b = rotl32(*b, 12);
    *a += *b; *d ^= *a; *d = rotl32(*d, 8);
    *c += *d; *b ^= *c; *b = rotl32(*b, 7);
}

static void chacha20_block(uint8_t out[64]) {
    static const uint32_t constants[4] = {
        0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U
    };
    uint32_t state[16];
    uint32_t work[16];
    int i;

    for (i = 0; i < 4; ++i) state[i] = constants[i];
    for (i = 0; i < 8; ++i) state[4 + i] = g_chacha_key[i];
    state[12] = g_chacha_counter++;
    state[13] = g_chacha_nonce[0];
    state[14] = g_chacha_nonce[1];
    state[15] = g_chacha_nonce[2];

    memcpy(work, state, sizeof(state));
    for (i = 0; i < 10; ++i) {
        /* Column rounds */
        chacha_qr(&work[0], &work[4], &work[8], &work[12]);
        chacha_qr(&work[1], &work[5], &work[9], &work[13]);
        chacha_qr(&work[2], &work[6], &work[10], &work[14]);
        chacha_qr(&work[3], &work[7], &work[11], &work[15]);
        /* Diagonal rounds */
        chacha_qr(&work[0], &work[5], &work[10], &work[15]);
        chacha_qr(&work[1], &work[6], &work[11], &work[12]);
        chacha_qr(&work[2], &work[7], &work[8], &work[13]);
        chacha_qr(&work[3], &work[4], &work[9], &work[14]);
    }
    for (i = 0; i < 16; ++i) {
        uint32_t v = work[i] + state[i];
        out[4 * i + 0] = (uint8_t)(v & 0xffU);
        out[4 * i + 1] = (uint8_t)((v >> 8) & 0xffU);
        out[4 * i + 2] = (uint8_t)((v >> 16) & 0xffU);
        out[4 * i + 3] = (uint8_t)((v >> 24) & 0xffU);
    }
}

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void seed_chacha_from_string(const char *seed) {
    /* Mix arbitrary-length seed string via FNV-1a 64-bit into two 64-bit accumulators */
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 0x243f6a8885a308d3ULL;
    const unsigned char *p = (const unsigned char *)seed;
    size_t idx = 0;
    while (*p) {
        h1 ^= (uint64_t)(*p);
        h1 *= 1099511628211ULL;
        h2 ^= (uint64_t)(*p) + (uint64_t)(idx * 0x9e3779b9ULL);
        h2 = (h2 << 13) | (h2 >> 51);
        h2 *= 0xbf58476d1ce4e5b9ULL;
        ++p;
        ++idx;
    }
    h1 ^= (uint64_t)idx;
    h2 ^= ((uint64_t)idx << 32) ^ h1;

    uint64_t sm = h1 ^ (h2 * 0x9e3779b97f4a7c15ULL);
    for (int i = 0; i < 4; ++i) {
        uint64_t w = splitmix64(&sm);
        g_chacha_key[2 * i + 0] = (uint32_t)(w & 0xffffffffULL);
        g_chacha_key[2 * i + 1] = (uint32_t)((w >> 32) & 0xffffffffULL);
    }
    g_chacha_counter = 0;
    g_chacha_pos = 64;
}

static void shim_init_locked(void) {
    if (g_initialized) {
        return;
    }
    g_initialized = 1;

    const char *epoch_env = getenv("TINKER_FAKE_EPOCH_MS");
    if (epoch_env && epoch_env[0] != '\0') {
        char *endp = NULL;
        long long val = strtoll(epoch_env, &endp, 10);
        if (endp != epoch_env) {
            g_epoch_ms = (int64_t)val;
        }
    }

    const char *tick_env = getenv("TINKER_CLOCK_TICK_MS");
    if (tick_env && tick_env[0] != '\0') {
        char *endp = NULL;
        long long val = strtoll(tick_env, &endp, 10);
        if (endp != tick_env && val >= 0) {
            g_tick_ms = (int64_t)val;
        }
    }

    const char *seed_env = getenv("TINKER_RNG_SEED");
    if (!seed_env) {
        seed_env = "tinker-default-seed";
    }
    seed_chacha_from_string(seed_env);

    const char *log_env = getenv("TINKER_DET_LOG");
    if (log_env && log_env[0] != '\0') {
        size_t len = strlen(log_env);
        if (len < sizeof(g_log_path)) {
            memcpy(g_log_path, log_env, len + 1);
        }
    }
}

static void log_line_locked(const char *line, size_t len) {
    if (g_log_path[0] == '\0') {
        return;
    }
    int saved_errno = errno;
    int fd = open(g_log_path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd >= 0) {
        size_t off = 0;
        while (off < len) {
            ssize_t n = write(fd, line + off, len - off);
            if (n <= 0) {
                break;
            }
            off += (size_t)n;
        }
        close(fd);
    }
    errno = saved_errno;
}

static void get_real_host_ts(int64_t *sec_out, int64_t *usec_out) {
    struct timespec ts;
    ts.tv_sec = 0;
    ts.tv_nsec = 0;
#ifdef SYS_clock_gettime
    if (syscall(SYS_clock_gettime, CLOCK_REALTIME, &ts) == 0) {
        *sec_out = (int64_t)ts.tv_sec;
        *usec_out = (int64_t)(ts.tv_nsec / 1000L);
        return;
    }
#endif
    *sec_out = 0;
    *usec_out = 0;
}

static int64_t next_epoch_ms_locked(const char *fn_name, int extra_int) {
    shim_init_locked();
    int64_t now_ms = g_epoch_ms;
    g_epoch_ms += g_tick_ms;
    uint64_t seq = g_seq++;

    if (g_log_path[0] != '\0') {
        int64_t host_sec = 0;
        int64_t host_usec = 0;
        get_real_host_ts(&host_sec, &host_usec);
        char buf[320];
        int n = snprintf(
            buf,
            sizeof(buf),
            "{\"seq\":%llu,\"fn\":\"%s\",\"clk\":%d,\"epochMs\":%lld,\"hostTs\":%lld.%06lld}\n",
            (unsigned long long)seq,
            fn_name,
            extra_int,
            (long long)now_ms,
            (long long)host_sec,
            (long long)host_usec
        );
        if (n > 0) {
            size_t len = (size_t)n < sizeof(buf) ? (size_t)n : sizeof(buf) - 1;
            log_line_locked(buf, len);
        }
    }
    return now_ms;
}

int clock_gettime(clockid_t clk_id, struct timespec *tp) {
    if (t_in_shim) {
        tp->tv_sec = (time_t)(g_epoch_ms / 1000LL);
        tp->tv_nsec = (long)((g_epoch_ms % 1000LL) * 1000000LL);
        return 0;
    }
    t_in_shim = 1;
    pthread_mutex_lock(&g_shim_mu);
    int64_t now_ms = next_epoch_ms_locked("clock_gettime", (int)clk_id);
    pthread_mutex_unlock(&g_shim_mu);
    t_in_shim = 0;

    int64_t sec = now_ms / 1000LL;
    int64_t rem_ms = now_ms % 1000LL;
    if (rem_ms < 0) {
        sec -= 1;
        rem_ms += 1000LL;
    }
    tp->tv_sec = (time_t)sec;
    tp->tv_nsec = (long)(rem_ms * 1000000LL);
    return 0;
}

int gettimeofday(struct timeval *tv, void *tz) {
    (void)tz;
    if (t_in_shim) {
        tv->tv_sec = (time_t)(g_epoch_ms / 1000LL);
        tv->tv_usec = (suseconds_t)((g_epoch_ms % 1000LL) * 1000LL);
        return 0;
    }
    t_in_shim = 1;
    pthread_mutex_lock(&g_shim_mu);
    int64_t now_ms = next_epoch_ms_locked("gettimeofday", 0);
    pthread_mutex_unlock(&g_shim_mu);
    t_in_shim = 0;

    int64_t sec = now_ms / 1000LL;
    int64_t rem_ms = now_ms % 1000LL;
    if (rem_ms < 0) {
        sec -= 1;
        rem_ms += 1000LL;
    }
    tv->tv_sec = (time_t)sec;
    tv->tv_usec = (suseconds_t)(rem_ms * 1000LL);
    return 0;
}

time_t time(time_t *tloc) {
    int64_t now_ms;
    if (t_in_shim) {
        now_ms = g_epoch_ms;
    } else {
        t_in_shim = 1;
        pthread_mutex_lock(&g_shim_mu);
        now_ms = next_epoch_ms_locked("time", 0);
        pthread_mutex_unlock(&g_shim_mu);
        t_in_shim = 0;
    }
    time_t sec = (time_t)(now_ms / 1000LL);
    if (tloc) {
        *tloc = sec;
    }
    return sec;
}

ssize_t getrandom(void *buf, size_t buflen, unsigned int flags) {
    if (!buf && buflen > 0) {
        errno = EFAULT;
        return -1;
    }
    if (t_in_shim) {
        memset(buf, 0x42, buflen);
        return (ssize_t)buflen;
    }
    t_in_shim = 1;
    pthread_mutex_lock(&g_shim_mu);
    shim_init_locked();

    uint8_t *out = (uint8_t *)buf;
    size_t produced = 0;
    while (produced < buflen) {
        if (g_chacha_pos >= sizeof(g_chacha_buf)) {
            chacha20_block(g_chacha_buf);
            g_chacha_pos = 0;
        }
        size_t avail = sizeof(g_chacha_buf) - g_chacha_pos;
        size_t take = buflen - produced;
        if (take > avail) {
            take = avail;
        }
        memcpy(out + produced, g_chacha_buf + g_chacha_pos, take);
        g_chacha_pos += take;
        produced += take;
    }

    uint64_t seq = g_seq++;
    if (g_log_path[0] != '\0') {
        static const char hex_digits[] = "0123456789abcdef";
        char hex_preview[65];
        size_t preview_len = buflen < 32 ? buflen : 32;
        for (size_t i = 0; i < preview_len; ++i) {
            hex_preview[2 * i] = hex_digits[(out[i] >> 4) & 0x0fU];
            hex_preview[2 * i + 1] = hex_digits[out[i] & 0x0fU];
        }
        hex_preview[2 * preview_len] = '\0';

        int64_t host_sec = 0;
        int64_t host_usec = 0;
        get_real_host_ts(&host_sec, &host_usec);
        char logbuf[384];
        int n = snprintf(
            logbuf,
            sizeof(logbuf),
            "{\"seq\":%llu,\"fn\":\"getrandom\",\"len\":%zu,\"flags\":%u,\"hexPrefix\":\"%s\",\"hostTs\":%lld.%06lld}\n",
            (unsigned long long)seq,
            buflen,
            flags,
            hex_preview,
            (long long)host_sec,
            (long long)host_usec
        );
        if (n > 0) {
            size_t len = (size_t)n < sizeof(logbuf) ? (size_t)n : sizeof(logbuf) - 1;
            log_line_locked(logbuf, len);
        }
    }

    pthread_mutex_unlock(&g_shim_mu);
    t_in_shim = 0;
    return (ssize_t)buflen;
}
