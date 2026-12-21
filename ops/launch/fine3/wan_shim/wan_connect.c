/* Simulator fixture, never part of a trusted process of a real run: sends a process's outgoing TCP
 * connections to chosen destinations through the delay proxy of that process's site.
 *
 * Loaded with LD_PRELOAD into a simulator process. WANSHIM_MAP names a text file of lines
 *     <destination ip> <destination port> <proxy ip> <proxy port>
 * A connect() to a listed destination goes to the proxy address instead; everything else, and every
 * process started without the library, is untouched. The process still names the destination it asked
 * for (TLS names, certificates, logged endpoints are unchanged): the proxy is a byte proxy.
 * The file is read again when it changes (looked at no more than every 100 ms), so destinations that
 * come to exist after the process started are covered before anything dials them.
 * Build: cc -shared -fPIC -O2 -o libwanconnect.so wan_connect.c -ldl -lpthread
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>

struct ent { uint32_t ip; uint16_t port; uint32_t nip; uint16_t nport; };
struct table { int n; struct ent *e; };

static int (*real_connect)(int, const struct sockaddr *, socklen_t);
static pthread_once_t once = PTHREAD_ONCE_INIT;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static struct table *volatile cur;
static const char *map_path;
static struct timespec last_look;
static struct timespec last_mtime;
static off_t last_size = -1;

static void init(void) {
    real_connect = dlsym(RTLD_NEXT, "connect");
    map_path = getenv("WANSHIM_MAP");
}

static void reload_if_changed(void) {
    struct timespec now;
    struct stat st;
    if (!map_path) return;
    clock_gettime(CLOCK_MONOTONIC_COARSE, &now);
    long ms = (now.tv_sec - last_look.tv_sec) * 1000L + (now.tv_nsec - last_look.tv_nsec) / 1000000L;
    if (cur && ms < 100) return;
    pthread_mutex_lock(&mu);
    last_look = now;
    if (stat(map_path, &st) == 0 &&
        (st.st_size != last_size || st.st_mtim.tv_sec != last_mtime.tv_sec || st.st_mtim.tv_nsec != last_mtime.tv_nsec)) {
        FILE *f = fopen(map_path, "r");
        if (f) {
            struct table *t = calloc(1, sizeof(*t));
            int cap = 64;
            char a[64], b[64];
            unsigned p, q;
            t->e = calloc(cap, sizeof(struct ent));
            while (fscanf(f, "%63s %u %63s %u", a, &p, b, &q) == 4) {
                struct in_addr x, y;
                if (inet_pton(AF_INET, a, &x) != 1 || inet_pton(AF_INET, b, &y) != 1) continue;
                if (t->n == cap) { cap *= 2; t->e = realloc(t->e, cap * sizeof(struct ent)); }
                t->e[t->n].ip = x.s_addr; t->e[t->n].port = htons((uint16_t)p);
                t->e[t->n].nip = y.s_addr; t->e[t->n].nport = htons((uint16_t)q);
                t->n++;
            }
            fclose(f);
            last_size = st.st_size;
            last_mtime = st.st_mtim;
            cur = t;   /* the table before is left allocated: another thread may be reading it */
        }
    } else if (!cur) {
        cur = calloc(1, sizeof(struct table));
    }
    pthread_mutex_unlock(&mu);
}

static const struct ent *find(uint32_t ip, uint16_t port) {
    struct table *t = cur;
    if (!t) return NULL;
    for (int i = 0; i < t->n; i++)
        if (t->e[i].port == port && t->e[i].ip == ip) return &t->e[i];
    return NULL;
}

int connect(int fd, const struct sockaddr *addr, socklen_t len) {
    pthread_once(&once, init);
    if (!real_connect) return -1;
    if (map_path && addr) {
        if (addr->sa_family == AF_INET && len >= sizeof(struct sockaddr_in)) {
            const struct sockaddr_in *in = (const struct sockaddr_in *)addr;
            reload_if_changed();
            const struct ent *e = find(in->sin_addr.s_addr, in->sin_port);
            if (e) {
                struct sockaddr_in to = *in;
                to.sin_addr.s_addr = e->nip;
                to.sin_port = e->nport;
                return real_connect(fd, (const struct sockaddr *)&to, sizeof(to));
            }
        } else if (addr->sa_family == AF_INET6 && len >= sizeof(struct sockaddr_in6)) {
            const struct sockaddr_in6 *in6 = (const struct sockaddr_in6 *)addr;
            if (IN6_IS_ADDR_V4MAPPED(&in6->sin6_addr)) {
                uint32_t ip;
                memcpy(&ip, &in6->sin6_addr.s6_addr[12], 4);
                reload_if_changed();
                const struct ent *e = find(ip, in6->sin6_port);
                if (e) {
                    struct sockaddr_in6 to = *in6;
                    memcpy(&to.sin6_addr.s6_addr[12], &e->nip, 4);
                    to.sin6_port = e->nport;
                    return real_connect(fd, (const struct sockaddr *)&to, sizeof(to));
                }
            }
        }
    }
    return real_connect(fd, addr, len);
}
