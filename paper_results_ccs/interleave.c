#define _GNU_SOURCE
#include <linux/mempolicy.h>
#include <stdio.h>
#include <sys/syscall.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: interleave command [args...]\n");
        return 2;
    }
    const unsigned long nodes = 3UL;
    if (syscall(SYS_set_mempolicy, MPOL_INTERLEAVE, &nodes, 8 * sizeof(nodes)) < 0) {
        perror("set_mempolicy(MPOL_INTERLEAVE, nodes 0-1)");
        return 125;
    }
    execvp(argv[1], &argv[1]);
    perror("execvp");
    return 126;
}
